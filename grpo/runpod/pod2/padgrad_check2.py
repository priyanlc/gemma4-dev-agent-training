"""Is TRL's fused log-prob gradient right?  (Follow-up to padgrad_check.py, Spark 20 Nov 13:32: neither the padded nor
the trimmed fused-path gradient predicted the finite-difference loss change along its own direction.)

Reference = plain autograd: model logits for the reply positions (logits_to_keep), fp32 log_softmax, gather; no fused
head, no gradient checkpointing, eval mode for every pass, so the finite difference and the gradient see the same
function.  Compared with TRL's fused head in the trainer's mode (train, gradient checkpointing), trimmed and left-padded.
Also reports train-vs-eval loss on the same input, and whether TRL's fp32 fallback was active (the Spark's torch).

Run in the TRL image with a Gemma 4 checkpoint mounted at /model:  python -I padgrad_check2.py <llm_calls.jsonl.gz>
"""
import gzip, json, sys
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, CompressedTensorsConfig
from trl.kernels import chunked_logprob as cl
from trl.trainer.utils import add_fused_lm_head

_a = torch.ones(2, 2, device="cuda", dtype=torch.bfloat16)
try:
    torch.addmm(torch.zeros(2, 2, device="cuda"), _a, _a, out_dtype=torch.float32)
except RuntimeError:
    cl._MM_OUT_DTYPE = False
print("TRL fp32 fallback active:", not cl._MM_OUT_DTYPE, "| torch", torch.__version__, flush=True)

torch.manual_seed(0)
turns = []
for line in gzip.open(sys.argv[1], "rt"):
    r = json.loads(line)
    p, c = r.get("prompt_token_ids"), r.get("token_ids")
    if r.get("tools_sha") and p and c and 64 <= len(c) <= 600 and 2000 <= len(p) <= 3500:  # small: no-checkpointing passes fit the Spark
        turns.append((p, c))
prompt, reply = turns[len(turns) // 2]
print(f"turn: prompt {len(prompt)} reply {len(reply)} tokens", flush=True)

model = AutoModelForImageTextToText.from_pretrained("/model", dtype=torch.bfloat16, device_map="cuda",
                                                    quantization_config=CompressedTensorsConfig(run_compressed=False))
add_fused_lm_head(model)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=8, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                                         target_modules=r".*language_model.*\.(gate_proj|up_proj|down_proj)"))
with torch.no_grad():
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.normal_(0, 1e-3)
model.enable_input_require_grads()
params = [p for p in model.parameters() if p.requires_grad]
print("lora dtype", params[0].dtype, flush=True)
R = len(reply)


def build(left):
    ids = [0] * left + prompt + reply
    mask = [0] * left + [1] * (len(prompt) + R)
    return torch.tensor([ids], device="cuda"), torch.tensor([mask], device="cuda")


def loss_plain(left):
    ids, mask = build(left)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=R + 1).logits[:, :-1]
    lp = torch.log_softmax(logits.float(), -1).gather(-1, ids[:, -R:, None])[..., 0]
    return -lp.sum() / 4096


def loss_fused(left):
    ids, mask = build(left)
    labels = ids.masked_fill(mask == 0, -100)
    labels[:, :-R] = -100
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lp = model(input_ids=ids, attention_mask=mask, labels=labels, fused_lm_head=True).log_probs[:, -R:]
    return -lp.float().sum() / 4096


def grad(fn, left, train, ckpt):
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    model.train(train)
    model.zero_grad(set_to_none=True)
    L = fn(left)
    L.backward()
    L = L.detach()
    g = torch.cat([p.grad.detach().float().flatten() for p in params])
    model.zero_grad(set_to_none=True)
    return float(L), g


def shift(u, eps):
    with torch.no_grad():
        off = 0
        for p in params:
            n = p.numel(); p.add_(eps * u[off:off + n].view_as(p).to(p.dtype)); off += n


def fd(u, eps=0.5):
    model.gradient_checkpointing_disable(); model.eval()
    with torch.no_grad():
        shift(u, eps); lp_ = float(loss_plain(0))
        shift(u, -2 * eps); lm = float(loss_plain(0))
        shift(u, eps)
    return (lp_ - lm) / (2 * eps)


with torch.no_grad():
    model.eval(); e0 = float(loss_plain(0)); f0 = float(loss_fused(0)); model.train(); t0 = float(loss_plain(0))
print(f"loss plain eval {e0:+.6f} | plain train {t0:+.6f} | fused eval {f0:+.6f}", flush=True)

runs = {
    "plain eval trimmed (reference)": (loss_plain, 0, False, False),
    "plain eval left-padded": (loss_plain, 1500, False, False),
    "fused eval trimmed": (loss_fused, 0, False, False),
    "fused train+ckpt trimmed (trainer)": (loss_fused, 0, True, True),
    "fused train+ckpt left-padded (trainer)": (loss_fused, 1500, True, True),
    "plain train+ckpt trimmed": (loss_plain, 0, True, True),
}
G = {}
for name, (fn, left, train, ckpt) in runs.items():
    L, g = grad(fn, left, train, ckpt)
    G[name] = g
    print(f"{name:40s} loss {L:+.6f} grad norm {float(g.norm()):.5f}", flush=True)
ref = G["plain eval trimmed (reference)"]
for name, g in G.items():
    u = g / g.norm()
    print(f"{name:40s} cos to reference {float(torch.dot(g, ref) / (g.norm() * ref.norm())):+.4f} | "
          f"finite diff along it {fd(u):+.5f} vs its own prediction {float(g.norm()):+.5f}", flush=True)
