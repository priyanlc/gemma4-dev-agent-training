"""Which gradient is right, padded or trimmed?  (Spark, 20 Nov: the 8-row replay gave grad_norm 0.018 padded vs 0.271
trimmed while the forward log-probs agreed.)

One real agent turn from the 1119c step-3 replay, scored through TRL's fused LM head exactly as GRPOTrainer does
(add_fused_lm_head, labels masked outside the reply, gradient checkpointing, bf16 autocast), with an MLP LoRA whose B is
small and random so every LoRA weight has a gradient.  Loss = -(sum of reply log-probs) / 4096, as Dr. GRPO with
advantage 1.  Variants: trimmed, left pads only, right pads only, both.  For each: reply log-probs vs trimmed, LoRA
gradient norm, cosine to the trimmed gradient.  Then a central finite difference of the loss along the unit trimmed
and unit padded gradient directions says which gradient predicts the loss change.

Run in the TRL image with the 12B checkpoint mounted at /model:  python -I padgrad_check.py <llm_calls.jsonl.gz>
"""
import gzip, json, sys
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, CompressedTensorsConfig
from trl.trainer.utils import add_fused_lm_head

from trl.kernels import chunked_logprob as cl  # noqa: E402
_a = torch.ones(2, 2, device="cuda", dtype=torch.bfloat16)
try:  # the Spark's NVIDIA torch 2.10.0a0 rejects TRL's mixed-dtype addmm; use TRL's fp32 fallback, as the trainer does
    torch.addmm(torch.zeros(2, 2, device="cuda"), _a, _a, out_dtype=torch.float32)
except RuntimeError:
    cl._MM_OUT_DTYPE = False

torch.manual_seed(0)
turns = []
for line in gzip.open(sys.argv[1], "rt"):
    r = json.loads(line)
    p, c = r.get("prompt_token_ids"), r.get("token_ids")
    if r.get("tools_sha") and p and c and 64 <= len(c) <= 600 and 3000 <= len(p) <= 9000:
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
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model.train()
params = [p for p in model.parameters() if p.requires_grad]
PAD = 0


def build(left, right):
    ids = [PAD] * left + prompt + reply + [PAD] * right
    mask = [0] * left + [1] * (len(prompt) + len(reply)) + [0] * right
    return torch.tensor([ids], device="cuda"), torch.tensor([mask], device="cuda"), len(reply) + right


def loss_and_logps(left, right, grad=True):
    ids, mask, keep = build(left, right)
    labels = ids.masked_fill(mask == 0, -100)
    labels[:, :-keep] = -100
    with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16):
        lp = model(input_ids=ids, attention_mask=mask, labels=labels, fused_lm_head=True).log_probs[:, -keep:]
    lp = lp[:, :len(reply)]
    return -lp.float().sum() / 4096, lp.detach().float()


def grad_of(left, right):
    model.zero_grad(set_to_none=True)
    loss, lp = loss_and_logps(left, right)
    loss.backward()
    g = torch.cat([p.grad.detach().float().flatten() for p in params])
    return float(loss), lp, g


variants = {"trimmed": (0, 0), "left 3000": (3000, 0), "right 400": (0, 400), "both": (3000, 400)}
res = {k: grad_of(*v) for k, v in variants.items()}
L0, lp0, g0 = res["trimmed"]
for k, (L, lp, g) in res.items():
    print(f"{k:10s} loss {L:+.6f} | reply logp max|diff| vs trimmed {float((lp - lp0).abs().max()):.4f} | "
          f"grad norm {float(g.norm()):.5f} | cos to trimmed {float(torch.dot(g, g0) / (g.norm() * g0.norm())):.4f}",
          flush=True)


def directional(u, eps):
    with torch.no_grad():
        off = 0
        for p in params:
            n = p.numel()
            p.add_(eps * u[off:off + n].view_as(p).to(p.dtype)); off += n
        lp_ = loss_and_logps(0, 0, grad=False)[0]
        off = 0
        for p in params:
            n = p.numel()
            p.add_(-2 * eps * u[off:off + n].view_as(p).to(p.dtype)); off += n
        lm = loss_and_logps(0, 0, grad=False)[0]
        off = 0
        for p in params:
            n = p.numel()
            p.add_(eps * u[off:off + n].view_as(p).to(p.dtype)); off += n
    return float(lp_ - lm) / (2 * eps)


model.eval()
gb = res["both"][2]
for name, g in (("trimmed", g0), ("padded both", gb)):
    u = g / g.norm()
    for eps in (0.5, 1.0):
        fd = directional(u, eps)
        print(f"direction {name:11s} eps {eps}: finite diff {fd:+.5f} | predicted by trimmed grad {float(torch.dot(g0, u)):+.5f} "
              f"| by padded grad {float(torch.dot(gb, u)):+.5f}", flush=True)
