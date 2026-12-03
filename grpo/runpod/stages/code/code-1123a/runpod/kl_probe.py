"""Fixed-probe KL monitor for the 31B GRPO run.

With one optimizer step per rollout batch the PPO ratio is pinned at 1 and the clip never fires, so policy movement
has to be measured directly (wiki grpo-learning-rate.md). The probe is a fixed set of recorded agent turns from the
base model's step-0 rollouts (exact prompt + reply token ids). After every optimizer step the trainer scores the
probe's reply positions with the current adapter and logs, averaged over reply positions, exact full-vocabulary values
(not sampled estimates):

  probe/kl_base     KL(pi_k || pi_base)   how far the policy has moved since the start
  probe/kl_step     KL(pi_k || pi_k-1)    how far the last step moved it (wiki alarms: > 0.01 watch, > 0.05 act)
  probe/entropy     entropy of pi_k       on fixed inputs, so comparable across steps, unlike the batch entropy
  probe/token_logp  mean log-prob of the recorded reply tokens (drops if the tool-call format decays)

The base and previous-step log-probs stay in CPU RAM in fp32, about 1 GB per 1,000 reply positions.

Build the probe once from a rollout dir:  python kl_probe.py build --rollouts <run>/rollouts/step000 --out <file>
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import time
from pathlib import Path


class KLProbe:
    def __init__(self, path: str | Path):
        self.seqs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        self.positions = sum(len(s["completion_ids"]) for s in self.seqs)
        self.base = self.prev = None

    def _logps(self, model, s):
        import torch
        ids = torch.tensor([s["prompt_ids"] + s["completion_ids"]], device=next(model.parameters()).device)
        m = len(s["completion_ids"])
        try:
            logits = model(input_ids=ids, logits_to_keep=m + 1).logits[0, :-1]
        except TypeError:
            logits = model(input_ids=ids).logits[0, -m - 1:-1]
        return torch.log_softmax(logits.float(), -1)

    def start(self, model, resumed: bool = False) -> None:
        """Cache the base policy's log-probs (adapter disabled). resumed: the run starts from a trained adapter, so
        the first step's kl_step is measured against that adapter, and its distance from the base is printed."""
        import torch
        was = model.training
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            self.base = [self._logps(model, s).cpu() for s in self.seqs]
        self.prev = self.base
        model.train(was)
        if resumed:
            res = self.measure(model)
            print("probe at the initial adapter: " + ", ".join(f"{k.split('/')[1]} {v:.4g}" for k, v in res.items()), flush=True)

    def measure(self, model) -> dict:
        import torch
        t0, was = time.time(), model.training
        model.eval()
        kb = ks = ent = tl = 0.0
        new = []
        with torch.no_grad():
            for s, b, p in zip(self.seqs, self.base, self.prev):
                lp = self._logps(model, s)
                pr = lp.exp()
                kb += float((pr * (lp - b.to(lp.device))).sum())
                ks += float((pr * (lp - p.to(lp.device))).sum())
                ent -= float((pr * lp).sum())
                tok = torch.tensor(s["completion_ids"], device=lp.device)
                tl += float(lp.gather(1, tok[:, None]).sum())
                new.append(lp.cpu())
                del lp, pr
        self.prev = new
        model.train(was)
        n = self.positions
        return {"probe/kl_base": kb / n, "probe/kl_step": ks / n, "probe/entropy": ent / n,
                "probe/token_logp": tl / n, "probe/seconds": time.time() - t0}


def build(a):
    rng, turns = random.Random(1), []
    for g in sorted(Path(a.rollouts).glob("s*/*/llm_calls.jsonl.gz")):
        ep = []
        with gzip.open(g, "rt") as f:
            for line in f:
                r = json.loads(line)
                p, c = r.get("prompt_token_ids"), r.get("token_ids")
                if r.get("tools_sha") and p and c and a.min_reply <= len(c) <= a.max_reply and len(p) + len(c) <= a.max_len:
                    ep.append({"src": f"{g.parent.parent.name}/{g.parent.name}", "call": r.get("t"),
                               "prompt_ids": p, "completion_ids": c})
        if ep:
            turns.append(rng.choice(ep))  # one turn per episode, so the probe spans tasks and stages
    picked = rng.sample(turns, min(a.n, len(turns)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for t in picked:
            f.write(json.dumps(t) + "\n")
    print(f"{len(picked)} turns from {len(turns)} episodes, {sum(len(t['completion_ids']) for t in picked)} reply tokens, "
          f"{sum(len(t['prompt_ids']) + len(t['completion_ids']) for t in picked)} tokens in all -> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["build"])
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--min-reply", type=int, default=48)
    ap.add_argument("--max-reply", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=8192)
    build(ap.parse_args())
