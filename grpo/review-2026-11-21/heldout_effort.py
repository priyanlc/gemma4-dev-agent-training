"""Paired effort of two held-out runs on the (task, seed) pairs both have finished.
Run from /workspace/gemma4: python3 stage-screen/heldout_effort.py results/heldout/A results/heldout/B"""
import json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "pilot"))
import episodes as E  # noqa: E402
W = Path.cwd()

def one(job):
    out, root, res = job
    eff = E.episode_effort(Path(out) / root / f"s{res['seed']}" / res["instance_id"]) or {}
    return (root, res["instance_id"], res["seed"]), dict(eff, resolved=bool(res.get("resolved")), seconds=res.get("seconds"),
                                                         capped="session timeout" in (res.get("error") or ""), calls=res.get("tool_calls"))

def load(out):
    jobs = []
    for root in ("iter1", "iter3"):
        f = W / out / root / "results.jsonl"
        if f.exists():
            jobs += [(str(W / out), root, json.loads(l)) for l in f.read_text().splitlines() if l.strip()]
    with ProcessPoolExecutor(4) as ex:
        return dict(ex.map(one, jobs, chunksize=4))

A, B = load(sys.argv[1]), load(sys.argv[2])
both = sorted(k for k in set(A) & set(B) if A[k].get("gen_tokens_per_turn") and B[k].get("gen_tokens_per_turn"))
mean = lambda x: sum(x) / len(x)
print(f"{len(A)} / {len(B)} episodes, {len(both)} pairs in both")
print(f"resolved {sum(A[k]['resolved'] for k in both)} vs {sum(B[k]['resolved'] for k in both)} | hit the wall cap {sum(A[k]['capped'] for k in both)} vs {sum(B[k]['capped'] for k in both)}")
rng = random.Random(0)
for f in ("gen_tokens_per_turn", "thought_chars_per_turn", "turns_to_submit", "tokens_to_submit", "seconds", "calls"):
    d = [B[k][f] - A[k][f] for k in both]
    bs = sorted(mean([rng.choice(d) for _ in d]) for _ in range(2000))
    print(f"{f:24} first {mean([A[k][f] for k in both]):9.1f} second {mean([B[k][f] for k in both]):9.1f} change {mean(d):+8.1f} [{bs[50]:+.1f}, {bs[1949]:+.1f}] | pairs up {sum(x > 0 for x in d)} down {sum(x < 0 for x in d)}")
