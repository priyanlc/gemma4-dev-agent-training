"""27 Nov, step 1 of the thinking plan: per-turn thinking for every stored attempt (read-only).
Writes one JSON line per attempt: run, step, task, seed, turns=[[kind, thought_chars, reply_tokens, after_boundary]]."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, "/workspace/grpo/code-flatten/pilot")
sys.path.insert(0, "/workspace/grpo/code-flatten/rewards")
from episodes import _scan

def one(a):
    run, step, seed, d = a
    try:
        t = _scan(Path(d))
    except Exception as e:
        return {"run": run, "step": step, "seed": seed, "task": Path(d).name, "err": str(e)[:80]}
    return {"run": run, "step": step, "seed": seed, "task": Path(d).name,
            "turns": [[x["kind"], x["thought"], x["n"], int(x["after_boundary"])] for x in t]}

jobs = []
for run in ("1123a", "1125a", "1126a", "1126b"):
    root = Path(f"/opt/grpo/runs/RTX6000-pilot-grpo31b-{run}/rollouts")
    for sd in sorted(root.glob("step*")):
        for seedd in sd.glob("s[0-9]*"):
            for ep in seedd.iterdir():
                if (ep / "llm_calls.jsonl.gz").exists():
                    jobs.append((run, int(sd.name[4:]), int(seedd.name[1:]), str(ep)))
print("episodes", len(jobs), flush=True)
with Pool(24) as p, open("/workspace/grpo/tmp-think_turns.jsonl", "w") as f:
    for r in p.imap_unordered(one, jobs, chunksize=8):
        f.write(json.dumps(r) + "\n")
print("done", flush=True)
