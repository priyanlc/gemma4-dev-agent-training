"""Per-task in-budget pass counts for the pod screen (pass = resolved and tokens_to_submit <= 15,500)."""
import collections, json, sys
from pathlib import Path
sys.path.insert(0, "/workspace/gemma4/stage-v3")
from pilot.episodes import episode_effort

BUDGET = 15500
root = Path("/workspace/gemma4/results/screen1122")
raw, inb, nolog = collections.defaultdict(list), collections.defaultdict(list), 0
for side in "AB":
    for line in open(root / side / "results.jsonl"):
        r = json.loads(line)
        ok = bool(r.get("resolved"))
        eff = episode_effort(Path(r["trace"]).parents[1])
        if eff is None:
            nolog += 1
        tok = eff["tokens_to_submit"] if eff else None
        raw[r["instance_id"]].append(ok)
        inb[r["instance_id"]].append(ok and tok is not None and tok <= BUDGET)

cands = [json.loads(l)["instance_id"] for l in open("/workspace/gemma4/data/factory/pool1122/tasks.jsonl")]
sound = set(open("/workspace/gemma4/data/factory/pool1122/sound_ids.txt").read().split())
full = [t for t in inb if len(inb[t]) >= 4]
out = {"episodes": sum(map(len, inb.values())), "nolog": nolog, "tasks_full": len(full),
       "raw": dict(sorted(collections.Counter(sum(raw[t][:4]) for t in full).items())),
       "inbudget": dict(sorted(collections.Counter(sum(inb[t][:4]) for t in full).items())),
       "inb_counts": {t: [sum(inb[t]), len(inb[t])] for t in inb},
       "sound_repos": collections.Counter(t.rsplit("-", 1)[0] for t in cands if t in sound)}
json.dump(out, open("/workspace/gemma4/results/screen1122/tally.json", "w"))
print({k: v for k, v in out.items() if k not in ("inb_counts", "sound_repos")})
print("sound tasks", sum(out["sound_repos"].values()), "repos", len(out["sound_repos"]),
      "repo sizes", dict(sorted(collections.Counter(out["sound_repos"].values()).items())))
