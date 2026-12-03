"""Step 1 of the new-pool plan: profile the 1121a pool and the unconverted iter1 candidates.
Run from /workspace/gemma4 on the CPU node: python3 -I pool_gap.py POOL_IDS OUT_JSON"""
import collections, json, re, statistics, sys
from pathlib import Path

F = Path("data/factory")
pool_ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]


def load(p):
    return {(d := json.loads(l))["instance_id"]: d for l in open(p) if l.strip()}


cand = {**load(F / "iter3/candidates.jsonl"), **load(F / "iter1/candidates.jsonl")}
conv1 = set(load(F / "iter1/tasks.jsonl")) if (F / "iter1/tasks.jsonl").exists() else set()
conv3 = set(load(F / "iter3/tasks.jsonl")) if (F / "iter3/tasks.jsonl").exists() else set()
sound = {l.strip() for it in ("iter1", "iter3") for l in open(F / it / "sound_ids.txt") if l.strip()}
held = {l.strip() for l in open(F / "heldout_all.txt") if l.strip()}
screened = {l.strip() for f in ("train-iter1.txt", "train-iter3.txt", "screen73_mixed.txt")
            for l in open(Path("data/step3") / f) if l.strip()}


def feats(d):
    p = d["patch"]
    files = sorted(set(re.findall(r"^diff --git a/(\S+)", p, re.M)))
    lines = sum(1 for l in p.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))
    tp = d.get("test_patch", "")
    kind = ("message" if re.search(r"match=|pytest\.raises|assert .*(==|in) ['\"]", tp) else "behaviour")
    return {"repo": d["repo"], "files": len(files), "lines": lines, "kind": kind,
            "stmt": len(d.get("problem_statement", "")), "year": str(d.get("created_at", ""))[:4]}


def profile(ids):
    fs = [feats(cand[i]) for i in ids if i in cand]
    rc = collections.Counter(f["repo"] for f in fs)
    size = collections.Counter("1-10" if f["lines"] <= 10 else "11-30" if f["lines"] <= 30 else "31-60" if f["lines"] <= 60 else ">60" for f in fs)
    return {"n": len(fs), "repos": len(rc), "max_per_repo": max(rc.values()) if rc else 0,
            "repo_hist": dict(collections.Counter(rc.values())),
            "size": dict(size), "multi_file": sum(f["files"] > 1 for f in fs),
            "kind": dict(collections.Counter(f["kind"] for f in fs)),
            "stmt_median": statistics.median(f["stmt"] for f in fs) if fs else 0,
            "year": dict(collections.Counter(f["year"] for f in fs))}


held_repos = {cand[i]["repo"] for i in held if i in cand}
pool_repos = {cand[i]["repo"] for i in pool_ids if i in cand}
unconv = [i for i in cand if i not in conv1 | conv3]
fresh = [i for i in unconv if cand[i]["repo"] not in held_repos]
sound_unscreened = sorted(sound - held - screened - set(pool_ids))
out = {
    "pool": profile(pool_ids),
    "pool_missing_meta": [i for i in pool_ids if i not in cand],
    "inventory": {"candidates": len(cand), "converted_iter1": len(conv1), "converted_iter3": len(conv3),
                  "sound": len(sound), "heldout": len(held), "screened": len(screened),
                  "sound_unscreened_not_heldout": len(sound_unscreened),
                  "unconverted": len(unconv), "unconverted_not_heldout_repo": len(fresh)},
    "sound_unscreened_ids": sound_unscreened,
    "fresh_profile": profile(fresh),
    "fresh_in_pool_repos": sum(cand[i]["repo"] in pool_repos for i in fresh),
    "fresh_new_repos": len({cand[i]["repo"] for i in fresh} - pool_repos),
}
json.dump(out | {"fresh_ids": fresh}, open(sys.argv[2], "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "sound_unscreened_ids"}, indent=1))
print("sound_unscreened sample:", sound_unscreened[:10])
