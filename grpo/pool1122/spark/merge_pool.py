"""Merge three soundness passes, drop flaky / slow tasks, flag underspecified ones.

usage: python3 -I merge_pool.py <factory_root> [<factory_root> ...]  -> writes <root>/pool_final.jsonl per root, prints a summary
"""
import json, re, sys, collections

MAX_GOLD_S = 120


def load(p):
    try:
        rows = [json.loads(l) for l in open(p) if l.strip()]
        return {r["instance_id"]: r for r in rows}
    except FileNotFoundError:
        return {}


def sound(r):
    return r and r.get("gold", {}).get("resolved") and not r.get("empty", {}).get("resolved")


def new_names(patch):
    """Names the gold patch defines or the test patch asserts on, that a solver must guess."""
    added = [l[1:] for l in patch.splitlines() if l.startswith("+") and not l.startswith("+++")]
    names = set()
    for l in added:
        names.update(re.findall(r"^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)", l))
        names.update(re.findall(r"^\s*class\s+([A-Za-z_]\w*)", l))
    return {n for n in names if not n.startswith("_") and not n.startswith("test")}


def test_refs(test_patch):
    added = "\n".join(l[1:] for l in test_patch.splitlines() if l.startswith("+") and not l.startswith("+++"))
    return set(re.findall(r"[A-Za-z_]\w+", added)), re.findall(r"(?:match|raises\(.*?,\s*match)\s*=\s*r?[\"']([^\"']{12,})[\"']", added)


for root in sys.argv[1:]:
    tasks = {json.loads(l)["instance_id"]: json.loads(l) for l in open(f"{root}/tasks.jsonl") if l.strip()}
    passes = [load(f"{root}/soundness.jsonl"), load(f"{root}/soundness-r2.jsonl"), load(f"{root}/soundness-r3.jsonl")]
    r1 = [i for i, r in passes[0].items() if sound(r)]
    stats = collections.Counter()
    out = []
    for i in r1:
        rs = [p.get(i) for p in passes]
        if not all(sound(r) for r in rs):
            stats["flaky"] += 1
            continue
        secs = max(r["gold"].get("seconds", 0) for r in rs)
        if secs > MAX_GOLD_S:
            stats["slow"] += 1
            continue
        t = tasks[i]
        ps = t.get("problem_statement", "")
        refs, msgs = test_refs(t.get("test_patch", ""))
        missing = sorted(n for n in new_names(t.get("patch", "")) & refs if n not in ps)
        missing_msgs = [m for m in msgs if m not in ps]
        under = bool(missing or missing_msgs)
        stats["underspecified"] += under
        out.append(dict(instance_id=i, repo=t["repo"], gold_seconds=secs, underspecified=under,
                        missing_names=missing, missing_messages=missing_msgs[:3],
                        gold_lines=sum(1 for l in t.get("patch", "").splitlines()
                                       if l[:1] in "+-" and l[:3] not in ("+++", "---")),
                        ps_chars=len(ps)))
    with open(f"{root}/pool_final.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    repos = collections.Counter(r["repo"] for r in out)
    print(f"{root}: r1 sound {len(r1)} | flaky {stats['flaky']} | slow>{MAX_GOLD_S}s {stats['slow']} | kept {len(out)} "
          f"| underspecified {stats['underspecified']} | clean {len(out) - stats['underspecified']} | repos {len(repos)} "
          f"| repos with >4: {sum(1 for c in repos.values() if c > 4)}")
