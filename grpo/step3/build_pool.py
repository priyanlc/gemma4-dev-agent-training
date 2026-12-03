"""Training pool for a GRPO run, picked by how reliably a task gives a mixed group (user, 2026-11-21).

A group teaches through pass/fail only when its episodes disagree: in run 1120b the pass-constant groups were 24% of
the episodes and 1.5% of the advantage signal (review-2026-11-21). "Mixed on 4 seeds" is a noisy label: a third of
the S1F mixed tasks were not mixed in the S1-9min screen, and in training the S1F-only tasks gave a mixed group 54% of
the time against 85% for tasks mixed in both screens.

So every within-budget pass/fail we have for a task is pooled into one solve rate p (the 4-seed screens' scored_v2.jsonl
from finalize_screen.py, and the episodes.jsonl of earlier training runs), and a task is kept when LO <= p <= HI.
The list is written most balanced first (p(1-p) descending). Held-out tasks are refused.

    python build_pool.py --screens A/scored_v2.jsonl B/scored_v2.jsonl [...] [--train RUN/episodes.jsonl ...]
                         --exclude heldout-iter1.txt heldout-iter3.txt [--lo 0.2 --hi 0.8] [--out IDS.txt]
"""
import argparse, collections, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--screens", nargs="+", required=True)
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--lo", type=float, default=0.2)
    ap.add_argument("--hi", type=float, default=0.8)
    ap.add_argument("--max-per-repo", type=int, default=0, help="keep at most this many tasks per repository (0 = no cap)")
    ap.add_argument("--out")
    a = ap.parse_args()

    ev = collections.defaultdict(lambda: collections.defaultdict(list))  # task -> source -> [0/1]
    for p in a.screens:
        for line in open(p):
            r = json.loads(line)
            rw = r.get("rw") or {}
            if rw.get("r_pass") is not None:
                ev[r["task"]][str(Path(p).parent.name)].append(rw["r_pass"])
    for p in a.train:
        for line in open(p):
            r = json.loads(line)
            if r.get("r_pass") is not None:
                ev[r["task"]]["train:" + str(Path(p).parent.name)].append(r["r_pass"])
    held = {l.strip() for f in a.exclude for l in open(f) if l.strip()}
    leaked = sorted(held & set(ev))
    print(f"tasks with evidence {len(ev)} | held-out ids given {len(held)} | held-out tasks among them {len(leaked)} (refused)")

    rows = []
    for t, src in ev.items():
        if t in held:
            continue
        n = sum(len(v) for v in src.values())
        k = sum(sum(v) for v in src.values())
        rows.append({"task": t, "n": n, "passes": int(k), "p": k / n, "sources": {s: f"{int(sum(v))}/{len(v)}" for s, v in src.items()}})
    keep = sorted((r for r in rows if a.lo <= r["p"] <= a.hi), key=lambda r: (-r["p"] * (1 - r["p"]), r["task"]))
    mixed_once = [r for r in rows if 0 < r["passes"] < r["n"]]
    print(f"solved at least once and failed at least once: {len(mixed_once)} | kept with {a.lo} <= p <= {a.hi}: {len(keep)}"
          f" | dropped as too hard (p < {a.lo}): {sum(0 < r['p'] < a.lo for r in rows)}, too easy (p > {a.hi}): {sum(a.hi < r['p'] < 1 for r in rows)}")
    if a.max_per_repo:  # the hidden test set is other repositories: keep one repo from dominating (most balanced first)
        seen, capped = collections.Counter(), []
        for r in keep:
            repo = r["task"].rsplit("-", 1)[0]
            seen[repo] += 1
            if seen[repo] <= a.max_per_repo:
                capped.append(r)
        print(f"repo cap {a.max_per_repo}: {len(keep)} -> {len(capped)} tasks")
        keep = capped
    by_n = collections.Counter(r["n"] for r in keep)
    print("kept tasks by amount of evidence (episodes: tasks):", dict(sorted(by_n.items())))
    exp_mixed = sum(1 - r["p"] ** 8 - (1 - r["p"]) ** 8 for r in keep) / max(len(keep), 1)
    exp_all = sum(1 - r["p"] ** 8 - (1 - r["p"]) ** 8 for r in mixed_once) / max(len(mixed_once), 1)
    print(f"expected share of mixed groups of 8 (binomial at each task's p): kept pool {exp_mixed:.1%} | every once-mixed task {exp_all:.1%}")
    print(f"mean p(1-p): kept pool {sum(r['p'] * (1 - r['p']) for r in keep) / max(len(keep), 1):.3f}"
          f" | every once-mixed task {sum(r['p'] * (1 - r['p']) for r in mixed_once) / max(len(mixed_once), 1):.3f}")
    repos = collections.Counter(r["task"].rsplit("-", 1)[0] for r in keep)
    print(f"repos in the kept pool {len(repos)} | most tasks from one repo {repos.most_common(3)}")
    if a.out:
        out = Path(a.out)
        out.write_text("".join(r["task"] + "\n" for r in keep))
        out.with_name(out.stem + "_stats.json").write_text(json.dumps(
            {"lo": a.lo, "hi": a.hi, "max_per_repo": a.max_per_repo, "screens": a.screens, "train": a.train, "tasks": len(keep),
             "expected_mixed_groups_of_8": round(exp_mixed, 4), "rows": keep}, indent=1))
        print(f"wrote {out} ({len(keep)} tasks) and {out.stem}_stats.json")


if __name__ == "__main__":
    main()
