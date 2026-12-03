"""Checks and training-list pick for a 4-seed T 1.0 screen (finalize_step3_s1f.py generalised for the 1121a pool:
the S1-9min-t6144 screen on the CPU node and the 73-task screen on the Spark).

Run from the workspace root (/workspace/gemma4 or ~/gemma4) with the reward code staged beside this file's parent:
    <stage>/pilot/episodes.py  <stage>/rewards/{detectors,reward}.py  <stage>/finalize_screen.py
    python <stage>/finalize_screen.py RESULTS_DIR BUNDLE_LABEL [--compare IDS_FILE] [--write IDS_OUT]

1. seed diversity: a task's seeds must not give the same first reply
2. reward v2 on every episode (pilot/episodes.episode_rewards, pass counted only within the token budget)
3. identical patches of one task must be graded alike
4. training list: tasks solved within budget on some but not all seeds, most balanced first (as pick_train31b.py)
--write saves scored_v2.jsonl in the results dir and the mixed-task list to IDS_OUT (+ _stats.json).
"""
import collections, gzip, hashlib, json, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pilot"))
import episodes as E  # noqa: E402

W = Path.cwd()
ARGV = [x for x in sys.argv[1:]]
OUT, LABEL = W / ARGV[0], ARGV[1]
OPT = {ARGV[i]: ARGV[i + 1] for i in range(2, len(ARGV) - 1, 2)}
BUDGET = 15500  # 9-minute bundle x ~29 tokens/s on the scorer
ROOTS = [r for r in ("iter1", "iter3") if (OUT / r / "results.jsonl").exists()]
TASKS = {r: E.load_tasks(W / f"data/factory/{r}/tasks.jsonl") for r in ROOTS}


def one(job):
    root, res = job
    t, seed = res["instance_id"], res["seed"]
    ep = OUT / root / f"s{seed}" / t
    rec = {"root": root, "task": t, "seed": seed, "resolved": res.get("resolved"), "seconds": res.get("seconds"),
           "tool_calls": res.get("tool_calls")}
    try:
        rw = E.episode_rewards(ep, res, TASKS[root][t], BUDGET)
        d = rw.pop("detected") or {}
        rec.update(rw=rw, total=None if rw["r_pass"] is None else round(E.total_reward(rw), 4),
                   det={k: d.get(k) for k in ("resolved", "coverage", "first_source_edit_in_gold_file", "broke_build",
                                              "regressions", "failed_edits", "redundant_submits", "scratch_files")})
    except Exception as e:  # noqa: BLE001
        rec["exception"] = repr(e)[:300]
    patch = (ep / "patch.diff").read_bytes() if (ep / "patch.diff").exists() else b""
    rec["patch_sha"] = hashlib.sha1(patch).hexdigest()[:12] if patch.strip() else None
    f = ep / "llm_calls.jsonl.gz"
    rec["first_reply"] = None
    if f.exists():
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("tools_sha"):
                    rec["first_reply"] = hashlib.sha1(json.dumps(r.get("token_ids")).encode()).hexdigest()[:12]
                    break
    return rec


def main():
    jobs = []
    for root in ROOTS:
        f = OUT / root / "results.jsonl"
        if f.exists():
            jobs += [(root, json.loads(l)) for l in f.read_text().splitlines() if l.strip()]
    with ProcessPoolExecutor(8) as ex:
        recs = list(ex.map(one, jobs, chunksize=8))
    n = len(recs)
    print(f"{LABEL}: episodes {n} | tasks {len({r['task'] for r in recs})}")

    # 1. seed diversity
    by = collections.defaultdict(list)
    for r in recs:
        by[r["task"]].append(r)
    multi = {t: v for t, v in by.items() if len(v) >= 2}
    same_all = [t for t, v in multi.items() if len({r["first_reply"] for r in v}) == 1]
    some_dup = [t for t, v in multi.items() if len({r["first_reply"] for r in v}) < len(v)]
    print(f"\n1. seed diversity: tasks with 2+ seeds {len(multi)} | all first replies identical {len(same_all)} | any two identical {len(some_dup)}")

    # 2. reward v2
    exc = [r for r in recs if "exception" in r]
    sc = [r for r in recs if r.get("total") is not None]
    P = [r for r in sc if r["rw"]["r_pass"] == 1.0]
    F = [r for r in sc if r["rw"]["r_pass"] == 0.0]
    over = [r for r in sc if r["rw"]["over_budget"] and r["resolved"]]
    print(f"\n2. reward v2: scored {len(sc)} | exceptions {len(exc)} | unscorable (errored episodes) {n - len(sc) - len(exc)}")
    for r in exc[:5]:
        print("   EXC", r["task"], r["seed"], r["exception"])
    if P and F:
        print(f"   passes {len(P)} (resolved {sum(bool(r['resolved']) for r in sc)}, of which over the {BUDGET}-token budget {len(over)}) | fails {len(F)}")
        print(f"   total reward: lowest pass {min(r['total'] for r in P):.3f} | highest fail {max(r['total'] for r in F):.3f} | mean pass {st.mean(r['total'] for r in P):.3f} | mean fail {st.mean(r['total'] for r in F):.3f}")
        print(f"   passes with the localisation bonus {100 * st.mean(r['rw']['r_localisation'] for r in P):.1f}% | fails {100 * st.mean(r['rw']['r_localisation'] for r in F):.1f}%")
        print(f"   mean cost: passes {-st.mean(r['rw']['r_cost'] for r in P):.3f} | fails {-st.mean(r['rw']['r_cost'] for r in F):.3f}")
        cc = collections.Counter(k for r in sc for k, v in (r["rw"].get("costs") or {}).items() if v)
        print(f"   episodes charged per cost term: {dict(cc.most_common())}")
        tts = [r["rw"]["effort"]["tokens_to_submit"] for r in sc if r["rw"].get("effort")]
        print(f"   tokens to first submit: p50 {st.median(tts):.0f} p90 {sorted(tts)[int(.9 * len(tts))]} max {max(tts)} | episodes over budget {sum(t > BUDGET for t in tts)}")

    # 3. identical patches graded alike
    g = collections.defaultdict(list)
    for r in sc:
        if r["patch_sha"]:
            g[(r["task"], r["patch_sha"])].append(bool(r["resolved"]))
    dup = {k: v for k, v in g.items() if len(v) >= 2}
    bad = {k: v for k, v in dup.items() if len(set(v)) > 1}
    print(f"\n3. identical-patch sets {len(dup)} | graded inconsistently {len(bad)} {sorted(k[0] for k in bad)[:6]}")

    # 4. training list
    def pick(key):
        per = collections.defaultdict(list)
        for r in sc:
            per[r["task"]].append(key(r))
        # as pick_train31b.py: errored episodes (session timeout, resolved null) are left out, the task stays
        full = {t: v for t, v in per.items() if len(v) >= 2}
        hist = collections.Counter(sum(v) for v in full.values() if len(v) == 4)
        mixed = sorted((t for t, v in full.items() if 0 < sum(v) < len(v)),
                       key=lambda t: (-(sum(full[t]) / len(full[t])) * (1 - sum(full[t]) / len(full[t])), t))
        return full, hist, mixed
    full, hist, mixed = pick(lambda r: r["rw"]["r_pass"] == 1.0)
    _, hist_raw, mixed_raw = pick(lambda r: bool(r["resolved"]))
    root_of = {r["task"]: r["root"] for r in recs}
    repos = {TASKS[root_of[t]][t]["repo"] for t in mixed}
    cmp = OPT.get("--compare")
    cur = [l.strip() for l in (W / cmp).read_text().splitlines() if l.strip()] if cmp else []
    print(f"\n4. tasks with 2+ scored seeds {len(full)} of {len(by)} (all 4 scored: {sum(len(v) == 4 for v in full.values())}) | solved-seed histogram of the 4-seed tasks (within budget) {dict(sorted(hist.items()))}")
    print(f"   mixed tasks {len(mixed)} ({dict(collections.Counter(root_of[t] for t in mixed))}, {len(repos)} repos) | without the budget rule {len(mixed_raw)} {dict(sorted(hist_raw.items()))}")
    print(f"   against {cmp}: in both {len(set(mixed) & set(cur))} | new {len(set(mixed) - set(cur))} | dropped {len(set(cur) - set(mixed))}")
    drop = set(cur) - set(mixed)
    print(f"   dropped tasks now: always solved {sum(sum(full[t]) == len(full[t]) for t in drop if t in full)} | never solved {sum(sum(full[t]) == 0 for t in drop if t in full)} | incomplete {sum(t not in full for t in drop)}")

    if "--write" in OPT:
        dst = W / OPT["--write"]
        with open(OUT / "scored_v2.jsonl", "w") as fh:
            for r in recs:
                fh.write(json.dumps(r) + "\n")
        dst.write_text("\n".join(mixed) + "\n")
        dst.with_name(dst.stem + "_stats.json").write_text(json.dumps(
            {"results": str(OUT), "bundle": LABEL, "token_budget": BUDGET, "tasks": len(full), "episodes": n, "resolved": sum(bool(r["resolved"]) for r in sc),
             "passes_within_budget": len(P), "pass_count_hist": {str(k): v for k, v in sorted(hist.items())}, "mixed": len(mixed),
             "mixed_by_root": dict(collections.Counter(root_of[t] for t in mixed)), "mixed_repos": len(repos),
             "compare": cmp, "overlap": len(set(mixed) & set(cur))}, indent=1))
        print(f"\nwrote {OUT}/scored_v2.jsonl, {dst} ({len(mixed)} tasks) and its _stats.json")


if __name__ == "__main__":
    main()
