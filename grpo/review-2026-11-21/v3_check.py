"""Re-score run 1120b's episodes with the v3 code (effective-submit boundary, v3 reward, stratified sampler) and
compare with the audit records. Run from /workspace/gemma4 with pilot/ and rewards/ staged beside this file:
    python3 stage-v3/v3_check.py results/audit-2026-11-21.jsonl"""
import collections, json, math, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pilot"))
import episodes as E  # noqa: E402
W = Path.cwd()
TASKS = {r: E.load_tasks(W / f"data/factory/{r}/tasks.jsonl") for r in ("iter1", "iter3")}

def one(job):
    step, root, out, res = job
    t, seed = res["instance_id"], res["seed"]
    ep = Path(out) / f"s{seed}" / t
    rng = random.Random(seed)
    rows, rw = E.rows_for_episode(ep, res, TASKS[root][t], 2, rng, 15500, "stratified")
    urows, _ = E.rows_for_episode(ep, res, TASKS[root][t], 2, random.Random(seed), 15500, "uniform")
    pool = E.turn_pool(E.agent_turns(ep)) if (ep / "llm_calls.jsonl.gz").exists() else []
    return {"step": step, "task": t, "seed": seed, **{k: rw[k] for k in E.REWARD_FIELDS}, "over": rw["over_budget"],
            "effort": rw["effort"], "kinds": [r["kind"] for r in rows], "ukinds": [r["kind"] for r in urows],
            "pool": len(pool), "has_edit": any(x["kind"] == "edit" for x in pool),
            "after": sum(1 for x in E.agent_turns(ep) if x["after_boundary"]) if pool else 0}

def main():
    audit = {}
    for l in open(sys.argv[1]):
        r = json.loads(l)
        if r["src"] == "train":
            audit[(r["step"], r["task"], r["seed"])] = r
    jobs = []
    run = W / "results/grpo31b/RTX6000-pilot-grpo31b-1120b"
    for sd in sorted(run.glob("step[0-9][0-9][0-9]")):
        for root in ("iter1", "iter3"):
            f = sd / root / "results.jsonl"
            if f.exists():
                jobs += [(int(sd.name[4:]), root, str(sd / root), json.loads(l)) for l in f.read_text().splitlines() if l.strip()]
    with ProcessPoolExecutor(4) as ex:
        recs = list(ex.map(one, jobs, chunksize=8))
    sc = [r for r in recs if r["r_pass"] is not None]
    mean = lambda x: (lambda l: sum(l) / len(l) if l else float("nan"))(list(x))
    print(f"episodes {len(recs)} | scored {len(sc)} | passes {sum(r['r_pass'] for r in sc):.0f} | over budget {sum(r['over'] for r in sc)}")
    diff = [(k, audit[k]["r_pass"], r["r_pass"]) for r in recs for k in [(r["step"], r["task"], r["seed"])] if k in audit and audit[k].get("r_pass") != r["r_pass"]]
    print(f"pass labels that differ from the first-submit rule: {len(diff)} {diff[:4]}")
    print(f"late-fix episodes {sum(bool(r['effort'] and r['effort']['late_fix']) for r in sc)} | episodes with post-terminal turns {sum(r['after'] > 0 for r in sc)} (mean {mean(r['after'] for r in sc):.1f} turns)")
    F = [r for r in sc if not r["r_pass"]]
    print(f"fails {len(F)} | with progress > 0: {sum(r['r_progress'] > 0 for r in F)} ({mean(r['r_progress'] > 0 for r in F):.1%}) | progress values {dict(sorted(collections.Counter(round(r['r_progress'], 2) for r in F).items()))}")
    print(f"empty patches {sum(r['r_empty'] < 0 for r in sc)} | of passes {sum(r['r_empty'] < 0 for r in sc if r['r_pass'])}")
    tot = lambda r: E.total_reward(r, "v3")
    G = collections.defaultdict(list)
    for r in sc:
        G[(r["step"], r["task"])].append(r)
    own_p = tot_ss = 0.0; bf, wp = -9, 9; a_, p_ = [], []
    for v in G.values():
        mt, mp = mean(tot(r) for r in v), mean(r["r_pass"] for r in v)
        mixed = 0 < sum(r["r_pass"] for r in v) < len(v)
        for r in v:
            a = tot(r) - mt
            own_p += (r["r_pass"] - mp) * a; tot_ss += a * a
            if mixed: a_.append(a); p_.append(r["r_pass"] - mp)
            if r["r_pass"]: wp = min(wp, tot(r))
            else: bf = max(bf, tot(r))
    corr = sum(x * y for x, y in zip(a_, p_)) / math.sqrt(sum(x * x for x in a_) * sum(y * y for y in p_))
    print(f"v3 on the real code: pass share of signal {own_p / tot_ss:.1%} | corr with pass-only in mixed groups {corr:.3f} | best fail {bf:.2f} vs worst pass {wp:.2f}")
    print(f"v3 totals: {dict(sorted(collections.Counter(round(tot(r), 2) for r in sc).items()))}")
    k2 = [r for r in sc if r["pool"] >= 2]
    print(f"sampler, {len(k2)} episodes with 2+ pool turns: stratified trains an edit turn in {mean('edit' in r['kinds'] for r in k2):.1%}, an action turn in "
          f"{mean(any(k in E.ACTION_KINDS for k in r['kinds']) for r in k2):.1%} | uniform: {mean('edit' in r['ukinds'] for r in k2):.1%}, {mean(any(k in E.ACTION_KINDS for k in r['ukinds']) for r in k2):.1%}"
          f" | episodes with an edit turn in the pool {mean(r['has_edit'] for r in k2):.1%}")
    print(f"row kinds, stratified: {dict(collections.Counter(k for r in k2 for k in r['kinds']).most_common())}")

main()
