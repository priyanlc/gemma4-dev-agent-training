import json, sys, statistics as st
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, "/workspace/grpo/code-thinkfree/pilot")
from episodes import episode_effort
def one(a):
    run, step, seed, d = a
    try: e = episode_effort(Path(d))
    except Exception: e = None
    return (run, step, Path(d).name, seed, e)
if __name__ == "__main__":
    ep = {}
    for run in ("1125a", "1126a", "1126b"):
        for l in open(f"/opt/grpo/runs/RTX6000-pilot-grpo31b-{run}/episodes.jsonl"):
            r = json.loads(l); ep[(run, r["step"], r["task"], r["seed"])] = r
    jobs = []
    for run in ("1125a", "1126a", "1126b"):
        for sd in sorted(Path(f"/opt/grpo/runs/RTX6000-pilot-grpo31b-{run}/rollouts").glob("step*")):
            for seedd in sd.glob("s[0-9]*"):
                for e in seedd.iterdir():
                    if (e / "llm_calls.jsonl.gz").exists(): jobs.append((run, int(sd.name[4:]), int(seedd.name[1:]), str(e)))
    with Pool(24) as p: out = p.map(one, jobs, chunksize=8)
    P = []; mism = 0
    for run, step, task, seed, e in out:
        r = ep.get((run, step, task, seed))
        if not r or not e or not r.get("effort"): continue
        if e["tokens_to_submit"] != r["effort"]["tokens_to_submit"]: mism += 1
        if r.get("resolved") and not r.get("over_budget"): P.append((e["tokens_to_submit"], e["action_tokens_to_submit"]))
    print("passes", len(P), "token mismatches vs log", mism)
    tot = sorted(t for t, _ in P); act = sorted(a for _, a in P)
    print("thinking share of tokens, passes: median %.2f" % st.median(1 - a / t for t, a in P))
    q = lambda v, x: sum(y <= x for y in v) / len(v)
    for x in (4000, 5000, 10000, 15500):
        f = q(tot, x); a = act[min(len(act) - 1, int(f * len(act)))]
        print("total <= %5d: %.3f of passes -> same share of action tokens at %d" % (x, f, a))
    print("action token percentiles", {p: act[int(p / 100 * (len(act) - 1))] for p in (5, 10, 25, 50, 75, 90, 95, 99, 100)})
    # share of passes that are short on total but not on action (and reverse) for candidate thresholds
    for z, fu, kn, bu in ((1300, 1700, 3600, 6000), (1400, 1800, 3800, 6200)):
        short_t = sum(t <= 4000 for t, _ in P); short_a = sum(a <= z for _, a in P); both = sum(t <= 4000 and a <= z for t, a in P)
        over = sum(a > bu for _, a in P); down = sum(a > kn for _, a in P)
        print((z, fu, kn, bu), "short total", short_t, "short action", short_a, "both", both, "| past knee", down, "vs total>10000", sum(t > 10000 for t, _ in P), "| past action budget", over)
