import json, collections, statistics as st, numpy as np
ep = {}
for run in ("1123a", "1125a", "1126a", "1126b"):
    for l in open(f"/opt/grpo/runs/RTX6000-pilot-grpo31b-{run}/episodes.jsonl"):
        r = json.loads(l)
        if r.get("r_pass") is not None: ep[(run, r["step"], r["task"], r["seed"])] = r
rows = []; miss = 0
for l in open("/workspace/grpo/tmp-think_turns.jsonl"):
    t = json.loads(l); e = ep.get((t["run"], t["step"], t["task"], t["seed"]))
    if e is None or not t.get("turns"): miss += 1; continue
    T = [x for x in t["turns"] if not x[3]]
    if not T: miss += 1; continue
    kinds = [x[0] for x in T]; th = [x[1] for x in T]
    fe = kinds.index("edit") if "edit" in kinds else None
    m = lambda v: (sum(v) / len(v)) if v else None
    f = {"all turns": m(th), "first turn": th[0],
         "before first edit (reads)": m(th[:fe]) if fe else (m(th) if fe is None else None),
         "first edit turn": th[fe] if fe is not None else None,
         "later edit turns": m([th[i] for i in range(len(T)) if kinds[i] == "edit" and i != fe]),
         "turn after a test/check": m([th[i] for i in range(1, len(T)) if kinds[i-1] in ("test", "check")]),
         "test/check turns": m([th[i] for i in range(len(T)) if kinds[i] in ("test", "check")]),
         "submit turn": m([th[i] for i in range(len(T)) if kinds[i] == "submit"]),
         "n turns before first edit": fe if fe is not None else None,
         "n test/check turns": sum(k in ("test", "check") for k in kinds),
         "n edit turns": kinds.count("edit"), "n turns": len(T),
         "total thinking chars": sum(th)}
    ok = bool(e.get("resolved")) and not e.get("over_budget")
    rows.append((t["run"], t["step"], t["task"], ok, f))
print("attempts", len(rows), "unmatched", miss)
G = collections.defaultdict(list)
for r in rows: G[r[:3]].append(r)
mixed = [v for v in G.values() if 0 < sum(r[3] for r in v) < len(v)]
print("mixed groups", len(mixed), "attempts", sum(map(len, mixed)))
print("%-28s %8s %8s %7s %6s  %s" % ("feature", "pass", "fail", "diff", "se", "pass rate by within-task quartile (low->high)"))
for k in rows[0][4]:
    d = []; pm = []; fm = []; q = collections.defaultdict(list)
    for v in mixed:
        p = [r[4][k] for r in v if r[3] and r[4][k] is not None]; f = [r[4][k] for r in v if not r[3] and r[4][k] is not None]
        if p and f: d.append(st.mean(p) - st.mean(f)); pm.append(st.mean(p)); fm.append(st.mean(f))
        s = sorted([r for r in v if r[4][k] is not None], key=lambda r: r[4][k])
        if len(s) >= 4:
            for i, r in enumerate(s): q[i * 4 // len(s)].append(r[3])
    print("%-28s %8.1f %8.1f %+7.1f %6.1f  %s  groups %d" % (k, st.mean(pm), st.mean(fm), st.mean(d), st.stdev(d) / len(d) ** .5,
          [round(st.mean(q[i]), 2) for i in range(4)], len(d)))
# joint within-task linear probability model on standardised features
ks = ["first turn", "before first edit (reads)", "first edit turn", "submit turn", "n turns before first edit", "n turns"]
X = []; y = []
for v in mixed:
    vv = [r for r in v if all(r[4][k] is not None for k in ks)]
    if len(vv) < 3 or len({r[3] for r in vv}) < 2: continue
    a = np.array([[r[4][k] for k in ks] for r in vv], float); b = np.array([r[3] for r in vv], float)
    X.append(a - a.mean(0)); y.append(b - b.mean())
X = np.vstack(X); y = np.concatenate(y); sd = X.std(0); Xs = X / sd
beta, *_ = np.linalg.lstsq(Xs, y, rcond=None)
res = y - Xs @ beta; cov = np.linalg.inv(Xs.T @ Xs) * (res @ res) / (len(y) - len(ks) - len(mixed))
print("joint model (pass-rate points per 1 within-task SD), n", len(y))
for k, b, s, d in zip(ks, beta, np.sqrt(np.diag(cov)), sd): print("  %-28s %+5.1f  se %.1f   (1 SD = %.0f)" % (k, 100 * b, 100 * s, d))
# very low thinking on the first edit: absolute buckets inside mixed groups
for k, cuts in (("first edit turn", [200, 500, 1000, 2000, 4000]), ("before first edit (reads)", [150, 300, 500, 800, 1200]), ("submit turn", [50, 150, 300, 600])):
    b = collections.defaultdict(list)
    for v in mixed:
        base = st.mean(r[3] for r in v)
        for r in v:
            x = r[4][k]
            if x is not None: b[sum(x >= c for c in cuts)].append(r[3] - base)
    print(k, "cuts", cuts, "pass rate minus task mean:", [(round(100 * st.mean(b[i]), 1), len(b[i])) for i in sorted(b)])
