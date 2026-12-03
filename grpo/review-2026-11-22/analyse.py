"""Reward v3 on 1121a: signal decomposition, term validity, turn credit, IS weights. Reads episodes/rows/train_log in cwd."""
import json, collections, statistics as st, math, ast, gzip, sys

E = [json.loads(l) for l in open("episodes.jsonl")]
R = [json.loads(l) for l in open("rows.jsonl")]
T = [json.loads(l) for l in open("train_log.jsonl")]
ep = {(e["step"], e["task"], e["seed"]): e for e in E}
W = {"p": 1.0, "q": 0.3, "e": 0.2}


def terms(e):
    return {"p": e["r_pass"], "q": W["q"] * e["r_progress"], "e": W["e"] * e["r_empty"]}


def rew(e):
    return sum(terms(e).values())


def errkind(err):
    for k, s in [("timeout", "session timeout"), ("turns", "turns budget"), ("calls", "tool call budget"),
                 ("infra", "No space"), ("infra", "Sandbox execution error"), ("infra", "tar:"), ("ctx", "ContextWindow")]:
        if s in err:
            return k
    return "other" if err else "ok"


out = {}
# ---- 1. what got trained: episodes with scored rows
scored_eps = {(r["step"], r["task"], r["seed"]) for r in R if r["scored"]}
trained = [e for e in E if (e["step"], e["task"], e["seed"]) in scored_eps]
lost = [e for e in E if (e["step"], e["task"], e["seed"]) not in scored_eps]
out["episodes"] = len(E)
out["trained_eps"] = len(trained)
out["lost_by_kind"] = collections.Counter(errkind(e["error"]) for e in lost)
out["scorable_but_untrained"] = collections.Counter((errkind(e["error"]), e["r_pass"]) for e in lost if e["r_pass"] is not None)
out["trained_by_kind"] = collections.Counter(errkind(e["error"]) for e in trained)
out["trained_infra"] = [(e["step"], e["task"], e["error"][:90]) for e in trained if errkind(e["error"]) in ("infra", "other", "ctx")]

# ---- 2. per-step table
steps = []
for s in sorted({e["step"] for e in E}):
    es = [e for e in trained if e["step"] == s]
    fails = [e for e in es if e["r_pass"] == 0]
    steps.append(dict(step=s, trained=len(es), lost=sum(1 for e in lost if e["step"] == s),
                      pass_rate=round(sum(e["r_pass"] for e in es) / len(es), 3),
                      empty=round(sum(e["r_empty"] == -1 for e in es) / len(es), 3),
                      progress_fired=round(sum(e["r_progress"] > 0 for e in fails) / max(1, len(fails)), 3),
                      timeout=round(sum(errkind(e["error"]) == "timeout" for e in es) / len(es), 3)))
out["steps"] = steps

# ---- 3. advantage decomposition (row-weighted group mean, matches the trainer to 4e-6)
groups = collections.defaultdict(list)
for r in R:
    if r["scored"]:
        groups[(r["step"], r["task"])].append(ep[(r["step"], r["task"], r["seed"])])
ss = collections.Counter()
A_all, Ap_all = [], []
gstat = collections.Counter()
for k, es in groups.items():
    m = {t: sum(terms(e)[t] for e in es) / len(es) for t in "pqe"}
    a = [{t: terms(e)[t] - m[t] for t in "pqe"} for e in es]
    for x in a:
        for t in "pqe":
            ss[t] += x[t] ** 2
        ss["pq"] += 2 * x["p"] * x["q"]; ss["pe"] += 2 * x["p"] * x["e"]; ss["qe"] += 2 * x["q"] * x["e"]
        A_all.append(x["p"] + x["q"] + x["e"]); Ap_all.append(x["p"])
    ps = {e["r_pass"] for e in es}
    tot = sum((x["p"] + x["q"] + x["e"]) ** 2 for x in a)
    kind = "mixed" if len(ps) > 1 else ("all-pass" if ps == {1.0} else "all-fail")
    gstat[kind] += 1
    gstat[kind + "_ss"] += tot
    if kind != "mixed" and tot > 1e-9:
        gstat[kind + "_with_shaping_spread"] += 1
total = sum(v for k, v in ss.items())
out["ss_share"] = {k: round(v / total, 4) for k, v in ss.items()}
gs_tot = sum(v for k, v in gstat.items() if k.endswith("_ss"))
out["groups"] = {k: (round(v / gs_tot, 4) if k.endswith("_ss") else v) for k, v in gstat.items()}
mA, mP = st.mean(A_all), st.mean(Ap_all)
cov = sum((a - mA) * (b - mP) for a, b in zip(A_all, Ap_all))
out["corr_A_Apass"] = round(cov / math.sqrt(sum((a - mA) ** 2 for a in A_all) * sum((b - mP) ** 2 for b in Ap_all)), 4)
out["sign_flips"] = sum(1 for a, b in zip(A_all, Ap_all) if abs(b) > 1e-9 and a * b < 0)
out["fail_outranks_pass"] = 0
for es in groups.values():
    pr = [rew(e) for e in es if e["r_pass"] == 1]; fr = [rew(e) for e in es if e["r_pass"] == 0]
    if pr and fr and max(fr) >= min(pr):
        out["fail_outranks_pass"] += 1

# ---- 4. progress term
fails = [e for e in trained if e["r_pass"] == 0]
fired = [e for e in fails if e["r_progress"] > 0]
out["progress_fired"] = (len(fired), len(fails))
out["progress_values"] = collections.Counter(round(e["r_progress"], 2) for e in fired).most_common()
out["progress_over_budget_passes"] = sum(1 for e in fired if e["resolved"] and e["over_budget"])
# does progress fire more on sometimes-solved tasks?
task_pass = collections.defaultdict(list)
for e in trained:
    task_pass[(e["step"], e["task"])].append(e["r_pass"])
def solved_group(e):
    return any(task_pass[(e["step"], e["task"])])
out["progress_rate_fails_in_mixed_groups"] = (sum(1 for e in fired if solved_group(e)), sum(1 for e in fails if solved_group(e)))
out["progress_rate_fails_in_allfail_groups"] = (sum(1 for e in fired if not solved_group(e)), sum(1 for e in fails if not solved_group(e)))
# progress vs logged-only quality signals among fails
def mean(xs):
    xs = list(xs); return round(sum(xs) / len(xs), 3) if xs else None
nf = [e for e in fails if e["r_progress"] == 0 and e["r_empty"] == 0]
out["fails_progress_vs_not"] = {
    "localisation": (mean(e["r_localisation"] for e in fired), mean(e["r_localisation"] for e in nf)),
    "coverage": (mean(e["r_coverage"] for e in fired), mean(e["r_coverage"] for e in nf))}

# ---- 5. empty patch term
emp = [e for e in trained if e["r_empty"] == -1]
out["empty"] = (len(emp), len(trained))
out["empty_by_kind"] = collections.Counter(errkind(e["error"]) for e in emp)
out["empty_ok_calls"] = sorted(e["calls"] for e in emp if errkind(e["error"]) == "ok")
nonempty_fail = [e for e in fails if e["r_empty"] == 0]
out["timeout_share_empty_vs_nonempty_fail"] = (mean(errkind(e["error"]) == "timeout" for e in emp),
                                               mean(errkind(e["error"]) == "timeout" for e in nonempty_fail))

# ---- 6. turn credit: rows by kind
rows = [r for r in R if r["scored"]]
bykind = collections.defaultdict(list)
for r in rows:
    bykind[r["kind"]].append(r)
mass_tot = sum(abs(r["advantage"]) * r["weight"] * r["tokens"] for r in rows)
out["rows_by_kind"] = {k: dict(n=len(v), share=round(len(v) / len(rows), 3), tokens_mean=round(st.mean(r["tokens"] for r in v)),
                               weight_mean=round(st.mean(r["weight"] for r in v), 3),
                               grad_mass_share=round(sum(abs(r["advantage"]) * r["weight"] * r["tokens"] for r in v) / mass_tot, 3))
                       for k, v in sorted(bykind.items(), key=lambda kv: -len(kv[1]))}
edit_eps = collections.defaultdict(bool)
for r in rows:
    edit_eps[(r["step"], r["task"], r["seed"])] |= r["kind"] == "edit"
out["episodes_with_edit_row"] = (sum(edit_eps.values()), len(edit_eps))
out["zero_adv_rows"] = sum(abs(r["advantage"]) < 1e-9 for r in rows)

# ---- 7. IS weights per step
isw = []
for s in sorted({r["step"] for r in rows}):
    v = [r for r in rows if r["step"] == s]
    w = [r["weight"] for r in v]
    ess = sum(w) ** 2 / sum(x * x for x in w) / len(w)
    lo = sum(x <= 0.3301 for x in w); hi = sum(x >= 2.999 for x in w)
    long = sorted(v, key=lambda r: r["tokens"])[-len(v) // 3:]
    isw.append(dict(step=s, ess=round(ess, 3), clamp_low=lo, clamp_high=hi,
                    mean_log_ratio=round(st.mean(r["log_ratio"] for r in v), 3),
                    long_third_w=round(st.mean(r["weight"] for r in long), 3),
                    edit_w=round(st.mean([r["weight"] for r in v if r["kind"] == "edit"] or [0]), 3)))
out["is"] = isw

# ---- 8. token budget / caps
out["over_budget"] = collections.Counter((e["resolved"], e["r_pass"]) for e in E if e["over_budget"])

# ---- 9. repeats: same task drawn twice in 1121a, and tasks shared with 1120b
B = [json.loads(l) for l in gzip.open(sys.argv[1])] if len(sys.argv) > 1 else []
def rate(es):
    es = [e for e in es if e["r_pass"] is not None]
    return (sum(e["r_pass"] for e in es) / len(es), len(es)) if es else (None, 0)
tasks21 = collections.defaultdict(list)
for e in trained:
    tasks21[e["task"]].append(e)
rep = []
for t, es in tasks21.items():
    st_ = sorted({e["step"] for e in es})
    if len(st_) > 1:
        rep.append((t, [round(rate([e for e in es if e["step"] == s])[0], 2) for s in st_], st_))
out["repeats_1121a"] = rep
tb = collections.defaultdict(list)
for b in B:
    if b.get("r_pass") is not None:
        tb[b["task"]].append(b)
pairs = [(rate(tb[t])[0], rate(es)[0], t) for t, es in tasks21.items() if t in tb]
if pairs:
    d = [b - a for a, b, _ in pairs]
    out["vs_1120b"] = dict(tasks=len(pairs), mean_1120b=round(st.mean(a for a, _, _ in pairs), 3),
                          mean_1121a=round(st.mean(b for _, b, _ in pairs), 3), mean_diff=round(st.mean(d), 3),
                          sd_diff=round(st.stdev(d), 3), up=sum(x > 0 for x in d), down=sum(x < 0 for x in d),
                          ci95=round(1.96 * st.stdev(d) / math.sqrt(len(d)), 3))

# ---- 10. effort trend (logged)
def eff(e, k):
    x = e["effort"]; x = ast.literal_eval(x) if isinstance(x, str) else x
    return x.get(k)
out["effort_by_step"] = [(s, mean(eff(e, "thought_chars_per_turn") for e in trained if e["step"] == s),
                          mean(eff(e, "gen_tokens_per_turn") for e in trained if e["step"] == s)) for s in sorted({e["step"] for e in E})]
out["train_log"] = [(t["step"], round(t["grad_norm"], 4), round(t.get("pilot/groups_with_spread", 0), 3)) for t in T]

for k, v in out.items():
    print(f"{k}: {v}")
json.dump({k: (dict((str(a), b) for a, b in v.items()) if isinstance(v, dict) else v) for k, v in out.items()}, open("analysis.json", "w"), default=str, indent=1)
