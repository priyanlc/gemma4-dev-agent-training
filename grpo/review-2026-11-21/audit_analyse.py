"""Checks behind the response to the critical review of reward v2.1 (21 Nov 2026).
Usage: python -I audit_analyse.py AUDIT.jsonl.gz [KAGGLE_TIME.json]
AUDIT comes from audit_extract.py: 768 training episodes of run 1120b and 1,512 screen episodes."""
import collections, gzip, json, math, random, statistics as st, sys

mean = lambda x: (lambda l: sum(l) / len(l) if l else float("nan"))(list(x))
pct = lambda x: f"{100 * x:.1f}%"
E = [json.loads(l) for l in gzip.open(sys.argv[1], "rt")]
CAL = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {"a": 1.32, "b": 0.0285}
BUDGET = 15500
TR = [e for e in E if e["src"] == "train"]
SC = [e for e in E if e["src"] == "screen"]
ok = lambda e: e.get("r_pass") is not None
W = {"cov": 0.3, "loc": 0.2, "early": 0.1}
total = lambda e: e["r_pass"] + .3 * e["r_cov"] + .2 * e["r_loc"] + .1 * e["r_early"] + e["r_cost"]
gkey = lambda e: (e["step"], e["task"]) if e["src"] == "train" else e["task"]


def groups(eps):
    g = collections.defaultdict(list)
    for e in eps:
        if ok(e):
            g[gkey(e)].append(e)
    return g


kind = lambda v: (lambda s: "all_fail" if s == 0 else "all_pass" if s == len(v) else "mixed")(sum(e["r_pass"] for e in v))


def boot(d, n=4000, seed=0):
    rng = random.Random(seed)
    bs = sorted(mean(rng.choice(d) for _ in d) for _ in range(n))
    return bs[int(.025 * n)], bs[int(.975 * n)]


print(f"episodes: training {len(TR)} (scored {sum(map(ok, TR))}), screen {len(SC)} (scored {sum(map(ok, SC))})")

# ---------------------------------------------------------------------------------------------------- A
print("\n=== A. Submit boundary: the grader scores the LAST submit, the token budget counts to the FIRST")
for name, eps in (("training", TR), ("screen", SC)):
    eps = [e for e in eps if ok(e)]
    res = [e for e in eps if e["resolved"]]
    multi = [e for e in eps if e["submits"] >= 2]
    changed = [e for e in eps if e["edits_between_first_and_last_submit"] > 0]
    late = [e for e in res if e["edits_between_first_and_last_submit"] > 0]
    print(f" {name}: episodes {len(eps)} | no submit {pct(mean(e['submits'] == 0 for e in eps))} | 2+ submits {pct(len(multi) / len(eps))}"
          f" | patch edited between first and last submit {len(changed)} ({pct(len(changed) / len(eps))})")
    print(f"   resolved {len(res)} | resolved after editing past the first submit {len(late)} ({pct(len(late) / max(len(res), 1))})"
          f" | pass rate of episodes that edited past the first submit {pct(mean(e['resolved'] for e in changed)) if changed else 'n/a'}")
    for lab, f in (("to first submit (current rule)", "tok_first_submit"), ("to last submit", "tok_last_submit"), ("whole episode", "tok_total")):
        over = [e for e in res if e[f] > BUDGET]
        print(f"   resolved over {BUDGET} tokens counted {lab}: {len(over)}")
    flip = [e for e in res if e["tok_first_submit"] <= BUDGET < e["tok_last_submit"]]
    print(f"   passes that the last-submit rule would turn into fails: {len(flip)} | of the late-fix passes, tokens first -> last submit: "
          + ", ".join(f"{e['tok_first_submit']}->{e['tok_last_submit']}" for e in late[:8]))
    sub = [e for e in eps if e["submits"]]
    print(f"   after the first submit: calls p50 {st.median(e['calls_after_first_submit'] for e in sub):.0f} mean {mean(e['calls_after_first_submit'] for e in sub):.1f}"
          f" | tokens mean {mean(e['tok_total'] - e['tok_first_submit'] for e in sub):.0f} ({pct(sum(e['tok_total'] - e['tok_first_submit'] for e in sub) / sum(e['tok_total'] for e in sub))} of all generated tokens)"
          f" | episodes with edits after the last submit (ungraded work) {pct(mean(e['edits_after_last_submit'] > 0 for e in sub))}")
print(" trend in training (is early submitting being learned?)")
for lo in range(0, 24, 6):
    B = [e for e in TR if ok(e) and lo <= e["step"] < lo + 6 and e["submits"]]
    print(f"   steps {lo:2d}-{lo + 5:2d}: first submit at call p50 {st.median(e['first_submit_call'] for e in B):.0f} | 2+ submits {pct(mean(e['submits'] >= 2 for e in B))}"
          f" | edited past first submit {pct(mean(e['edits_between_first_and_last_submit'] > 0 for e in B))} | tokens after first submit mean {mean(e['tok_total'] - e['tok_first_submit'] for e in B):.0f}")

# ---------------------------------------------------------------------------------------------------- B
print("\n=== B. Which turns are trained (K = 2 from the turns up to the first submit, plus one random later turn in the pool)")
tr = [e for e in TR if ok(e) and e.get("turns")]
exp_post = n_rows = 0
pre_n = []
for e in tr:
    usable = [t for t in e["turns"] if not t[4]]
    pre = [t for t in usable if not t[3]]
    post = [t for t in usable if t[3]]
    pool = len(pre) + (1 if post else 0)
    pre_n.append(len(pre))
    if pool:
        exp_post += (2 / pool if post else 0) if pool >= 2 else (1 if post else 0)
        n_rows += 2
print(f" turns up to the first submit: p50 {st.median(pre_n):.0f} mean {mean(pre_n):.1f} | trained share of those turns {pct(2 / mean(pre_n))}")
print(f" expected trained rows that are post-submit turns: {exp_post:.0f} of {n_rows} ({pct(exp_post / n_rows)})")
kinds = collections.Counter(); ktok = collections.Counter(); ksur = collections.Counter()
for e in tr:
    for t in e["turns"]:
        if t[3] or t[4] or t[1] is None:
            continue
        kinds[t[2]] += 1; ktok[t[2]] += t[0]; ksur[t[2]] += t[1]
tot_k, tot_s, tot_t = sum(kinds.values()), sum(ksur.values()), sum(ktok.values())
print(" pre-submit turns by kind: share of turns | share of tokens | share of surprisal (-sum log p) | mean tokens | mean surprisal per turn")
for k, n in kinds.most_common():
    print(f"   {k:7} {pct(n / tot_k):>6} | {pct(ktok[k] / tot_t):>6} | {pct(ksur[k] / tot_s):>6} | {ktok[k] / n:6.0f} | {ksur[k] / n:6.1f}")
conc, low, top2, unif2 = [], [], [], []
for e in tr:
    s = sorted((t[1] for t in e["turns"] if not t[3] and not t[4] and t[1] is not None), reverse=True)
    if len(s) < 4 or sum(s) <= 0:
        continue
    k = max(1, round(.2 * len(s)))
    conc.append(sum(s[:k]) / sum(s)); low.append(mean(x < 2.0 for x in s)); top2.append(sum(s[:2]) / sum(s)); unif2.append(2 / len(s))
print(f" inside an episode: the top 20% of turns hold {pct(mean(conc))} of the surprisal | turns with surprisal under 2 nats: {pct(mean(low))}"
      f" | two uniform turns hold {pct(mean(unif2))} on average, the two most surprising {pct(mean(top2))}")
# variance of a K=2 estimate of the episode's total surprisal: uniform vs surprisal-proportional (PPS) sampling
cv_u = []
for e in tr:
    s = [t[1] for t in e["turns"] if not t[3] and not t[4] and t[1] is not None]
    if len(s) < 4 or sum(s) <= 0:
        continue
    m = mean(s); var = mean((x - m) ** 2 for x in s)
    cv_u.append(math.sqrt(var) / m)
print(f" coefficient of variation of per-turn surprisal inside an episode: mean {mean(cv_u):.2f} (0 = every turn equally informative)")

# ---------------------------------------------------------------------------------------------------- C
print("\n=== C. Token budget against scorer time (Kaggle L4x4 fit: seconds = %.2f x turns + tokens / %.1f)" % (CAL["a"], 1 / CAL["b"]))
for name, eps in (("training", TR), ("screen", SC)):
    res = [e for e in eps if ok(e) and e["resolved"] and e.get("turns")]
    est = []
    for e in res:
        pre = [t for t in e["turns"] if not t[3]]
        est.append(CAL["a"] * len(pre) + CAL["b"] * e["tok_first_submit"])
    over_t = sum(x > 540 for x in est); over_tok = sum(e["tok_first_submit"] > BUDGET for e in res)
    both = sum(x > 540 and e["tok_first_submit"] > BUDGET for x, e in zip(est, res))
    near = sum(14800 < e["tok_first_submit"] <= BUDGET for e in res)
    print(f" {name}: resolved {len(res)} | over 15,500 tokens {over_tok} | estimated scorer time to first submit over 540 s: {over_t} (both {both})"
          f" | est. time p50 {st.median(est):.0f} s p90 {sorted(est)[int(.9 * len(est))]:.0f} s | passes between 14,800 and 15,500 tokens: {near}")
gs = [(e["gen_seconds"], e["seconds"]) for e in TR if ok(e) and e.get("gen_seconds") and e.get("seconds")]
print(f" our rollouts (training): generation is {pct(sum(g for g, _ in gs) / sum(s for _, s in gs))} of session time; tokens per session second {sum(e['tok_total'] for e in TR if ok(e)) / sum(e['seconds'] for e in TR if ok(e)):.1f}")

# ---------------------------------------------------------------------------------------------------- D
print("\n=== D. Gold proximity against functional progress (fail-to-pass tests that now pass)")
for name, eps in (("training", TR), ("screen", SC)):
    eps = [e for e in eps if ok(e)]
    F = [e for e in eps if not e["r_pass"] and not e["resolved"]]
    tasks = {e["task"]: e["f2p_n"] for e in eps}
    multi_t = sum(n >= 2 for n in tasks.values())
    print(f" {name}: tasks {len(tasks)} | with 2+ fail-to-pass tests {multi_t} ({pct(multi_t / len(tasks))}) | failing episodes {len(F)}")
    Fm = [e for e in F if e["f2p_n"] >= 2]
    q = lambda e: (e["f2p_n"] - e["f2p_failed"]) / e["f2p_n"] if e["f2p_n"] and e["parse_ok"] else 0.0
    print(f"   fails whose tests ran {pct(mean(e['tests_ran'] for e in F))} | collection or import error {pct(mean(e['collection_error'] for e in F))}"
          f" | fails on 2+ test tasks: {len(Fm)}, of which some fail-to-pass test now passes: {pct(mean(q(e) > 0 for e in Fm))}, mean progress {mean(q(e) for e in Fm):.2f}")
    print(f"   so partial test progress exists for {pct(sum(q(e) > 0 for e in F) / len(F))} of all failing episodes")
    for lab, sel in (("coverage 0", lambda e: e["r_cov"] == 0), ("coverage partial", lambda e: 0 < e["r_cov"] < 1), ("coverage 1", lambda e: e["r_cov"] == 1)):
        S = [e for e in Fm if sel(e)]
        if S:
            print(f"   fails on 2+ test tasks with {lab:17}: n {len(S):4d} | mean test progress {mean(q(e) for e in S):.2f} | any progress {pct(mean(q(e) > 0 for e in S))} | tests could not run {pct(mean(e['collection_error'] for e in S))}")
    # within-task: among the fails of one task, does higher gold bonus go with more test progress?
    by = collections.defaultdict(list)
    for e in Fm:
        by[gkey(e)].append(e)
    up = dn = eq = 0
    for v in by.values():
        if len(v) < 2:
            continue
        b = [.3 * e["r_cov"] + .2 * e["r_loc"] + .1 * e["r_early"] for e in v]; qq = [q(e) for e in v]
        mb, mq = mean(b), mean(qq)
        c = sum((x - mb) * (y - mq) for x, y in zip(b, qq))
        up += c > 1e-9; dn += c < -1e-9; eq += abs(c) <= 1e-9
    print(f"   inside one task's fails (2+ tests): gold bonus and test progress move together in {up} groups, opposite in {dn}, no relation or no variation in {eq}")
    big = [e for e in F if .3 * e["r_cov"] + .2 * e["r_loc"] + .1 * e["r_early"] >= 0.5]
    print(f"   fails collecting 0.5+ of gold bonus: {len(big)} ({pct(len(big) / len(F))} of fails) | of those on 2+ test tasks, share with zero test progress: "
          f"{pct(mean(q(e) == 0 for e in big if e['f2p_n'] >= 2)) if any(e['f2p_n'] >= 2 for e in big) else 'n/a'}")
    P = [e for e in eps if e["r_pass"]]
    print(f"   passes {len(P)} | with coverage 0 (fix somewhere else than gold) {pct(mean(e['r_cov'] == 0 for e in P))} | without the localisation bonus {pct(mean(e['r_loc'] == 0 for e in P))}"
          f" | flagged with a regression although resolved {sum(e['regressions'] > 0 or e['other_failed'] > 0 for e in P)}")
    print(f"   regressing fails: production detector {sum(e['regressions'] > 0 for e in F)}, corrected parse {sum(e['other_failed'] > 0 for e in F)}"
          f" | fails where every fail-to-pass test passes but another test broke: {sum(e['parse_ok'] and e['f2p_failed'] == 0 for e in F)}")
G = groups(TR)
af = [v for v in G.values() if kind(v) == "all_fail"]
mx = []
for v in af:
    m = mean(total(e) for e in v)
    mx.append(max(total(e) - m for e in v))
print(f" all-fail training groups {len(af)}: largest advantage handed to a failing episode: mean {mean(mx):.2f}, max {max(mx):.2f}, groups over +0.3: {sum(x > .3 for x in mx)}")
Gs = groups(SC)
afs = [v for v in Gs.values() if kind(v) == "all_fail"]
mxs = [max(total(e) - mean(total(x) for x in v) for e in v) for v in afs]
print(f" all-fail screen tasks {len(afs)} (groups of 4): mean {mean(mxs):.2f}, over +0.3: {sum(x > .3 for x in mxs)}")
# does the gold bonus among a task's fails predict that the task is solvable at all? (screen, tasks with >=1 fail)
sol, uns = [], []
for v in Gs.values():
    F = [e for e in v if not e["r_pass"]]
    if not F:
        continue
    b = mean(.3 * e["r_cov"] + .2 * e["r_loc"] + .1 * e["r_early"] for e in F)
    (sol if any(e["r_pass"] for e in v) else uns).append(b)
print(f" screen, mean gold bonus of a task's failing episodes: tasks solved at least once {mean(sol):.3f} (n {len(sol)}) | never solved {mean(uns):.3f} (n {len(uns)})")

# ---------------------------------------------------------------------------------------------------- E
print("\n=== E. early_edit: does editing the gold file earlier go with passing, once the task is held fixed?")
for name, eps in (("training", TR), ("screen", SC)):
    Gx = groups(eps)
    d, n_e = [], 0
    for v in Gx.values():
        P = [e["fge"] for e in v if e["r_pass"] and e["fge"]]; F = [e["fge"] for e in v if not e["r_pass"] and e["fge"]]
        if P and F:
            d.append(mean(P) - mean(F)); n_e += 1
    lo, hi = boot(d)
    print(f" {name}: groups with a gold edit on both sides {n_e} | first gold edit call, passes minus fails: {mean(d):+.1f} [{lo:+.1f}, {hi:+.1f}] | passes earlier in {sum(x < 0 for x in d)}, later in {sum(x > 0 for x in d)}")
    eps2 = [e for e in eps if ok(e) and e["fge"]]
    for lab, sel in (("by call 12", lambda c: c <= 12), ("call 13-20", lambda c: 12 < c <= 20), ("call 21-29", lambda c: 20 < c < 30), ("call 30+", lambda c: c >= 30)):
        S = [e for e in eps2 if sel(e["fge"])]
        print(f"   first gold edit {lab:10}: n {len(S):4d} | pass rate {pct(mean(e['r_pass'] for e in S))} | failed edits per episode {mean((e['costs'].get('failed_edits', 0)) / 0.02 for e in S):.2f}")
    none = [e for e in eps if ok(e) and not e["fge"]]
    print(f"   never edited a gold file: n {len(none)} | pass rate {pct(mean(e['r_pass'] for e in none))}")

# ---------------------------------------------------------------------------------------------------- F
print("\n=== F. Episodes left out of training, and how failures are classified")
for name, eps in (("training", TR), ("screen", SC)):
    out = [e for e in eps if not ok(e)]
    errs = collections.Counter((e["error"] or "none")[:45] for e in eps if ok(e) and e["error"])
    print(f" {name}: excluded (no verdict) {len(out)}: {[(e['task'], e['error']) for e in out][:4]}")
    print(f"   scored episodes with a harness error text (all counted as ordinary episodes): {dict(errs.most_common(5))}")
    cut = sum(any(t[4] for t in e.get('turns') or []) for e in eps if ok(e))
    print(f"   episodes with a turn cut at the length limit (those turns are not trainable): {cut} | resolved among timeouts: {sum(e['resolved'] for e in eps if ok(e) and 'timeout' in (e['error'] or ''))}")

# ---------------------------------------------------------------------------------------------------- G
print("\n=== G. Signal shares with the cross terms shown (training)")
comp = lambda e: {"pass": e["r_pass"], "bonus": .3 * e["r_cov"] + .2 * e["r_loc"] + .1 * e["r_early"], "cost": e["r_cost"]}
own = collections.Counter(); cross = collections.Counter(); tot = 0.0
for v in G.values():
    c = [comp(e) for e in v]
    mk = {k: mean(x[k] for x in c) for k in c[0]}
    for x in c:
        a = {k: x[k] - mk[k] for k in x}
        tot += sum(a.values()) ** 2
        for k in a:
            own[k] += a[k] ** 2
        for j, k in (("pass", "bonus"), ("pass", "cost"), ("bonus", "cost")):
            cross[(j, k)] += 2 * a[j] * a[k]
print(" own squared advantage: " + " | ".join(f"{k} {pct(v / tot)}" for k, v in own.items()))
print(" cross terms:           " + " | ".join(f"{j}x{k} {pct(v / tot)}" for (j, k), v in cross.items()))
print(" (the 72.7 / 19.8 / 7.5 split gives each term its own share plus half of each cross term it is in)")
npass = collections.Counter(int(sum(e["r_pass"] for e in v)) for v in G.values())
print(f" training groups by number of passes: {dict(sorted(npass.items()))} | groups with exactly two passes (efficiency would be rank-only): {npass[2]}")
