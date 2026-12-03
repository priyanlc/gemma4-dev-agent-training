"""Reward re-evaluation on 1120b's training episodes (768) and the S1-9min screen (1,512, base policy, T 1.0).
Usage: python -I rw_eval.py TRAIN_EPISODES_JSONL SCREEN_SCORED_JSONL
"""
import collections, json, math, random, sys

W = {"pass": 1.0, "cov": 0.3, "loc": 0.2, "early": 0.1, "cost": 1.0}
TERMS = ("pass", "cov", "loc", "early", "cost")
COST_KEYS = ("scratch_files", "extra_submits", "no_check_after_edit", "failed_edits", "empty_patch", "broad_test_runs",
             "oversized", "outside_calls", "pip_installs")


def comp(rw):
    return {"pass": rw["r_pass"], "cov": W["cov"] * rw["r_coverage"], "loc": W["loc"] * rw["r_localisation"],
            "early": W["early"] * rw["r_early"], "cost": rw["r_cost"]}


def load_train(p):
    out = []
    for l in open(p):
        r = json.loads(l)
        if r.get("r_pass") is None:
            continue
        out.append({"g": (r["step"], r["task"]), "step": r["step"], "task": r["task"], "c": comp(r), "costs": r["costs"],
                    "effort": r.get("effort") or {}, "calls": r.get("calls"), "fge": r.get("first_gold_edit_call"),
                    "over": r.get("over_budget"), "resolved": r.get("resolved")})
    return out


def load_screen(p):
    out = []
    for l in open(p):
        r = json.loads(l)
        rw = r.get("rw")
        if not rw or rw.get("r_pass") is None:
            continue
        out.append({"g": r["task"], "task": r["task"], "c": comp(rw), "costs": rw["costs"], "effort": rw.get("effort") or {},
                    "calls": r.get("tool_calls"), "over": rw.get("over_budget"), "resolved": r.get("resolved")})
    return out


def groups(eps):
    g = collections.defaultdict(list)
    for e in eps:
        g[e["g"]].append(e)
    return g


def total(e):
    return sum(e["c"].values())


def gtype(v):
    s = sum(e["c"]["pass"] for e in v)
    return "all_fail" if s == 0 else "all_pass" if s == len(v) else "mixed"


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def decompose(G, label):
    """Share of the within-group sum of squared advantages carried by each term: sum_k cov(term_k, adv) = var(adv)."""
    print(f"\n== {label}: advantage = reward - group mean (dr_grpo, no std scaling)")
    types = collections.Counter(gtype(v) for v in G.values())
    print("   groups:", dict(types), "| episodes", sum(len(v) for v in G.values()))
    ss = collections.defaultdict(lambda: collections.defaultdict(float))
    n = collections.Counter()
    absadv = collections.defaultdict(list)
    for v in G.values():
        t = gtype(v)
        mt = mean(total(e) for e in v)
        mk = {k: mean(e["c"][k] for e in v) for k in TERMS}
        for e in v:
            adv = total(e) - mt
            absadv[t].append(abs(adv))
            n[t] += 1
            for k in TERMS:
                ss[t][k] += (e["c"][k] - mk[k]) * adv
    grand = sum(sum(d.values()) for d in ss.values())
    print(f"   {'group type':10} {'eps':>5} {'share of signal':>16} {'mean |adv|':>11} | within that type, share carried by: " + "  ".join(TERMS))
    for t in ("mixed", "all_pass", "all_fail"):
        tot = sum(ss[t].values())
        if not n[t]:
            continue
        print(f"   {t:10} {n[t]:5d} {tot / grand:16.1%} {mean(absadv[t]):11.3f} | " + "  ".join(f"{ss[t][k] / tot:6.1%}" for k in TERMS))
    allk = {k: sum(ss[t][k] for t in ss) for k in TERMS}
    print(f"   {'ALL':10} {sum(n.values()):5d} {1:16.1%} {mean(a for v in absadv.values() for a in v):11.3f} | " + "  ".join(f"{allk[k] / grand:6.1%}" for k in TERMS))


def within_corr(G, label):
    """In mixed groups: pooled within-group correlation of each shaped term with pass; and how the full advantage
    relates to the pass-only advantage."""
    print(f"\n== {label}: mixed groups only, association of each term with pass (centred within group)")
    xs = collections.defaultdict(list)
    ps, full = [], []
    wrong_sign = n = 0
    for v in G.values():
        if gtype(v) != "mixed":
            continue
        mp = mean(e["c"]["pass"] for e in v)
        mt = mean(total(e) for e in v)
        mk = {k: mean(e["c"][k] for e in v) for k in TERMS}
        for e in v:
            ps.append(e["c"]["pass"] - mp)
            full.append(total(e) - mt)
            for k in TERMS[1:]:
                xs[k].append(e["c"][k] - mk[k])
            n += 1
            wrong_sign += (total(e) - mt) * (e["c"]["pass"] - mp) < 0

    def corr(a, b):
        sa, sb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
        return sum(x * y for x, y in zip(a, b)) / (sa * sb) if sa and sb else float("nan")
    for k in TERMS[1:]:
        # mean weighted term among passes minus among fails, averaged within group
        d = []
        for v in G.values():
            if gtype(v) != "mixed":
                continue
            d.append(mean(e["c"][k] for e in v if e["c"]["pass"]) - mean(e["c"][k] for e in v if not e["c"]["pass"]))
        up, dn = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d)
        print(f"   {k:6} corr with pass {corr(xs[k], ps):+.2f} | pass-minus-fail gap (weighted) {mean(d):+.3f} | groups where passes score higher {up}, lower {dn}, equal {len(d) - up - dn}")
    print(f"   full advantage vs pass-only advantage: corr {corr(full, ps):.3f} | episodes whose advantage sign disagrees with pass {wrong_sign}/{n}")


def cost_table(eps, G, label):
    print(f"\n== {label}: cost terms (share of episodes charged; within mixed groups: fails minus passes)")
    P = [e for e in eps if e["c"]["pass"]]
    F = [e for e in eps if not e["c"]["pass"]]
    print(f"   {'term':20} {'all':>6} {'passes':>7} {'fails':>7} | mixed groups: charged more among fails / among passes / same | mean charge when hit")
    for k in COST_KEYS:
        a, p, f = (mean(k in e["costs"] for e in X) for X in (eps, P, F))
        more_f = more_p = same = 0
        for v in G.values():
            if gtype(v) != "mixed":
                continue
            d = mean(k in e["costs"] for e in v if not e["c"]["pass"]) - mean(k in e["costs"] for e in v if e["c"]["pass"])
            more_f += d > 1e-9
            more_p += d < -1e-9
            same += abs(d) <= 1e-9
        hit = [e["costs"][k] for e in eps if k in e["costs"]]
        print(f"   {k:20} {a:6.1%} {p:7.1%} {f:7.1%} | {more_f:3d} / {more_p:3d} / {same:3d} | {mean(hit) if hit else 0:.3f}")
    capped = mean(e["c"]["cost"] <= -0.3 + 1e-9 for e in eps)
    print(f"   cost at the 0.3 cap: {capped:.1%} of episodes | mean cost passes {mean(e['c']['cost'] for e in P):.3f} fails {mean(e['c']['cost'] for e in F):.3f}")


def fails_bonus(eps, label):
    F = [e for e in eps if not e["c"]["pass"]]
    b = [e["c"]["cov"] + e["c"]["loc"] + e["c"]["early"] for e in F]
    print(f"\n== {label}: shaping bonus collected by failing episodes (max 0.6)")
    print(f"   fails {len(F)} | mean bonus {mean(b):.3f} | bonus >= 0.5: {mean(x >= 0.5 for x in b):.1%} | bonus 0: {mean(x == 0 for x in b):.1%}")
    P = [e for e in eps if e["c"]["pass"]]
    bp = [e["c"]["cov"] + e["c"]["loc"] + e["c"]["early"] for e in P]
    print(f"   passes {len(P)} | mean bonus {mean(bp):.3f} | bonus >= 0.5: {mean(x >= 0.5 for x in bp):.1%}")


def trends(eps):
    print("\n== training: by block of 6 steps (different tasks per step until step 19, so read with the revisit table)")
    print(f"   {'steps':7} {'pass':>5} {'cov':>5} {'loc':>5} {'early':>6} {'cost':>6} {'fail bonus':>10} {'turns':>6} {'tokens':>7} {'tok/turn':>8} | cost flags: " + " ".join(k[:9] for k in COST_KEYS[:6]))
    for lo in range(0, 24, 6):
        B = [e for e in eps if lo <= e["step"] < lo + 6]
        F = [e for e in B if not e["c"]["pass"]]
        print(f"   {lo:2d}-{lo + 5:2d}   {mean(e['c']['pass'] for e in B):5.2f} {mean(e['c']['cov'] for e in B) / .3:5.2f} {mean(e['c']['loc'] for e in B) / .2:5.2f}"
              f" {mean(e['c']['early'] for e in B) / .1:6.2f} {mean(e['c']['cost'] for e in B):6.3f} {mean(e['c']['cov'] + e['c']['loc'] + e['c']['early'] for e in F):10.3f}"
              f" {mean(e['effort'].get('turns_to_submit', float('nan')) for e in B):6.1f} {mean(e['effort'].get('tokens_to_submit', float('nan')) for e in B):7.0f}"
              f" {mean(e['effort'].get('gen_tokens_per_turn', float('nan')) for e in B):8.0f} | "
              + " ".join(f"{mean(k in e['costs'] for e in B):9.2f}" for k in COST_KEYS[:6]))


def revisit(eps):
    """Tasks drawn twice: first visit (pass 1) vs second visit (steps 19+), 8 episodes each, same task."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for e in eps:
        by[e["task"]][e["step"]].append(e)
    pairs = [(t, sorted(v)) for t, v in by.items() if len(v) >= 2]
    print(f"\n== training: {len(pairs)} tasks were drawn twice (same task, 8 episodes each time, earlier vs later policy)")
    if not pairs:
        return
    gaps = [s[-1] - s[0] for _, s in pairs]
    print(f"   steps between visits: min {min(gaps)} median {sorted(gaps)[len(gaps) // 2]} max {max(gaps)}")
    fields = {"pass": lambda e: e["c"]["pass"], "coverage": lambda e: e["c"]["cov"] / .3, "localisation": lambda e: e["c"]["loc"] / .2,
              "early_edit": lambda e: e["c"]["early"] / .1, "cost": lambda e: e["c"]["cost"], "total reward": total,
              "turns to submit": lambda e: e["effort"].get("turns_to_submit", float("nan")),
              "tokens to submit": lambda e: e["effort"].get("tokens_to_submit", float("nan")),
              **{"flag " + k: (lambda e, k=k: float(k in e["costs"])) for k in COST_KEYS[:6]}}
    rng = random.Random(0)
    print(f"   {'measure':26} {'first':>8} {'second':>8} {'change':>8}  95% CI (bootstrap over tasks)   tasks up/down")
    for name, f in fields.items():
        d = []
        a_all, b_all = [], []
        for t, s in pairs:
            a, b = mean(f(e) for e in by[t][s[0]]), mean(f(e) for e in by[t][s[-1]])
            d.append(b - a)
            a_all.append(a)
            b_all.append(b)
        bs = sorted(mean(rng.choice(d) for _ in d) for _ in range(4000))
        print(f"   {name:26} {mean(a_all):8.3f} {mean(b_all):8.3f} {mean(d):+8.3f}  [{bs[100]:+.3f}, {bs[3899]:+.3f}]   {sum(x > 1e-9 for x in d)}/{sum(x < -1e-9 for x in d)}")


def efficiency_sim(G, label):
    """What the efficiency term (off in 1120b) would add at weight 0.1, and what low work goes with among passes."""
    ss_eff = ss_rest = 0.0
    wk, chk, sub = [], [], []
    for v in G.values():
        P = [e for e in v if e["c"]["pass"] and e["effort"].get("work") is not None]
        eff = {id(e): 0.0 for e in v}
        if len(P) >= 2:
            mu = mean(e["effort"]["work"] for e in P)
            sd = math.sqrt(mean((e["effort"]["work"] - mu) ** 2 for e in P))
            if sd > 1e-9:
                for e in P:
                    z = (e["effort"]["work"] - mu) / sd
                    eff[id(e)] = 0.1 * (0.5 - 1 / (1 + math.exp(-z)))
                    wk.append(z)
                    chk.append(float("no_check_after_edit" in e["costs"]))
                    sub.append(e["effort"].get("gen_tokens_per_turn", 0))
        mt = mean(total(e) + eff[id(e)] for e in v)
        me = mean(eff.values())
        for e in v:
            adv = total(e) + eff[id(e)] - mt
            ss_eff += (eff[id(e)] - me) * adv
            ss_rest += adv * adv
    print(f"\n== {label}: efficiency term simulated at weight 0.1: {ss_eff / ss_rest:.1%} of the advantage signal")
    lo = [c for z, c in zip(wk, chk) if z < 0]
    hi = [c for z, c in zip(wk, chk) if z >= 0]
    print(f"   among passes: no_check_after_edit in the faster half {mean(lo):.1%} vs the slower half {mean(hi):.1%}")


def main():
    tr, sc = load_train(sys.argv[1]), load_screen(sys.argv[2])
    Gt, Gs = groups(tr), groups(sc)
    print(f"training episodes {len(tr)} in {len(Gt)} groups of 8 | over-budget passes {sum(bool(e['over']) and bool(e['resolved']) for e in tr)}")
    print(f"screen episodes {len(sc)} in {len(Gs)} tasks of 4")
    decompose(Gt, "TRAINING 1120b")
    within_corr(Gt, "TRAINING 1120b")
    cost_table(tr, Gt, "TRAINING 1120b")
    fails_bonus(tr, "TRAINING 1120b")
    trends(tr)
    revisit(tr)
    efficiency_sim(Gt, "TRAINING 1120b")
    decompose(Gs, "SCREEN (base policy)")
    within_corr(Gs, "SCREEN (base policy)")
    cost_table(sc, Gs, "SCREEN (base policy)")
    fails_bonus(sc, "SCREEN (base policy)")
    print(f"\nmean agent turns per episode (training): {mean(e['effort'].get('turns_to_submit', float('nan')) for e in tr):.1f}; trained turns per episode: 2")


main()
