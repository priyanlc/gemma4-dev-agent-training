"""Simulate reward variants on 1120b's episodes. Usage: python -I rw_sim.py TRAIN"""
import collections, json, math, sys
mean = lambda x: (lambda l: sum(l) / len(l) if l else float("nan"))(list(x))
tr = [r for r in map(json.loads, open(sys.argv[1])) if r.get("r_pass") is not None]
G = collections.defaultdict(list)
for r in tr:
    G[(r["step"], r["task"])].append(r)
kind = lambda v: (lambda s: "all_fail" if s == 0 else "all_pass" if s == len(v) else "mixed")(sum(r["r_pass"] for r in v))
tpt = sorted(r["effort"]["gen_tokens_per_turn"] for r in tr if r["step"] < 6)
print(f"tokens per turn, steps 0-5: p25 {tpt[len(tpt)//4]:.0f} p50 {tpt[len(tpt)//2]:.0f} p75 {tpt[3*len(tpt)//4]:.0f} p90 {tpt[int(.9*len(tpt))]:.0f}")

def cost(r, drop=()):
    return -min(0.3, sum(v for k, v in r["costs"].items() if k not in drop))

def verbosity(r, lo, hi):
    return -max(0.0, min(1.0, (r["effort"]["gen_tokens_per_turn"] - lo) / (hi - lo)))

VARIANTS = {
    "v2 (as run)": lambda r: {"pass": r["r_pass"], "shape": .3 * r["r_coverage"] + .2 * r["r_localisation"] + .1 * r["r_early"], "cost": cost(r), "verb": 0.0},
    "drop extra_submits + broad_test_runs": lambda r: {"pass": r["r_pass"], "shape": .3 * r["r_coverage"] + .2 * r["r_localisation"] + .1 * r["r_early"],
                                                       "cost": cost(r, ("extra_submits", "broad_test_runs")), "verb": 0.0},
    "+ verbosity 0.1 (250->500 tok/turn)": lambda r: {"pass": r["r_pass"], "shape": .3 * r["r_coverage"] + .2 * r["r_localisation"] + .1 * r["r_early"],
                                                      "cost": cost(r, ("extra_submits", "broad_test_runs")), "verb": .1 * verbosity(r, 250, 500)},
    "+ verbosity 0.2 (250->500 tok/turn)": lambda r: {"pass": r["r_pass"], "shape": .3 * r["r_coverage"] + .2 * r["r_localisation"] + .1 * r["r_early"],
                                                      "cost": cost(r, ("extra_submits", "broad_test_runs")), "verb": .2 * verbosity(r, 250, 500)},
    "pass only": lambda r: {"pass": r["r_pass"], "shape": 0.0, "cost": 0.0, "verb": 0.0},
}
print(f"\n{'variant':40} {'pass':>6} {'shape':>6} {'cost':>6} {'verb':>6} | corr(adv, pass adv) in mixed | sign conflicts | best fail vs worst pass | verb: corr with pass in mixed")
for name, f in VARIANTS.items():
    ss = collections.Counter()
    a, p, vb = [], [], []
    conflicts = n = 0
    best_fail, worst_pass = -9, 9
    for v in G.values():
        c = [f(r) for r in v]
        tot = [sum(x.values()) for x in c]
        mt = mean(tot)
        mk = {k: mean(x[k] for x in c) for k in c[0]}
        mp = mk["pass"]
        for x, t, r in zip(c, tot, v):
            for k in x:
                ss[k] += (x[k] - mk[k]) * (t - mt)
            if kind(v) == "mixed":
                a.append(t - mt); p.append(x["pass"] - mp); vb.append(x["verb"] - mk["verb"])
                conflicts += (t - mt) * (x["pass"] - mp) < 0; n += 1
            if r["r_pass"]:
                worst_pass = min(worst_pass, t)
            else:
                best_fail = max(best_fail, t)
    g = sum(ss.values())
    corr = lambda x, y: (sum(i * j for i, j in zip(x, y)) / math.sqrt(sum(i * i for i in x) * sum(j * j for j in y))) if any(x) and any(y) else float("nan")
    print(f"{name:40} {ss['pass']/g:6.1%} {ss['shape']/g:6.1%} {ss['cost']/g:6.1%} {ss['verb']/g:6.1%} | {corr(a, p):.3f} | {conflicts:3d}/{n} | {best_fail:.2f} vs {worst_pass:.2f} | {corr(vb, p):+.2f}")

# would a per-turn verbosity cost reward quitting early? relation with turns among fails, within group
d = []
for v in G.values():
    F = [r for r in v if not r["r_pass"]]
    if len(F) >= 4:
        F = sorted(F, key=lambda r: r["effort"]["gen_tokens_per_turn"])
        h = len(F) // 2
        d.append(mean(r["effort"]["turns_to_submit"] for r in F[:h]) - mean(r["effort"]["turns_to_submit"] for r in F[-h:]))
print(f"\namong fails in one group: the terser half takes {mean(d):+.1f} turns relative to the wordier half (n groups {len(d)})")
e = [r for r in tr if "empty_patch" in r["costs"]]
print(f"empty-patch episodes: {len(e)}, tokens per turn {mean(r['effort']['gen_tokens_per_turn'] for r in e):.0f} vs others {mean(r['effort']['gen_tokens_per_turn'] for r in tr if 'empty_patch' not in r['costs']):.0f}")
