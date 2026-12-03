"""Replay of reward variants and turn-sampling schemes on run 1120b's episodes (audit records).
Usage: python -I audit_sim.py AUDIT.jsonl.gz"""
import collections, gzip, json, math, random, statistics as st, sys
mean = lambda x: (lambda l: sum(l) / len(l) if l else float("nan"))(list(x))
E = [json.loads(l) for l in gzip.open(sys.argv[1], "rt")]
TR = [e for e in E if e["src"] == "train" and e.get("r_pass") is not None]
BUDGET = 15500
G = collections.defaultdict(list)
for e in TR:
    G[(e["step"], e["task"])].append(e)
kind = lambda v: (lambda s: "all_fail" if s == 0 else "all_pass" if s == len(v) else "mixed")(sum(e["r_pass"] for e in v))

def q(e):  # verified progress: share of fail-to-pass tests passing, only when nothing else broke
    if not e["f2p_n"] or not e["parse_ok"] or e["broke_build"] or e["other_failed"]:
        return 0.0
    return (e["f2p_n"] - e["f2p_failed"]) / e["f2p_n"]

def eff_submit_tokens(e):  # tokens to the submit that captured the final patch
    return e["tok_last_submit"] if e["edits_between_first_and_last_submit"] > 0 else e["tok_first_submit"]

def passed(e, rule="first"):
    if not e["resolved"]:
        return 0.0
    return float((e["tok_first_submit"] if rule == "first" else eff_submit_tokens(e)) <= BUDGET)

V = {
 "v2.1 as deployed": lambda e: {"pass": e["r_pass"], "other": .3 * e["r_cov"] + .2 * e["r_loc"] + .1 * e["r_early"]
                                 - min(.3, sum(v for k, v in e["costs"].items()))},
 "pass only (effective submit)": lambda e: {"pass": passed(e, "eff"), "other": 0.0},
 "v3a: pass + 0.3 Q on fails - 0.2 empty": lambda e: {"pass": passed(e, "eff"),
                                 "other": (1 - passed(e, "eff")) * .3 * q(e) - (.2 if e["empty_patch"] else 0.0)},
 "v3b: v3a + 0.15 E on passes": lambda e: {"pass": passed(e, "eff"),
                                 "other": (1 - passed(e, "eff")) * .3 * q(e) - (.2 if e["empty_patch"] else 0.0)
                                 + passed(e, "eff") * .15 * max(0.0, 1 - eff_submit_tokens(e) / BUDGET)},
 "reviewer v3: S(1+.15E) + (1-S).15Q - .05I": lambda e: {"pass": passed(e, "eff"),
                                 "other": passed(e, "eff") * .15 * max(0.0, 1 - eff_submit_tokens(e) / BUDGET)
                                 + (1 - passed(e, "eff")) * .15 * q(e) - (.05 if e["empty_patch"] else 0.0)},
}
print(f"{'variant':44} {'pass share':>10} {'other':>7} | signal by group kind: mixed / all-pass / all-fail | corr with pass-only | sign conflicts | best fail vs worst pass | all-fail groups: max adv to a fail (mean, max)")
for name, f in V.items():
    own = collections.Counter(); by = collections.Counter(); a_all, p_all = [], []; conf = n = 0; bf, wp = -9, 9; mx = []
    for v in G.values():
        c = [f(e) for e in v]; t = [x["pass"] + x["other"] for x in c]; mt = mean(t); mp = mean(x["pass"] for x in c); mo = mean(x["other"] for x in c)
        k = kind(v)
        for x, tt in zip(c, t):
            a = tt - mt
            own["pass"] += (x["pass"] - mp) * a; own["other"] += (x["other"] - mo) * a; by[k] += a * a
            if k == "mixed":
                a_all.append(a); p_all.append(x["pass"] - mp); conf += a * (x["pass"] - mp) < 0; n += 1
            if x["pass"]: wp = min(wp, tt)
            else: bf = max(bf, tt)
        if k == "all_fail":
            mx.append(max(tt - mt for tt in t))
    tot = sum(own.values())
    corr = sum(x * y for x, y in zip(a_all, p_all)) / math.sqrt(sum(x * x for x in a_all) * sum(y * y for y in p_all))
    print(f"{name:44} {own['pass'] / tot:10.1%} {own['other'] / tot:7.1%} | {by['mixed'] / tot:6.1%} / {by['all_pass'] / tot:5.1%} / {by['all_fail'] / tot:5.1%} | {corr:.3f} | {conf:3d}/{n} | {bf:.2f} vs {wp:.2f} | {mean(mx):.2f}, {max(mx):.2f}")

print("\npass label under the effective-submit rule: passes", sum(passed(e, 'eff') for e in TR), "vs first-submit rule", sum(passed(e, 'first') for e in TR), "| episodes whose label changes", sum(passed(e, 'eff') != passed(e, 'first') for e in TR))

# ---- which turns get trained
rng = random.Random(0)
def pool(e, upto="first"):
    out, seen_sub = [], False
    for i, t in enumerate(e["turns"]):
        if t[4]:
            continue
        if t[3] and upto == "first":
            continue
        out.append(t)
    return out
has_edit = has_act = 0; n_eps = 0; e_turns = []; act_share = []
p_edit_u, p_act_u = [], []
for e in TR:
    p = [t for t in e["turns"] if not t[3] and not t[4]]
    if len(p) < 2:
        continue
    n_eps += 1
    T = len(p); ne = sum(t[2] == "edit" for t in p); na = sum(t[2] in ("edit", "check", "test", "submit") for t in p)
    e_turns.append(ne); act_share.append(na / T)
    p_edit_u.append(1 - (math.comb(T - ne, 2) / math.comb(T, 2)))
    p_act_u.append(1 - (math.comb(T - na, 2) / math.comb(T, 2)))
print(f"\nturn sampling, {n_eps} episodes: edit turns per episode mean {mean(e_turns):.1f} (none in {mean(x == 0 for x in e_turns):.1%} of episodes) | action turns (edit, check, test, submit) are {mean(act_share):.1%} of turns")
print(f"   uniform K=2 (now): an edit turn is trained in {mean(p_edit_u):.1%} of episodes, any action turn in {mean(p_act_u):.1%}")
print(f"   stratified K=2 (one action turn + one reading turn): an action turn in {mean(x > 0 for x in act_share):.1%} of episodes, an edit turn in about {mean((ne / max(1, round(a * T))) if a > 0 else 0 for ne, a, T in zip(e_turns, act_share, [len([t for t in e['turns'] if not t[3] and not t[4]]) for e in TR if len([t for t in e['turns'] if not t[3] and not t[4]]) >= 2])):.1%}")
# turn-count weighting: how different are episode lengths inside a group
ratio = []
for v in G.values():
    T = [len([t for t in e["turns"] if not t[3] and not t[4]]) for e in v]
    T = [x for x in T if x]
    if len(T) >= 2:
        ratio.append(max(T) / min(T))
tp = [len([t for t in e["turns"] if not t[3] and not t[4]]) for e in TR if e["r_pass"]]; tf = [len([t for t in e["turns"] if not t[3] and not t[4]]) for e in TR if not e["r_pass"]]
print(f"   turns to submit: passes mean {mean(tp):.1f}, fails {mean(tf):.1f} | longest/shortest episode inside a group: median ratio {st.median(ratio):.1f}")
