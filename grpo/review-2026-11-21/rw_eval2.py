"""Follow-up checks. Usage: python -I rw_eval2.py TRAIN SCREEN S1F_IDS S19_IDS"""
import collections, json, math, random, sys
mean = lambda x: (lambda l: sum(l) / len(l) if l else float("nan"))(list(x))
tr = [json.loads(l) for l in open(sys.argv[1])]
tr = [r for r in tr if r.get("r_pass") is not None]
sc = [json.loads(l) for l in open(sys.argv[2])]
s1f = [l.strip() for l in open(sys.argv[3]) if l.strip()]
s19 = set(l.strip() for l in open(sys.argv[4]) if l.strip())

G = collections.defaultdict(list)
for r in tr:
    G[(r["step"], r["task"])].append(r)
kind = lambda v: (lambda s: "all_fail" if s == 0 else "all_pass" if s == len(v) else "mixed")(sum(r["r_pass"] for r in v))

print("1. what passing episodes look like next to failing ones IN THE SAME GROUP (mixed groups, pass minus fail)")
for name, f in (("turns to submit", lambda r: r["effort"]["turns_to_submit"]), ("tokens to submit", lambda r: r["effort"]["tokens_to_submit"]),
                ("tokens per turn", lambda r: r["effort"]["gen_tokens_per_turn"]), ("thought chars per turn", lambda r: r["effort"]["thought_chars_per_turn"]),
                ("tool calls", lambda r: r["calls"])):
    d = [mean(f(r) for r in v if r["r_pass"]) - mean(f(r) for r in v if not r["r_pass"]) for v in G.values() if kind(v) == "mixed"]
    P = mean(f(r) for v in G.values() if kind(v) == "mixed" for r in v if r["r_pass"])
    F = mean(f(r) for v in G.values() if kind(v) == "mixed" for r in v if not r["r_pass"])
    print(f"   {name:24} passes {P:8.1f} fails {F:8.1f} | per-group gap {mean(d):+8.1f} | groups where passes are higher {sum(x > 0 for x in d)}, lower {sum(x < 0 for x in d)}")

print("\n2. tokens over the run")
for lo in range(0, 24, 6):
    B = [r for r in tr if lo <= r["step"] < lo + 6]
    t = sorted(r["effort"]["tokens_to_submit"] for r in B)
    print(f"   steps {lo:2d}-{lo+5:2d}: tokens to submit p50 {t[len(t)//2]:6d} p90 {t[int(.9*len(t))]:6d} | over 12,000: {mean(x > 12000 for x in t):5.1%} | over 15,500: {mean(x > 15500 for x in t):5.1%}"
          f" | resolved but over budget {sum(bool(r['resolved']) and r['over_budget'] for r in B)} | thought chars/turn {mean(r['effort']['thought_chars_per_turn'] for r in B):.0f}")
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in tr:
    by[r["task"]][r["step"]].append(r)
pairs = [(t, sorted(v)) for t, v in by.items() if len(v) >= 2]
rng = random.Random(0)
for name, f in (("tokens per turn", lambda r: r["effort"]["gen_tokens_per_turn"]), ("thought chars per turn", lambda r: r["effort"]["thought_chars_per_turn"])):
    d = [mean(f(r) for r in by[t][s[-1]]) - mean(f(r) for r in by[t][s[0]]) for t, s in pairs]
    bs = sorted(mean(rng.choice(d) for _ in d) for _ in range(4000))
    a = mean(mean(f(r) for r in by[t][s[0]]) for t, s in pairs)
    print(f"   revisited tasks, {name}: first {a:.0f}, change {mean(d):+.1f} [{bs[100]:+.1f}, {bs[3899]:+.1f}], up/down {sum(x>0 for x in d)}/{sum(x<0 for x in d)}")

print("\n3. how each kind of pool task behaved in training (group = one draw of 8 episodes)")
cat = lambda t: "mixed in both screens" if t in s19 else "mixed in S1F only"
c = collections.defaultdict(collections.Counter)
sig = collections.defaultdict(list)
for (step, t), v in G.items():
    c[cat(t)][kind(v)] += 1
    p = mean(r["r_pass"] for r in v)
    sig[cat(t)].append(p * (1 - p))
for k, v in c.items():
    n = sum(v.values())
    print(f"   {k:22} groups {n:3d} | mixed {v['mixed']/n:5.1%} all-pass {v['all_pass']/n:5.1%} all-fail {v['all_fail']/n:5.1%} | mean pass variance p(1-p) {mean(sig[k]):.3f}")
print(f"   S1F list {len(s1f)} tasks: {sum(t in s19 for t in s1f)} also mixed in the S1-9min screen")
# does the screen's solved count predict the training group's pass variance?
scs = collections.defaultdict(list)
for r in sc:
    if r.get("rw") and r["rw"].get("r_pass") is not None:
        scs[r["task"]].append(r["rw"]["r_pass"])
h = collections.defaultdict(list)
for (step, t), v in G.items():
    if t in scs:
        p = mean(r["r_pass"] for r in v)
        h[int(sum(scs[t]))].append((p * (1 - p), kind(v) == "mixed"))
for k in sorted(h):
    print(f"   solved {k}/4 in the S1-9min screen: {len(h[k]):3d} training groups | mixed {mean(m for _, m in h[k]):5.1%} | mean p(1-p) {mean(s for s, _ in h[k]):.3f}")

print("\n4. harm rule (shaping zeroed when the patch breaks the build or regresses tests), screen episodes")
d = [r["det"] for r in sc if r.get("det")]
print(f"   broke_build {mean(bool(x.get('broke_build')) for x in d):.1%} | regressions {mean(bool(x.get('regressions')) for x in d):.1%} of {len(d)} episodes")
F = [r for r in sc if r.get("det") and not r["rw"]["r_pass"]]
print(f"   among fails: harmed {mean(bool(r['det'].get('broke_build') or r['det'].get('regressions')) for r in F):.1%}")

print("\n5. reward spread inside a group (std of total reward), by group kind")
tot = lambda r: r["r_pass"] + .3 * r["r_coverage"] + .2 * r["r_localisation"] + .1 * r["r_early"] + r["r_cost"]
for k in ("mixed", "all_pass", "all_fail"):
    sd = [math.sqrt(mean((tot(r) - mean(tot(x) for x in v)) ** 2 for r in v)) for v in G.values() if kind(v) == k]
    print(f"   {k:9} groups {len(sd):3d} | mean std {mean(sd):.3f}")
