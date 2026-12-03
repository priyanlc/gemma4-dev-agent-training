"""Stop rules for run 1127a (1125a -> 1126a -> 1126b step_001 -> 1127a; only 1127a batches count; before 27 Nov: 1126b) (user approval 26 Nov 2026; rule 1 counts 1126a batches only). Read-only: prints one status line and a FIRE line per rule that holds.
1 median solve tokens < 5,000 in the last 2 batches          2 same-task solve-rate difference averaging < -8 points over the last 4 batches
3 KL-from-base steps >= 0.008 in the last 3 updates           4 last 3 batches: thinking > +15% vs same-task reference AND >= 10 passes over budget"""
import json, os, statistics as st
R = "/opt/grpo/runs/RTX6000-pilot-grpo31b-"
E = []
for r in ["1120b", "1121a", "1122a", "1123a", "1125a", "1126a", "1126b", "1127a"]:
    for l in (open(R + r + "/episodes.jsonl") if os.path.exists(R + r + "/episodes.jsonl") else []):
        e = json.loads(l); e["run"] = r; E.append(e)
ok = lambda e: e.get("r_pass") == 1.0
ef = lambda e, k: (e.get("effort") or {}).get(k)
bt, ref, by = {}, {}, {}
for e in E:
    bt.setdefault(e["task"], []).append(e)
    if (e["run"] in ("1121a", "1122a") or (e["run"] == "1123a" and e["step"] < 12)) and ef(e, "thought_chars_per_turn"):
        ref.setdefault(e["task"], []).append(e)
    if e["run"] == "1127a":
        by.setdefault((e["run"], e["step"]), []).append(e)
rows = []
for (rn, s), es in sorted(by.items()):
    t = sorted(ef(e, "tokens_to_submit") or 0 for e in es if ok(e))
    tasks = {}
    for e in es: tasks.setdefault(e["task"], []).append(e)
    d, dth = [], []
    for tn, g in tasks.items():
        oth = [x for x in bt[tn] if not (x["run"] == rn and x["step"] == s)]
        if len(oth) >= 8: d.append(sum(map(ok, g)) / len(g) - sum(map(ok, oth)) / len(oth))
        if tn in ref and len(ref[tn]) >= 8:
            dth.append(st.mean(ef(e, "thought_chars_per_turn") or 0 for e in g) / st.mean(ef(e, "thought_chars_per_turn") for e in ref[tn]) - 1)
    rows.append({"run": rn, "batch": s + 1, "med": st.median(t) if t else None, "paired": 100 * st.mean(d) if d else None,
                 "th": 100 * st.mean(dth) if dth else None, "ob": sum(bool(e.get("over_budget")) for e in es)})
# KL from base runs on from 1125a (1126a starts at its step_016), so the steps are continuous across the restart
# 1127a starts at 1126b step_001, so only the first update of 1126b is on its path
kl = [float(json.loads(l)["probe/kl_base"]) for r, n in (("1125a", None), ("1126a", None), ("1126b", 1), ("1127a", None)) if os.path.exists(R + r + "/train_log.jsonl") for l in list(open(R + r + "/train_log.jsonl"))[:n]]
if not rows:
    print(f"updates {len(kl) - 24} kl {kl[-1]:.4f} | no batch logged yet"); raise SystemExit
steps = [b - a for a, b in zip(kl, kl[1:])]
last = rows[-1]
print(f"updates {len(kl) - 24} kl {kl[-1]:.4f} last steps {[round(x, 4) for x in steps[-3:]]} | {last['run']} batch {last['batch']} median {last['med']} "
      f"paired4 {st.mean([r['paired'] for r in rows[-4:] if r['paired'] is not None] or [0]):+.1f} thinking {[round(r['th']) if r['th'] is not None else None for r in rows[-3:]]} "
      f"over budget {[r['ob'] for r in rows[-3:]]}")
r1 = rows   # user, 26 Nov: batches 1-2 are sampled before any update with the penalty
if len(r1) >= 2 and all(r["med"] is not None and r["med"] < 5000 for r in r1[-2:]):
    # suspended by the user 26 Nov ~16:10 UTC: report only, never stop on rule 1 until they give permission again
    print("SUSPENDED rule 1 would hold: median solve tokens", [r["med"] for r in rows[-2:]])
p4 = [r["paired"] for r in rows[-4:] if r["paired"] is not None]
if len(p4) == 4 and st.mean(p4) < -8:
    print("FIRE rule 2: same-task solve rate over 4 batches", [round(x, 1) for x in p4])
if len(steps) >= 3 and all(x >= 0.008 for x in steps[-3:]):
    print("FIRE rule 3: KL steps", [round(x, 4) for x in steps[-3:]])
if len(rows) >= 3 and all(r["th"] is not None and r["th"] > 15 and r["ob"] >= 10 for r in rows[-3:]):
    print("FIRE rule 4: thinking", [round(r["th"]) for r in rows[-3:]], "over budget", [r["ob"] for r in rows[-3:]])
