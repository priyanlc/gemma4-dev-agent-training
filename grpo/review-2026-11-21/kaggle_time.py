"""Scorer-time calibration from the Kaggle L4x4 run of shell36-S1 (58 public tasks, 8-min cap).
Usage: python -I kaggle_time.py RUN_DIR      (RUN_DIR holds eval/shell36-S1/traces and shell36_S1_results.csv)"""
import ast, csv, json, statistics as st, sys
from pathlib import Path
run = Path(sys.argv[1])
rows = {r["task"]: r for r in csv.DictReader(open(run / "shell36_S1_results.csv"))}
def d(x):
    return x if isinstance(x, dict) else (ast.literal_eval(x) if isinstance(x, str) and x.startswith("{") else {})
pts, per_task = [], []
for f in sorted((run / "eval/shell36-S1/traces").glob("trace_*.json")):
    task = f.stem[len("trace_"):]
    steps = json.load(open(f))["steps"]
    prev, toks, turns, first_sub_t, first_sub_tok, first_sub_turn, sub = None, 0, 0, None, None, None, False
    for s in steps:
        t = d(s.get("extra")).get("elapsed_s")
        if t is None:
            continue
        if s.get("source") == "agent" and s.get("metrics"):
            c = d(s["metrics"]).get("completion_tokens") or 0
            if prev is not None and c:
                pts.append((c, t - prev))
            toks += c; turns += 1
            names = [x.get("function_name") for x in (s.get("tool_calls") or []) if isinstance(x, dict)]
            if "submit_patch" in names and not sub:
                sub, first_sub_t, first_sub_tok, first_sub_turn = True, t, toks, turns
        prev = t
    r = rows.get(task, {})
    sec = float(r.get("seconds") or 0) or (prev or 0)
    start = d(steps[0].get("extra")).get("elapsed_s") or 0
    per_task.append({"task": task, "sec": sec, "tok": toks, "turns": turns, "resolved": r.get("resolved") == "True",
                     "first_sub_t": first_sub_t, "first_sub_tok": first_sub_tok, "first_sub_turn": first_sub_turn, "start": start,
                     "error": r.get("error") or ""})
n = len(pts)
mx, my = sum(c for c, _ in pts) / n, sum(t for _, t in pts) / n
b = sum((c - mx) * (t - my) for c, t in pts) / sum((c - mx) ** 2 for c, _ in pts)
a = my - b * mx
ss_res = sum((t - a - b * c) ** 2 for c, t in pts); ss_tot = sum((t - my) ** 2 for _, t in pts)
print(f"tasks {len(per_task)} | agent steps with tokens {n}")
print(f"per-step fit: seconds = {a:.2f} + {b:.4f} x completion tokens  (r2 {1 - ss_res / ss_tot:.3f}) -> decode {1 / b:.1f} tok/s, {a:.1f} s per step for tools and prefill")
# robust version: median step overhead after removing generation at the fitted rate
res = sorted(t - b * c for c, t in pts)
print(f"   step overhead (seconds minus generation): p25 {res[n // 4]:.1f} p50 {res[n // 2]:.1f} p75 {res[3 * n // 4]:.1f} p90 {res[int(.9 * n)]:.1f} mean {sum(res) / n:.1f}")
eff = sorted(p["tok"] / p["sec"] for p in per_task if p["sec"] > 0)
print(f"effective rate = generated tokens / session seconds: p25 {eff[len(eff) // 4]:.1f} p50 {st.median(eff):.1f} p75 {eff[3 * len(eff) // 4]:.1f} | pooled {sum(p['tok'] for p in per_task) / sum(p['sec'] for p in per_task):.1f}")
gen_share = sum(b * c for c, _ in pts) / sum(t for _, t in pts)
print(f"share of step time that is generation at the fitted rate: {gen_share:.1%}")
print(f"tokens per session: p50 {st.median(p['tok'] for p in per_task):.0f} | turns p50 {st.median(p['turns'] for p in per_task):.0f} | tokens per turn {sum(p['tok'] for p in per_task) / sum(p['turns'] for p in per_task):.0f}")
subs = [p for p in per_task if p["first_sub_t"] is not None]
print(f"sessions with a submit: {len(subs)} | first submit at p50 {st.median(p['first_sub_t'] for p in subs):.0f} s, p90 {sorted(p['first_sub_t'] for p in subs)[int(.9 * len(subs))]:.0f} s"
      f" | time after the first submit: p50 {st.median(p['sec'] - p['first_sub_t'] for p in subs):.0f} s, mean {sum(p['sec'] - p['first_sub_t'] for p in subs) / len(subs):.0f} s")
print(f"sessions at the 8-min cap: {sum('timeout' in p['error'] for p in per_task)} | errors {sum(bool(p['error']) for p in per_task)}")
# how well does the model predict a session's time to first submit?
err = [(a * p["first_sub_turn"] + b * p["first_sub_tok"]) - (p["first_sub_t"] - p["start"]) for p in subs]
tok_only = [p["first_sub_tok"] / 29.0 - (p["first_sub_t"] - p["start"]) for p in subs]
mae = lambda e: sum(abs(x) for x in e) / len(e)
print(f"predicting seconds to first submit: turns+tokens model mean abs error {mae(err):.0f} s (bias {sum(err) / len(err):+.0f}) | tokens/29 rule {mae(tok_only):.0f} s (bias {sum(tok_only) / len(tok_only):+.0f})")
json.dump({"a": a, "b": b}, open(Path(sys.argv[2]), "w"))
