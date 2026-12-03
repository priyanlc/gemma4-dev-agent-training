"""Importance weights per trained row, from a no-update replay (grpo31b.py --audit-only writes rows.jsonl).
Usage: python -I audit_rows.py LABEL=rows.jsonl [LABEL=rows.jsonl ...]

Each row: kind of turn, reply tokens, log_ratio (trainer log-prob minus sampler log-prob, summed over the reply) and
weight (exp(log_ratio), set to 0 above the clip of 3.0 in TRL's `sequence_mask` mode)."""
import collections, json, math, statistics as st, sys

mean = lambda x: (lambda l: sum(l) / len(l) if l else float("nan"))(list(x))
CLIP = 3.0


def ess(ws):
    s, s2 = sum(ws), sum(w * w for w in ws)
    return s * s / s2 if s2 > 0 else 0.0


def report(label, path):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r.get("scored") and "log_ratio" in r]
    n = len(rows)
    w = [r["weight"] for r in rows]
    lr = [r["log_ratio"] for r in rows]
    print(f"\n=== {label}: {n} scored rows | tokens per row mean {mean(r['tokens'] for r in rows):.0f}")
    masked = [r for r in rows if r["weight"] == 0.0]
    print(f" masked (weight 0): {len(masked)} ({len(masked) / n:.1%}) | weight under 0.1: {sum(x < 0.1 for x in w)} ({mean(x < 0.1 for x in w):.1%})"
          f" | under 0.5: {mean(x < 0.5 for x in w):.1%} | between 0.5 and 2: {mean(0.5 <= x <= 2 for x in w):.1%}")
    print(f" weight: mean {mean(w):.2f} median {st.median(w):.2f} | effective sample size {ess(w):.1f} of {n} ({ess(w) / n:.1%})")
    tk = sum(r["tokens"] for r in rows)
    print(f" tokens that keep at least half weight: {sum(r['tokens'] for r in rows if r['weight'] >= 0.5) / tk:.1%} | tokens in masked rows {sum(r['tokens'] for r in masked) / tk:.1%}")
    print(f" log ratio (summed over the turn): mean {mean(lr):+.3f} median {st.median(lr):+.3f} sd {st.pstdev(lr):.3f} | per token: mean {mean(r['log_ratio'] / max(r['tokens'], 1) for r in rows):+.5f},"
          f" mean abs {mean(abs(r['log_ratio']) / max(r['tokens'], 1) for r in rows):.5f}")
    print(f" {'kind':7} {'rows':>5} {'tokens':>7} {'masked':>7} {'w<0.1':>6} {'mean w':>7} {'median |log ratio|':>19} {'per token':>10}")
    for k, _ in collections.Counter(r["kind"] for r in rows).most_common():
        S = [r for r in rows if r["kind"] == k]
        print(f" {k or '?':7} {len(S):5d} {mean(r['tokens'] for r in S):7.0f} {mean(r['weight'] == 0 for r in S):7.1%} {mean(r['weight'] < 0.1 for r in S):6.1%}"
              f" {mean(r['weight'] for r in S):7.2f} {st.median(abs(r['log_ratio']) for r in S):19.3f} {mean(abs(r['log_ratio']) / max(r['tokens'], 1) for r in S):10.5f}")
    srt = sorted(rows, key=lambda r: r["tokens"])
    print(" by reply length (thirds):")
    for i, name in enumerate(("short", "medium", "long")):
        S = srt[i * n // 3:(i + 1) * n // 3]
        print(f"   {name:6} {S[0]['tokens']:5d}-{S[-1]['tokens']:5d} tokens: masked {mean(r['weight'] == 0 for r in S):6.1%} | w<0.1 {mean(r['weight'] < 0.1 for r in S):6.1%}"
              f" | mean weight {mean(r['weight'] for r in S):.2f} | median |log ratio| {st.median(abs(r['log_ratio']) for r in S):.3f}")
    tks = [r["tokens"] for r in rows]; al = [abs(x) for x in lr]
    mt, ma = mean(tks), mean(al)
    c = sum((a - mt) * (b - ma) for a, b in zip(tks, al)) / math.sqrt(sum((a - mt) ** 2 for a in tks) * sum((b - ma) ** 2 for b in al))
    print(f" correlation of reply length with |log ratio|: {c:+.2f}")
    # signed advantage mass lost: how much of each side's training weight survives
    for side, sel in (("positive", lambda a: a > 0), ("negative", lambda a: a < 0)):
        S = [r for r in rows if sel(r["advantage"])]
        if S:
            full = sum(abs(r["advantage"]) * r["tokens"] for r in S)
            kept = sum(abs(r["advantage"]) * r["tokens"] * min(r["weight"], 1.0) for r in S)
            print(f" {side}-advantage rows {len(S)}: advantage x tokens kept after weighting {kept / max(full, 1e-9):.1%}")
    # what other modes would do with the same log ratios
    alt = {
        "sequence_mask, clip 3 (now)": [0.0 if x > math.log(CLIP) else math.exp(x) for x in lr],
        "sequence_truncate to [1/3, 3]": [min(max(math.exp(x), 1 / CLIP), CLIP) for x in lr],
        "per-token mean ratio": [math.exp(r["log_ratio"] / max(r["tokens"], 1)) for r in rows],
        "no correction": [1.0] * n,
    }
    print(" the same rows under other weighting rules (effective sample size | rows under 0.1 | mean weight):")
    for name, ws in alt.items():
        print(f"   {name:30} {ess(ws) / n:6.1%} | {mean(x < 0.1 for x in ws):6.1%} | {mean(ws):.2f}")


for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    report(label, path)
