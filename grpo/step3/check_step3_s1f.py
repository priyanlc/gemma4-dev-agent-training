"""Progress and sanity check for the step3-s1f-t6144 rollouts (run on the CPU node from /workspace/gemma4)."""
import collections, glob, gzip, json, os, statistics as st, sys

OUT = "results/step3-s1f-t6144"
tot = {"iter1": 544, "iter3": 968}
allrows = []
for root in ("iter1", "iter3"):
    f = f"{OUT}/{root}/results.jsonl"
    rows = [json.loads(l) for l in open(f) if l.strip()] if os.path.exists(f) else []
    allrows += rows
    ok = [r for r in rows if r.get("resolved") is not None]
    err = collections.Counter(str(r.get("error"))[:60] for r in rows if r.get("error"))
    secs = [r["seconds"] for r in rows if r.get("seconds")]
    print(f"{root}: {len(rows)}/{tot[root]} done | resolved {sum(bool(r['resolved']) for r in ok)}/{len(ok)} | errors {sum(err.values())} {dict(err.most_common(3))}"
          + (f" | secs mean {st.mean(secs):.0f} p50 {st.median(secs):.0f} at 13-min cap {sum(s >= 770 for s in secs)}" if secs else ""))
if "--calls" in sys.argv:
    files = sorted(glob.glob(f"{OUT}/iter*/s*/*/llm_calls.jsonl.gz"), key=os.path.getmtime)[-3:]
    for f in files:
        recs = [json.loads(l) for l in gzip.open(f, "rt") if l.strip()]
        r = recs[min(1, len(recs) - 1)]
        kw = r.get("kwargs") or {}
        eb = kw.get("extra_body") or {}
        safe = {k: kw.get(k) for k in ("temperature", "top_p", "top_k", "max_tokens", "max_completion_tokens", "logprobs", "seed") if k in kw}
        ebs = {k: v for k, v in eb.items() if k in ("top_k", "thinking_token_budget", "return_token_ids", "chat_template_kwargs", "seed")}
        lp, ti = r.get("logprobs"), r.get("token_ids")
        print(f"{f.split(OUT)[1]}: calls {len(recs)} | kwargs {safe} | extra_body {ebs} | token_ids {len(ti) if ti else None} logprobs {len(lp) if lp else None}"
              f" | min logprob {min(lp):.2f}" if lp else f"{f}: no logprobs, keys {sorted(r.keys())}")
