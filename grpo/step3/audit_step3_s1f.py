"""Audit of the step3-s1f-t6144 rollouts against step 3 (S1) on the same task-seeds. Run from /workspace/gemma4."""
import collections, glob, gzip, json, os, re, statistics as st

NEW, OLD = "results/step3-s1f-t6144", "results/step3"
BUDGET, CAP_S = 15500, 13 * 60


def results(base):
    out = {}
    for root in ("iter1", "iter3"):
        f = f"{base}/{root}/results.jsonl"
        if os.path.exists(f):
            for l in open(f):
                if l.strip():
                    r = json.loads(l); r["root"] = root; out[(r["instance_id"], r["seed"])] = r
    return out


def calls(base, r):
    f = f"{base}/{r['root']}/s{r['seed']}/{r['instance_id']}/llm_calls.jsonl.gz"
    if not os.path.exists(f):
        return None
    try:
        return [json.loads(l) for l in gzip.open(f, "rt") if l.strip()]
    except Exception as e:
        return e


def tool_names(c):
    rep = c.get("reply") or {}
    tc = rep.get("tool_calls") if isinstance(rep, dict) else None
    return [((t.get("function") or {}).get("name") or t.get("name")) for t in (tc or [])]


def episode(base, r):
    cs = calls(base, r)
    if not isinstance(cs, list):
        return {"bad_file": repr(cs)}
    e = dict(n_calls=len(cs), bad=0, length=0, big=0, no_tool_before_submit=0, lps=[], tok=0, tok_to_submit=None, secs=0.0, submits=0, summary=0)
    for c in cs:
        ti, lp, u = c.get("token_ids"), c.get("logprobs"), c.get("usage") or {}
        ct = u.get("completion_tokens") or 0
        if not c.get("tools") and not c.get("tools_sha"):
            e["summary"] += 1          # compaction summary call: no tools, no sampling log needed
            continue
        if not ti or not lp or len(ti) != len(lp) or not c.get("prompt_token_ids") or (ct and abs(ct - len(ti)) > 1):
            e["bad"] += 1
        else:
            e["lps"] += lp
        e["length"] += c.get("finish_reason") == "length"
        e["big"] += ct >= 6144
        e["tok"] += ct; e["secs"] += c.get("seconds") or 0
        names = tool_names(c)
        if "submit_patch" in names:
            e["submits"] += 1
            if e["tok_to_submit"] is None:
                e["tok_to_submit"] = e["tok"]
        elif not names and e["tok_to_submit"] is None:
            e["no_tool_before_submit"] += 1
    return e


def grader(base, r):
    f = f"{base}/{r['root']}/s{r['seed']}/{r['instance_id']}/test_output.txt"
    if not os.path.exists(f):
        return "no_test_output"
    t = open(f, errors="replace").read()
    if re.search(r"No module named|ModuleNotFoundError|ImportError while loading conftest|error: unrecognized arguments", t) and not re.search(r"\d+ passed", t):
        return "tests_did_not_run"
    if not re.search(r"\d+ (passed|failed|error)", t):
        return "no_test_counts"
    return "ok"


new, old = results(NEW), results(OLD)
print(f"episodes: new {len(new)} | step 3 {len(old)} | shared task-seeds {len(set(new) & set(old))}")
E = {k: episode(NEW, r) for k, r in new.items()}
badf = {k: v for k, v in E.items() if "bad_file" in v}
ok = {k: v for k, v in E.items() if "bad_file" not in v}
print(f"\nA. data integrity: unreadable call logs {len(badf)} | sampled calls with missing or mismatched ids/log-probs {sum(v['bad'] for v in ok.values())} of {sum(v['n_calls'] - v['summary'] for v in ok.values())} | compaction summary calls {sum(v['summary'] for v in ok.values())}")

# B. sampling tail, new vs old on shared task-seeds (the old run had top_k 64 / top_p 0.95 applied by the server)
shared = sorted(set(new) & set(old))
lp_new = [x for k in shared if k in ok for x in ok[k]["lps"]]
lp_old = []
for k in shared[:60]:
    eo = episode(OLD, old[k])
    if "bad_file" not in eo:
        lp_old += eo["lps"]
def tail(xs):
    n = max(1, len(xs)); return f"n {len(xs)} | mean {st.mean(xs):.3f} | < -3: {100*sum(x < -3 for x in xs)/n:.2f}% | < -5: {100*sum(x < -5 for x in xs)/n:.3f}% | < -8: {100*sum(x < -8 for x in xs)/n:.4f}% | min {min(xs):.1f}" if xs else "none"
print(f"\nB. sampled-token log-probs\n   new (no top_k/top_p): {tail(lp_new)}\n   step 3 (top_k 64, top_p 0.95): {tail(lp_old)}")

# C. outcomes
res = lambda d, ks: sum(bool(d[k]["resolved"]) for k in ks if d[k].get("resolved") is not None)
print(f"\nC. solved on shared task-seeds: new {res(new, shared)} vs step 3 {res(old, shared)} of {len(shared)} | new wins {sum(bool(new[k]['resolved']) and not old[k]['resolved'] for k in shared)} losses {sum(bool(old[k]['resolved']) and not new[k]['resolved'] for k in shared)}")
print(f"   new overall {res(new, new)}/{len(new)} | errors {sum(bool(r.get('error')) for r in new.values())} | resolved null {sum(r.get('resolved') is None for r in new.values())}")

# D. how episodes end
n = len(new)
print(f"\nD. ends: at 13-min cap {sum(r['seconds'] >= CAP_S - 10 for r in new.values())} | over 9 min {sum(r['seconds'] >= 540 for r in new.values())} | tool calls >= 36 {sum(r['tool_calls'] >= 36 for r in new.values())} | model calls >= 48 {sum(v['n_calls'] - v['summary'] >= 48 for v in ok.values())} | empty patch {sum(not r['patch_chars'] for r in new.values())} | never submitted {sum(v['submits'] == 0 for v in ok.values())} | submitted more than once {sum(v['submits'] > 1 for v in ok.values())}  (of {n})")
print(f"   seconds: mean {st.mean(r['seconds'] for r in new.values()):.0f} p50 {st.median(r['seconds'] for r in new.values()):.0f} | step 3 same task-seeds mean {st.mean(old[k]['seconds'] for k in shared):.0f} (8-min cap), at its cap {sum(old[k]['seconds'] >= 470 for k in shared)}")

# E. grader
g = collections.Counter(grader(NEW, r) for r in new.values())
gf = collections.Counter(grader(NEW, r) for r in new.values() if not r.get("resolved"))
print(f"\nE. grader: {dict(g)} | among unresolved {dict(gf)}")
bad_tasks = sorted({k[0] for k, r in new.items() if grader(NEW, r) != "ok"})
if bad_tasks: print("   tasks:", bad_tasks[:12])

# F. token budget and speed
toks = [v["tok"] for v in ok.values()]
tts = {k: v["tok_to_submit"] for k, v in ok.items() if v["tok_to_submit"] is not None}
passes = [k for k in ok if new[k].get("resolved")]
over = [k for k in passes if (tts.get(k) or ok[k]["tok"]) > BUDGET]
speed = [v["tok"] / v["secs"] for v in ok.values() if v["secs"] > 30]
print(f"\nF. generated tokens per episode: p50 {st.median(toks):.0f} p90 {sorted(toks)[int(.9*len(toks))]} max {max(toks)} | to first submit p50 {(st.median(tts.values()) if tts else 0):.0f} | passes over the {BUDGET}-token budget {len(over)} of {len(passes)} | episodes over budget {sum(t > BUDGET for t in toks)}")
print(f"   decode speed per session: p50 {st.median(speed):.1f} tok/s (p10 {sorted(speed)[int(.1*len(speed))]:.1f}, p90 {sorted(speed)[int(.9*len(speed))]:.1f})")

# G. malformed or cut-off turns
tc = sum(v['n_calls'] - v['summary'] for v in ok.values())
print(f"\nG. turns cut at max output {sum(v['length'] for v in ok.values())} | turns >= 6144 generated tokens {sum(v['big'] for v in ok.values())} | turns without a tool call before submit {sum(v['no_tool_before_submit'] for v in ok.values())} in {sum(v['no_tool_before_submit'] > 0 for v in ok.values())} episodes  (of {tc} turns)")

# H. prompt and seeds
want = open("bundles/shell36-S1F-t6144/prompts/system.md").read().strip()
k0 = next(iter(ok)); c0 = calls(NEW, new[k0])[0]
sysmsg = c0["messages"][0]["content"]
sysmsg = sysmsg if isinstance(sysmsg, str) else json.dumps(sysmsg)
print(f"\nH. system prompt starts with the bundle prompt: {sysmsg.strip().startswith(want)} | tools offered {[ (t.get('function') or {}).get('name') for t in (c0.get('tools') or [])]}")
by_task = collections.defaultdict(list)
for k in ok: by_task[k[0]].append(k)
same = diff = 0
for t, ks in by_task.items():
    if len(ks) >= 2:
        firsts = {json.dumps((calls(NEW, new[k])[0].get("token_ids") or [])[:200]) for k in ks}
        same += len(firsts) == 1; diff += len(firsts) > 1
print(f"   tasks with 2+ seeds done: first replies differ in {diff}, identical in {same}")
