"""Compact per-episode dataset for the reward review: detectors, reward breakdown, per-call flags, patch, hidden-test
summary and per-turn sizes, for step 3 (S1, T 1.0, 4 seeds) and the 31B pilot rollouts. Read-only over results."""
import gzip, hashlib, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "rewards")]
import detectors as D  # noqa: E402
from reward import score  # noqa: E402

W = Path("/workspace/gemma4")
ROOTS = {"iter1": W / "data/factory/iter1", "iter3": W / "data/factory/iter3"}


def load_tasks(p):
    out = {}
    for line in open(p):
        r = json.loads(line)
        for k in ("FAIL_TO_PASS", "PASS_TO_PASS"):
            v = r.get(k) or []
            r[k] = json.loads(v) if isinstance(v, str) else v
        out[r["instance_id"]] = r
    return out


def clip(s, head=500, tail=700):
    s = s or ""
    return s if len(s) <= head + tail + 20 else s[:head] + "\n<...>\n" + s[-tail:]


def one(job):
    src, root, ep_dir, res = job
    ep = Path(ep_dir)
    task = TASKS[root][res["instance_id"]]
    t = task["instance_id"]
    rec = {"src": src, "root": root, "task": t, "seed": res.get("seed"), "resolved": res.get("resolved"),
           "error": res.get("error"), "tool_calls": res.get("tool_calls"), "seconds": res.get("seconds"),
           "wall": res.get("wall")}
    trace = ep / "traces" / f"trace_{t}.json"
    patch = (ep / "patch.diff").read_text(errors="replace") if (ep / "patch.diff").exists() else ""
    tout = (ep / "test_output.txt").read_text(errors="replace") if (ep / "test_output.txt").exists() else ""
    try:
        calls = D.load_trace_calls(trace) if trace.exists() else []
    except Exception as e:  # noqa: BLE001
        calls, rec["trace_error"] = [], repr(e)[:200]
    sess = {"calls": calls, "patch": patch, "resolved": res.get("resolved"), "test_output": tout}
    d = D.detect(sess, task)
    rec["det"] = d
    rec["rw"] = score(d)
    rec["calls"] = [{"n": c["name"], "c": c["command"][:6000], "ok": c["ok"], "o": clip(c["output"]),
                     "e": D.is_edit(c), "f": D.failed(c),
                     "t": D.edit_targets(c["command"]) if c["name"] == "run_command" else [],
                     "k": D.is_check(c), "tr": [r["targeted"] for r in D.test_runs(c["command"])] if c["name"] == "run_command" else [],
                     "bs": D.broad_search(c["command"]) if c["name"] == "run_command" else False,
                     "ow": D.outside_workspace(c["command"]) if c["name"] == "run_command" else False} for c in calls]
    rec["patch"] = patch[:60000]
    rec["patch_sha"] = hashlib.sha1(patch.encode()).hexdigest()[:12]
    failed_ids = sorted(set(re.findall(r"^(?:FAILED|ERROR) (\S+?)(?: - .*)?$", tout, re.M)))
    f2p, p2p = task["FAIL_TO_PASS"], task["PASS_TO_PASS"]
    fs = set(failed_ids)
    m = re.findall(r"^(?:=+ )?((?:\d+ \w+(?:, )?)+) in [\d.]+s", tout, re.M)
    rec["test"] = {"tail": tout[-1200:], "failed_ids": failed_ids[:300], "n_failed_ids": len(failed_ids),
                   "summary": m[-1] if m else None, "chars": len(tout),
                   "collect_err": bool(D.ERR.search(tout))}
    rec["f2p_n"], rec["f2p_failed"] = len(f2p), sum(x in fs for x in f2p)
    rec["p2p_n"], rec["p2p_failed"] = len(p2p), sum(x in fs for x in p2p)
    rec["other_failed"] = len(fs - set(f2p) - set(p2p))
    gh = D.gold_source_hunks(task["patch"])
    rec["gold"] = {"files": sorted(D.gold_source_files(task["patch"])), "n_hunks": len(gh),
                   "lines": sum(len(h["lines"]) for h in D.hunks(task["patch"]) if not D.is_protected(h["file"])),
                   "all_files": sorted(D.patch_files(task["patch"]))}
    turns = []
    lc = ep / "llm_calls.jsonl.gz"
    if lc.exists():
        try:
            with gzip.open(lc, "rt") as f:
                for i, line in enumerate(f):
                    r = json.loads(line)
                    reply = r.get("reply") or {}
                    names = [(x.get("function") or {}).get("name") for x in (reply.get("tool_calls") or [])]
                    c, p, lp = r.get("token_ids") or [], r.get("prompt_token_ids") or [], r.get("logprobs") or []
                    turns.append({"i": i, "agent": bool(r.get("tools_sha")), "n": len(c), "p": len(p), "tools": names,
                                  "fr": r.get("finish_reason"), "th": len(reply.get("reasoning_content") or ""),
                                  "lp": round(sum(lp), 3) if lp and len(lp) == len(c) else None,
                                  "usable": bool(r.get("tools_sha") and p and c and lp and len(lp) == len(c) and r.get("finish_reason") != "length"),
                                  "s": r.get("seconds")})
        except Exception as e:  # noqa: BLE001
            rec["llm_error"] = repr(e)[:200]
    rec["turns"] = turns
    return rec


def jobs():
    out = []
    for root in ROOTS:
        base = W / "results/step3" / root
        for line in open(base / "results.jsonl"):
            if line.strip():
                r = json.loads(line)
                out.append(("step3", root, str(base / f"s{r['seed']}" / r["instance_id"]), r))
    for run in sorted((W / "results/grpo31b").iterdir()):
        for step in sorted(run.glob("step*")):
            for root in ROOTS:
                f = step / root / "results.jsonl"
                if f.exists():
                    for line in open(f):
                        if line.strip():
                            r = json.loads(line)
                            out.append((f"{run.name}/{step.name}", root, str(step / root / f"s{r['seed']}" / r["instance_id"]), r))
    return out


TASKS = {k: load_tasks(v / "tasks.jsonl") for k, v in ROOTS.items()}

if __name__ == "__main__":
    os.nice(10)
    js = jobs()
    print(len(js), "episodes", flush=True)
    with ProcessPoolExecutor(6) as ex, gzip.open(HERE / "episodes.jsonl.gz", "wt") as f:
        for k, rec in enumerate(ex.map(one, js, chunksize=8)):
            f.write(json.dumps(rec) + "\n")
            if k % 200 == 0:
                print(k, flush=True)
    print("done", flush=True)
