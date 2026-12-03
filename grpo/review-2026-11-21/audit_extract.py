"""Per-episode audit records for the reward-review response (21 Nov): submit boundary, token accounting, functional
progress on the fail-to-pass tests, per-turn length and surprisal, generation time.

Run from /workspace/gemma4 with pilot/ and rewards/ staged beside this file (stage-screen):
    python3 stage-screen/audit_extract.py OUT.jsonl
Reads run 1120b's training rollouts (results/grpo31b/RTX6000-pilot-grpo31b-1120b/stepNNN) and the S1-9min screen
(results/step3-s1-9min-t6144).
"""
import gzip, json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pilot"))
import episodes as E  # noqa: E402
import detectors as D  # noqa: E402  (episodes puts rewards/ on the path)

W = Path.cwd()
BUDGET = 15500
TASKS = {r: E.load_tasks(W / f"data/factory/{r}/tasks.jsonl") for r in ("iter1", "iter3")}


def turn_kind(reply):
    calls = reply.get("tool_calls") or []
    if not calls:
        return "text"
    names = [(c.get("function") or {}).get("name") for c in calls]
    if "submit_patch" in names:
        return "submit"
    cmd = ""
    for c in calls:
        a = (c.get("function") or {}).get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except ValueError:
                a = {}
        x = (a or {}).get("command", "") if isinstance(a, dict) else ""
        cmd += (" ".join(map(str, x)) if isinstance(x, list) else str(x or "")) + "\n"
    call = {"name": "run_command", "command": cmd}
    if D.is_edit(call):
        return "edit"
    if D.test_runs(cmd):
        return "test"
    if D.is_check(call):
        return "check"
    return "read"


def one(job):
    src, step, root, out, res = job
    t, seed = res["instance_id"], res["seed"]
    ep = Path(out) / f"s{seed}" / t
    task = TASKS[root][t]
    rec = {"src": src, "step": step, "root": root, "task": t, "seed": seed, "resolved": res.get("resolved"),
           "error": (res.get("error") or "")[:80], "seconds": res.get("seconds"), "tool_calls": res.get("tool_calls")}
    try:
        rw = E.episode_rewards(ep, res, task, BUDGET)
        d = rw.pop("detected") or {}
        rec.update(r_pass=rw["r_pass"], r_cov=rw["r_coverage"], r_loc=rw["r_localisation"], r_early=rw["r_early"],
                   r_cost=rw["r_cost"], costs=rw["costs"], watched=rw.get("watched"), over_budget=rw["over_budget"],
                   fge=d.get("first_gold_edit_call"), broke_build=d.get("broke_build"), regressions=d.get("regressions"),
                   gold_hunks=d.get("gold_hunks"), empty_patch=d.get("empty_patch"))
        # submit boundary, from the trace
        trace = ep / "traces" / f"trace_{t}.json"
        calls = D.load_trace_calls(trace) if trace.exists() else []
        subs = [i for i, c in enumerate(calls) if c["name"] == "submit_patch"]
        good_edit = [i for i, c in enumerate(calls) if D.is_edit(c) and not D.edit_failed(c)]
        rec["n_calls"] = len(calls)
        rec["submits"] = len(subs)
        rec["first_submit_call"] = subs[0] + 1 if subs else None
        rec["last_submit_call"] = subs[-1] + 1 if subs else None
        rec["edits_between_first_and_last_submit"] = sum(subs[0] < i < subs[-1] for i in good_edit) if subs else 0
        rec["edits_after_last_submit"] = sum(i > subs[-1] for i in good_edit) if subs else 0
        rec["calls_after_first_submit"] = len(calls) - subs[0] - 1 if subs else 0
        # functional progress on the fail-to-pass tests, from the hidden-test output
        out_txt = (ep / "test_output.txt").read_text(errors="replace") if (ep / "test_output.txt").exists() else ""
        f2p = task.get("FAIL_TO_PASS") or []
        # Summary lines: FAILED / ERROR <node>[ - msg], and SUBFAILED[<subtest>] <node> for subtests. A node id can
        # hold spaces inside its [param], so the base name (before "[") is what gets matched. (The first version of
        # this audit used detectors.regressions' pattern, which misses both forms: 83 failing episodes read as
        # "every fail-to-pass test passes".)
        failed_base = set()
        for line in out_txt.splitlines():
            m = re.match(r"^SUBFAILED(?:\[.*\])? (\S+)", line) or re.match(r"^(?:FAILED|ERROR) (.+)$", line)
            if m:
                failed_base.add(m.group(1).split(" - ")[0].split("[")[0].strip())
        ran = bool(re.search(r"\b\d+ (passed|failed)", out_txt))
        f2p_base = {x.split("[")[0] for x in f2p}
        f2p_fail = [x for x in f2p if x.split("[")[0] in failed_base]
        tail = out_txt[-400:]
        n_sum = sum(int(x) for x in re.findall(r"(\d+) (?:failed|errors?)\b", tail))
        rec["f2p_n"] = len(f2p)
        rec["tests_ran"] = ran
        rec["f2p_failed"] = len(f2p_fail) if ran else len(f2p)
        rec["other_failed"] = len(failed_base - f2p_base)
        rec["summary_failed"] = n_sum
        rec["parse_ok"] = ran and (n_sum == 0 or bool(failed_base))
        rec["collection_error"] = bool(D.ERR.search(out_txt)) and not re.search(r"\b\d+ passed", out_txt)
        rec["n_failed_lines"] = len(failed_base)
        # turns: tokens, surprisal, kind
        turns, gen_s, submitted, last_sub_turn = [], 0.0, False, None
        f = ep / "llm_calls.jsonl.gz"
        if f.exists():
            with gzip.open(f, "rt") as fh:
                for line in fh:
                    r = json.loads(line)
                    gen_s += float(r.get("seconds") or 0)
                    if not r.get("tools_sha"):
                        continue
                    reply = r.get("reply") or {}
                    lp = r.get("logprobs") or []
                    n = len(r.get("token_ids") or [])
                    kind = turn_kind(reply)
                    turns.append([n, round(-sum(x for x in lp if x is not None), 2) if lp else None, kind, int(submitted),
                                  int(r.get("finish_reason") == "length"), len(r.get("prompt_token_ids") or []),
                                  len(reply.get("reasoning_content") or "")])
                    if kind == "submit":
                        submitted = True
                        last_sub_turn = len(turns) - 1
        rec["turns"] = turns
        rec["gen_seconds"] = round(gen_s, 1)
        rec["tok_total"] = sum(x[0] for x in turns)
        first_sub_turn = next((i for i, x in enumerate(turns) if x[2] == "submit"), None)
        rec["tok_first_submit"] = sum(x[0] for x in turns[:first_sub_turn + 1]) if first_sub_turn is not None else rec["tok_total"]
        rec["tok_last_submit"] = sum(x[0] for x in turns[:last_sub_turn + 1]) if last_sub_turn is not None else rec["tok_total"]
    except Exception as e:  # noqa: BLE001
        rec["exception"] = repr(e)[:300]
    return rec


def main():
    jobs = []
    run = W / "results/grpo31b/RTX6000-pilot-grpo31b-1120b"
    for sd in sorted(run.glob("step[0-9][0-9][0-9]")):
        for root in ("iter1", "iter3"):
            f = sd / root / "results.jsonl"
            if f.exists():
                jobs += [("train", int(sd.name[4:]), root, str(sd / root), json.loads(l)) for l in f.read_text().splitlines() if l.strip()]
    scr = W / "results/step3-s1-9min-t6144"
    for root in ("iter1", "iter3"):
        f = scr / root / "results.jsonl"
        if f.exists():
            jobs += [("screen", None, root, str(scr / root), json.loads(l)) for l in f.read_text().splitlines() if l.strip()]
    print(len(jobs), "episodes", file=sys.stderr)
    with ProcessPoolExecutor(4) as ex, open(sys.argv[1], "w") as out:
        for rec in ex.map(one, jobs, chunksize=8):
            out.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
