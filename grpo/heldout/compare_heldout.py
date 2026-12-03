"""Held-out comparison for the 1121a decision (user, 2026-11-21: option 2), scored two ways so CPU load cannot decide it.

The 13-min cap is wall clock, and the base eval ran beside 1120b's rollouts (CPU load up to ~76 on 32 cores) while the
adapter eval may run on a quiet node.  So besides the harness verdict ("clock rule") every episode is also scored on
generated tokens, which do not depend on load ("token rule", budget 15,500 = 9-minute bundle x ~29 tok/s on the scorer):
    pass     resolved and tokens to the first submit_patch <= budget
    unknown  stopped by the wall-clock cap, not resolved, and still under the token budget (load may have cut it short)
    fail     everything else (incl. resolved over budget, as in the screens)
Paired by (task, seed); a pair counts only when both sides are known.

Run from the workspace root with pilot/episodes.py staged beside this file's parent (as finalize_screen.py):
    python <stage>/compare_heldout.py results/heldout/grpo-base [results/heldout/ADAPTER_LABEL]
"""
import collections, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pilot"))
import episodes as E  # noqa: E402

W = Path.cwd()
BUDGET = 15500


def one(job):
    out, root, res = job
    ep = Path(out) / root / f"s{res['seed']}" / res["instance_id"]
    eff = E.episode_effort(ep)
    tok = eff["tokens_to_submit"] if eff else None
    timed_out = "session timeout" in (res.get("error") or "")
    if res.get("resolved") and tok is not None and tok <= BUDGET:
        verdict = "pass"
    elif timed_out and not res.get("resolved") and (tok is None or tok < BUDGET):
        verdict = "unknown"
    else:
        verdict = "fail"
    return {"key": (root, res["instance_id"], res["seed"]), "resolved": bool(res.get("resolved")),
            "timed_out": timed_out, "tokens": tok, "verdict": verdict}


def load(out):
    jobs = []
    for root in ("iter1", "iter3"):
        f = W / out / root / "results.jsonl"
        if f.exists():
            jobs += [(str(W / out), root, json.loads(l)) for l in f.read_text().splitlines() if l.strip()]
    with ProcessPoolExecutor(8) as ex:
        return {r["key"]: r for r in ex.map(one, jobs, chunksize=8)}


def sign_p(w, l):
    """Two-sided exact sign test on discordant pairs."""
    n = w + l
    if not n:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def summary(name, eps):
    v = collections.Counter(r["verdict"] for r in eps.values())
    n, res, to = len(eps), sum(r["resolved"] for r in eps.values()), sum(r["timed_out"] for r in eps.values())
    tasks = len({k[:2] for k in eps})
    print(f"{name}: {n} episodes on {tasks} tasks | clock rule resolved {res} ({res / n:.1%}) | hit the wall cap {to}")
    known = v["pass"] + v["fail"]
    print(f"   token rule: pass {v['pass']} | fail {v['fail']} | unknown {v['unknown']}"
          f" | pass rate of known {v['pass'] / max(known, 1):.1%}")


def main():
    runs = [(a, load(a)) for a in sys.argv[1:]]
    for a, eps in runs:
        summary(a, eps)
    if len(runs) == 2:
        (_, A), (_, B) = runs
        both = sorted(set(A) & set(B))
        print(f"\npaired (task, seed): {len(both)} in both runs")
        for rule, get in (("clock", lambda r: r["resolved"]), ("token", lambda r: r["verdict"])):
            if rule == "clock":
                pairs = [(get(A[k]), get(B[k])) for k in both]
            else:
                pairs = [(get(A[k]) == "pass", get(B[k]) == "pass") for k in both
                         if "unknown" not in (A[k]["verdict"], B[k]["verdict"])]
            a, b = sum(x for x, _ in pairs), sum(y for _, y in pairs)
            w, l = sum(y and not x for x, y in pairs), sum(x and not y for x, y in pairs)
            print(f"   {rule} rule on {len(pairs)} pairs: first {a} vs second {b} ({(b - a) / max(len(pairs), 1):+.1%})"
                  f" | second wins {w}, loses {l} | sign test p = {sign_p(w, l):.3f}")


if __name__ == "__main__":
    main()
