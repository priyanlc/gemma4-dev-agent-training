#!/usr/bin/env python3
"""Print the trainer flags of one training stage from its recorded arguments (args/<run>.args.json, written by the
run itself). Usage: python3 launch_stage.py 1123a [--max-steps 11]

The flags are meant for the stage's own code copy (see README.md): each args.json was written by that copy's parser,
so every recorded value is passed back explicitly and no default of a later version can change the behaviour.
--max-steps overrides the recorded limit with the number of updates that were kept from the stage."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = {"1120b": "code-1120b", "1121a": "code-2pod", "1122a": "code-1122a", "1123a": "code-1123a", "1125a": "code-1125a",
        "1126a": "code-shortpen", "1126b": "code-flatten", "1127a": "../.."}   # 1127a: the repository's grpo/ itself
LAUNCHER_SETS = {"rollout_pod2"}   # run_grpo31b_2pod.sh passes --rollout-pod2 itself


def flags(run: str, max_steps: int | None = None) -> list[str]:
    a = json.loads((HERE / "args" / f"{run}.args.json").read_text())
    if max_steps is not None:
        a["max_steps"] = max_steps
    root = HERE / "code" / CODE[run] if run != "1127a" else HERE.parent
    known = set(re.findall(r'add_argument\("(--[a-z0-9-]+)"', (root / "grpo31b.py" if run == "1127a" else root / "runpod/grpo31b.py").read_text()))
    out = []
    for k, v in a.items():
        f = "--" + k.replace("_", "-")
        if k in LAUNCHER_SETS or v is None or v is False or v == "":
            continue
        if f not in known:
            raise SystemExit(f"{run}: recorded argument {k} has no flag {f} in its code copy")
        out += [f] if v is True else [f, *map(str, v)] if isinstance(v, list) else [f, str(v)]
    return out


if __name__ == "__main__":
    run = sys.argv[1]
    ms = int(sys.argv[sys.argv.index("--max-steps") + 1]) if "--max-steps" in sys.argv else None
    print(" ".join(flags(run, ms)))
