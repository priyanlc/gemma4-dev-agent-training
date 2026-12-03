"""26 Nov change on top of code-1125a: a small penalty for short solves. Usage: python3 patch_shortpen.py CODE_DIR"""
import sys
from pathlib import Path

root = Path(sys.argv[1])


def sub(rel, pairs):
    p = root / rel
    s = p.read_text()
    for a, b in pairs:
        assert s.count(a) == 1, (rel, a[:70], s.count(a))
        s = s.replace(a, b)
    p.write_text(s)


sub("rewards/reward.py", [
    ('''# knee in tokens, None = uncapped (1122a, 1123a); floor = (zero, full) in tokens, None = no floor
WEIGHTS_V3S = {**WEIGHTS_V3, "speed": 0.15, "speed_knee": None, "speed_floor": None}''',
     '''# knee in tokens, None = uncapped (1122a, 1123a); floor = (zero, full) in tokens, None = no floor
# short_penalty (2026-11-26, user decision): reward taken from a pass at or under the floor's `zero` tokens, fading
# linearly to nothing at `full`; flat below `zero`, so a task whose solves are all short gives no signal and nothing
# pays for padding. In reward units (grpo31b.py --short-penalty 0.05), carried inside r_speed; 0 = off (1125a).
WEIGHTS_V3S = {**WEIGHTS_V3, "speed": 0.15, "speed_knee": None, "speed_floor": None, "short_penalty": 0.0}'''),
    ('''    under `zero` tokens, rising linearly to the full value at `full`. 0 for a non-pass, without a budget, or when the
    tokens are unknown."""''',
     '''    under `zero` tokens, rising linearly to the full value at `full`. With WEIGHTS_V3S["short_penalty"] > 0 the term
    goes below 0 under `full`: -short_penalty / WEIGHTS_V3S["speed"] at or under `zero`, so that the weighted term is
    -short_penalty there. 0 for a non-pass, without a budget, or when the tokens are unknown."""'''),
    ('''        s = min(s, max(0.0, min(1.0, (tokens - zero) / (full - zero))))
    return s''',
     '''        ramp = max(0.0, min(1.0, (tokens - zero) / (full - zero)))
        s = min(s, ramp)
        if WEIGHTS_V3S.get("short_penalty"):
            s -= WEIGHTS_V3S["short_penalty"] / WEIGHTS_V3S["speed"] * (1.0 - ramp)
    return s'''),
])

sub("runpod/grpo31b.py", [
    ('''    ap.add_argument("--cpu-script", default="",''',
     '''    ap.add_argument("--short-penalty", type=float, default=None,
                    help="penalty for short solves (26 Nov): this much reward is taken from a pass at or under the "
                         "floor's ZERO tokens, fading to nothing at FULL; needs --speed-floor")
    ap.add_argument("--cpu-script", default="",'''),
    ('''        reward_mod.WEIGHTS_V3S["speed_floor"] = tuple(a.speed_floor)''',
     '''        reward_mod.WEIGHTS_V3S["speed_floor"] = tuple(a.speed_floor)
    if a.short_penalty is not None:
        import reward as reward_mod
        # a short pass must stay above the best fail (0.3) by a wide margin
        if a.speed_floor is None or not 0 <= a.short_penalty <= 0.2 or reward_mod.WEIGHTS_V3S["speed"] <= 0:
            ap.error("--short-penalty needs --speed-floor, a positive speed weight and a value in [0, 0.2]")
        reward_mod.WEIGHTS_V3S["short_penalty"] = a.short_penalty'''),
])

(root / "rewards/test_rewards.py").write_text((root / "rewards/test_rewards.py").read_text() + '''

def test_short_penalty():
    f = dict(knee=10000, floor=(4000, 5000))
    old = dict(WEIGHTS_V3S)
    try:
        assert speed(3000, 1.0, 15500, **f) == 0.0                                   # off by default: the 1125a form
        WEIGHTS_V3S.update(speed=0.10, short_penalty=0.05)                           # what grpo31b.py sets
        w = lambda t, p=1.0: WEIGHTS_V3S["speed"] * speed(t, p, 15500, **f)
        assert abs(w(1000) + 0.05) < 1e-9 and abs(w(4000) + 0.05) < 1e-9             # flat below the floor
        assert abs(w(4500) - 0.025) < 1e-9 and abs(w(5000) - 0.10) < 1e-9            # 0.95 -> 1.10 between 4,000 and 5,000
        assert abs(w(7500) - 0.10) < 1e-9 and abs(w(12750) - 0.05) < 1e-9 and w(15500) == 0.0
        assert w(3000, 0.0) == 0.0                                                   # a fail is not penalised
        assert speed(3000, 1.0, 15500, knee=10000) == 1.0                            # no floor: no penalty
        assert 1.0 + w(100) > 0.3 + 0.5                                              # far above the best fail
    finally:
        WEIGHTS_V3S.clear()
        WEIGHTS_V3S.update(old)
''')
print("short penalty patched", root)
