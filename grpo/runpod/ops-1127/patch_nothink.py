"""27 Nov change on top of code-flatten: the speed term stops charging for thinking. Usage: python3 patch_nothink.py CODE_DIR"""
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
    ('''WEIGHTS_V3S = {**WEIGHTS_V3, "speed": 0.15, "speed_knee": None, "speed_floor": None, "short_penalty": 0.0}''',
     '''# speed_action_budget (2026-11-27, user decision): when set, the speed term and the short penalty count the tokens
# generated outside the thinking channel (tool calls, edits, text) up to the effective submit, with this many of them
# as the point where the bonus reaches 0; knee and floor are then in those tokens too. Thinking neither earns nor
# costs reward inside the token budget, which still counts every token (an over-budget pass stays a fail). In 5,878
# attempts of 1123a-1126b more thinking never went with passing at any turn position, and a speed term on all tokens
# shortened it by 15-30%. None = all generated tokens against the token budget (1126b and before).
WEIGHTS_V3S = {**WEIGHTS_V3, "speed": 0.15, "speed_knee": None, "speed_floor": None, "short_penalty": 0.0,
               "speed_action_budget": None}'''),
])

sub("pilot/episodes.py", [
    ('''ACTION_KINDS = ("edit", "check", "test", "submit")   # turns that act; the rest read''',
     '''ACTION_KINDS = ("edit", "check", "test", "submit")   # turns that act; the rest read
THOUGHT_END = 101            # <channel|>: closes the thinking channel in a reply (its opener is usually in the prompt)
THOUGHT_CHARS_PER_TOKEN = 3.55   # median over 1126b replies; only for a turn logged without token ids


def thinking_tokens(reply_ids: list | None, n: int, thought_chars: int) -> int:
    """Reply tokens spent in the thinking channel: everything up to and including the first <channel|>. A reply with
    thinking and no closer was cut off inside the channel and is all thinking. Estimated from the thought's length
    when the ids were not logged."""
    if not reply_ids:
        return min(n, round(thought_chars / THOUGHT_CHARS_PER_TOKEN))
    if THOUGHT_END in reply_ids:
        return reply_ids.index(THOUGHT_END) + 1
    return len(reply_ids) if thought_chars else 0'''),
    ('''                 "usable": usable, "thought": len(reply.get("reasoning_content") or "")}''',
     '''                 "usable": usable, "thought": len(reply.get("reasoning_content") or "")}
            t["think_n"] = thinking_tokens(c, t["n"], t["thought"])'''),
    ('''    tokens, and `work` = turns + tokens / efficiency_tokens_per_turn. Also per-turn means over the whole episode,''',
     '''    tokens (and their split into thinking and action tokens, see thinking_tokens), and `work` = turns + tokens /
    efficiency_tokens_per_turn. Also per-turn means over the whole episode,'''),
    ('''    return {"turns_to_submit": n_turns, "tokens_to_submit": tokens,''',
     '''    think = sum(t["think_n"] for t in upto)
    return {"turns_to_submit": n_turns, "tokens_to_submit": tokens,
            "think_tokens_to_submit": think, "action_tokens_to_submit": tokens - think,'''),
    ('''    costs = cost_terms(d)
    effort = episode_effort(ep_dir)''',
     '''    costs = cost_terms(d)
    effort = episode_effort(ep_dir)
    action_budget = WEIGHTS_V3S.get("speed_action_budget")   # the speed term on action tokens, thinking is free'''),
    ('''            "r_speed": speed((effort or {}).get("tokens_to_submit"), r_pass, token_budget),''',
     '''            "r_speed": speed((effort or {}).get("action_tokens_to_submit" if action_budget else "tokens_to_submit"),
                             r_pass, action_budget if action_budget and token_budget else token_budget),'''),
    ('''"episode_rewards", "apply_efficiency", "flatten_all_fail", "capped_under_budget",''',
     '''"episode_rewards", "apply_efficiency", "flatten_all_fail", "capped_under_budget", "thinking_tokens",'''),
])

sub("runpod/grpo31b.py", [
    ('''    ap.add_argument("--flatten-all-fail", action="store_true",''',
     '''    ap.add_argument("--speed-action-budget", type=int, default=None,
                    help="thinking is free for the speed term (27 Nov): the speed bonus and the short penalty count "
                         "the tokens generated outside the thinking channel, reaching 0 at this many; --speed-knee "
                         "and --speed-floor are then in those tokens. --token-budget still counts every token")
    ap.add_argument("--flatten-all-fail", action="store_true",'''),
    ('''    if a.speed_knee is not None:
        import reward as reward_mod
''',
     '''    if a.speed_action_budget is not None:
        import reward as reward_mod
        if a.reward != "v3s" or a.speed_knee is None or not a.speed_knee < a.speed_action_budget < a.token_budget:
            ap.error("--speed-action-budget needs --reward v3s and --speed-knee < its value < --token-budget")
        reward_mod.WEIGHTS_V3S["speed_action_budget"] = a.speed_action_budget
    if a.speed_knee is not None:
        import reward as reward_mod
'''),
])

(root / "pilot/test_episodes.py").write_text((root / "pilot/test_episodes.py").read_text() + '''

def test_speed_counts_action_tokens_only():
    from episodes import THOUGHT_END, thinking_tokens
    from reward import WEIGHTS_V3S
    assert thinking_tokens([5, 6, THOUGHT_END, 7, 8], 5, 10) == 3          # up to and including the closer
    assert thinking_tokens([5, THOUGHT_END, 7, THOUGHT_END, 8], 5, 10) == 2  # the first closer ends the thinking
    assert thinking_tokens([5, 6, 7], 3, 10) == 3 and thinking_tokens([5, 6, 7], 3, 0) == 0  # cut off inside / none
    assert thinking_tokens(None, 100, 355) == 100 and thinking_tokens(None, 300, 355) == 100  # no ids: estimated
    old = dict(WEIGHTS_V3S)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        think = lambda n: [7] * (n - 1) + [THOUGHT_END]
        call = lambda ids, name: {"tools_sha": "x", "prompt_token_ids": [1, 2], "token_ids": ids, "logprobs": [-0.1] * len(ids),
                                  "finish_reason": "tool_calls", "reply": {"tool_calls": [{"function": {"name": name}}],
                                                                           "reasoning_content": "abcd"}}
        def write(n_think):   # two turns of n_think thinking tokens + 50 action tokens each, then a resubmit
            with gzip.open(d / "llm_calls.jsonl.gz", "wt") as f:
                for name in ("run_command", "submit_patch", "submit_patch"):
                    f.write(json.dumps(call(think(n_think) + [3] * 50, name)) + "\\n")
        task = {"instance_id": "t", "FAIL_TO_PASS": [], "patch": ""}
        try:
            write(450)
            e = episode_effort(d)
            assert (e["tokens_to_submit"], e["think_tokens_to_submit"], e["action_tokens_to_submit"]) == (1000, 900, 100)
            WEIGHTS_V3S.update(speed=0.10, speed_knee=400, speed_floor=(100, 200), short_penalty=0.05)
            all_tokens = episode_rewards(d, {"resolved": True}, task, 1550)["r_speed"]      # 1126b: 1,000 of 1,550
            WEIGHTS_V3S["speed_action_budget"] = 600
            a = episode_rewards(d, {"resolved": True}, task, 1550)
            assert abs(a["r_speed"] + 0.5) < 1e-9 and a["r_speed"] != all_tokens            # 100 action tokens: short
            write(600)                                                                      # more thinking, same actions
            b = episode_rewards(d, {"resolved": True}, task, 1550)
            assert b["r_speed"] == a["r_speed"] and b["r_pass"] == 1.0                      # thinking is free ...
            write(800)
            c = episode_rewards(d, {"resolved": True}, task, 1550)
            assert c["over_budget"] and c["r_pass"] == 0.0 and c["r_speed"] == 0.0          # ... inside the token budget
        finally:
            WEIGHTS_V3S.clear()
            WEIGHTS_V3S.update(old)
''')
print("no-think speed patched", root)
