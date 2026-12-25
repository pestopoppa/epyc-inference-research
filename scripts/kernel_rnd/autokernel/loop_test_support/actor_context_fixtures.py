"""Shared actor context fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from autokernel.loop import actors

CONTROL_FIXTURE = (Path(__file__).parent.parent / "loop" / "fixtures") / "ds41-run8-planner-prompt-node-profile.txt"


#: 0e9e0b4a added this limitation to the prospective renderer. Preserve the
#: original historical control bytes and reconcile the current renderer by
#: applying this ONE explicit prose delta in memory, never rewriting run 8.
PATH_AGGREGATE_LIMITATION = (
    "Per-call PATH aggregates above pool every node shape and phase "
    "that hits one weight path, prefill included -- their bandwidth is "
    "NOT a roofline reading. The ROOFLINE GAP table below is the "
    "per-node replacement for that framing.")


#: What the live planner/author actually send: the control bytes plus `\n\n` + actors.ANTI_GAMING_RULE,
#: appended by 57f6db044 (R24-6, intentional). Verified equal to sha256(control + that one clause).
LIVE_PROMPT_SHA256 = "d9e5c4afaef8bc666d71573ef4f58814f92d0bc32d36739e647cdc032b1a6255"  # AK-PM-17-S1 expected_outcome


CPU_FORMAT = dict(
    platform="the CPUs in the selected original serving launch",
    target_path="one source path on the selected CPU serving route",
    profile_rule=("use the original CPU launch/model and inspect its source route; "
                  "if the CPU profile is unavailable, state that limit and do not invent "
                  "timing evidence"))


HYPOTHESIS = json.dumps({"mechanism_id": "akm-x", "statement": "s", "falsifier": "f",
                         "target_surface": "ggml/src/x.c", "target_symbol": "g"})


#: DS41 audit (2026-10), fix 1: exactly what got appended to `_HYPOTHESIS_TASK`'s abstain
#: sentence (the optional mechanism/family/target identity fields). The run-8 FIXTURE
#: below is frozen historical bytes -- hash-pinned to an external system of record
#: (`RUN8_RECORDED_SHA256`) -- and is never rewritten to track a later prompt edit; this
#: constant is what lets the tests below reconcile "wrapped in TODAY's template" against
#: that permanently-old-template fixture.
ABSTAIN_IDENTITY_EXTENSION = (
    ' If the reason is that a mechanism you considered is ALREADY IMPLEMENTED, name what '
    'you found so it is not re-proposed: {"abstain": "<specific reason>", "mechanism_id": '
    '"<its id/slug>", "mechanism_family": "<short family, e.g. local quant/dot kernel>", '
    '"target_surface": "<path>", "target_symbol": "<function>"} -- all four identity '
    'fields are optional; include only what you actually found, omit the rest.')


#: P1-G (belief redesign, 2026-10): `relies_on_claims` was added to the JSON reply template,
#: plus one explanatory paragraph before `Rules:`. Both fall in the template suffix; the
#: frozen fixtures predate them, so the reconciliation strips exactly these two pieces from
#: the live suffix (an in-memory delta, never a rewrite of recorded bytes).
RELIES_ON_TEMPLATE_DELTA = (
    (',\n  "expected_outcome": {"direction": "improve", "min_effect_fraction": 0.02}'
     ',\n  "relies_on_claims": ["<claim id>"]', ""),
    # AK-PM-17-S1 (2026-11-22): the planner is also asked for a declared expected_outcome.
    ('"expected_outcome" is your prediction, declared BEFORE the run, of what the matched A/B '
     'will show: "direction" is one of "improve", "no_change" or "regress", and '
     '"min_effect_fraction" is the smallest effect you expect as a fraction (0.02 = 2%), or null '
     'if you cannot size it. It is scored against the measurement afterwards as your diagnosis '
     'accuracy; it never changes how the candidate is gated or measured.\n\n'
     'In either reply, proposal or abstention, "relies_on_claims" lists the claim ids (clm_...) '
     'from the belief-kernel evidence section that your answer depends on; [] if none. It is '
     'optional and decides nothing about your answer. Only knob-, target- and sibling-scoped '
     'claims count; host-ceiling lines are background and are not accepted as reliance. Before '
     'answering, read the target-tier and "Tried" lines for your mechanism\'s family and list every '
     'claim id whose result your answer builds on, differs from, or avoids repeating; answer [] '
     'only if no shown claim bears on it.\n\n', ""))


#: 952c4d859 (2026-11): both abstain forms in the live template also carry `relies_on_claims`.
#: The frozen fixtures predate it, so it is applied (forward) / stripped (legacy) in memory too.
ABSTAIN_RELIES = ', "relies_on_claims": ["<claim id>"]'


_ABSTAIN_SPOTS = (('"<specific reason>"}.', '"<specific reason>"' + ABSTAIN_RELIES + '}.'),
                  ('"target_symbol": "<function>"} -- all four',
                   '"target_symbol": "<function>"' + ABSTAIN_RELIES + '} -- all four'))


def _with_abstain_relies(text: str) -> str:
    for old, new in _ABSTAIN_SPOTS:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    return text


def _with_relies_delta(prompt: str) -> str:
    """Apply the P1-G template delta (forward) to a prompt made under the old template."""
    old_tail = '"<the function you will change>"}\n\nRules:'
    assert prompt.count(old_tail) == 1
    return _with_abstain_relies(prompt.replace(
        old_tail, '"<the function you will change>"' + RELIES_ON_TEMPLATE_DELTA[0][0]
        + '}\n\n' + RELIES_ON_TEMPLATE_DELTA[1][0] + 'Rules:', 1))


def _real_prompt() -> str:
    """Prospective engineering control, derived from immutable historical bytes."""
    historical = CONTROL_FIXTURE.read_text(encoding="utf-8")
    marker = "\n\n### Host phases, share of decode"
    assert historical.count(marker) == 1
    prompt = historical.replace(marker, "\n" + PATH_AGGREGATE_LIMITATION + marker, 1)
    # P1-G: the live template also carries `relies_on_claims`; the frozen control predates it.
    return _with_relies_delta(prompt)


def _real_context_text(prompt: str | None = None, *, legacy_suffix: bool = False) -> str:
    """The rendered bundle inside the real prompt: everything the template wraps.

    `legacy_suffix` strips `ABSTAIN_IDENTITY_EXTENSION` from the live template's
    suffix before matching: the frozen run-8 FIXTURE was captured under the OLD
    template and its bytes never change, so extracting ITS inner context text needs
    the OLD ending, not today's."""
    marker = "\x00CONTEXT\x00"
    prefix, suffix = actors._HYPOTHESIS_TASK.format(context=marker, **CPU_FORMAT).split(marker)
    if legacy_suffix:
        for piece, replacement in RELIES_ON_TEMPLATE_DELTA:
            assert suffix.count(piece) == 1, piece
            suffix = suffix.replace(piece, replacement)
        assert suffix.count(ABSTAIN_RELIES) == 2
        suffix = suffix.replace(ABSTAIN_RELIES, "")
        assert suffix.endswith(ABSTAIN_IDENTITY_EXTENSION)
        suffix = suffix[:-len(ABSTAIN_IDENTITY_EXTENSION)]
    prompt = _real_prompt() if prompt is None else prompt
    assert prompt.startswith(prefix) and prompt.endswith(suffix)
    return prompt[len(prefix):len(prompt) - len(suffix)]


#: What a knobs-off plain opencode call now carries (operator 2026-09-25): a per-call
#: config that only turns snapshot tracking off, marked as the plain seat's, and
#: nothing else -- no arm label, no trim switches, and (asserted by the callers) not
#: one changed prompt byte.
SNAPSHOT_ONLY_CONFIG = {"$schema": "https://opencode.ai/config.json", "snapshot": False}


def config_body(env):
    """The per-call OPENCODE_CONFIG's JSON, read while the call is in flight."""
    path = (env or {}).get("OPENCODE_CONFIG")
    return json.loads(Path(path).read_text()) if path else None


def assert_snapshot_only(case, env, body, ws=None, role=None):
    """`role="critic"`: its knobs-off config also carries the never-ask permission block
    (`actor_opencode_config.CRITIC_NEVER_ASK`; an auto-rejected ask ends its session)."""
    from autokernel.loop import actor_opencode_config as aoc
    # The planner's belief summary (`AK_ACTOR_BELIEF_CONTEXT`) rides every planner call now
    # that belief context is mandatory; it is evidence for the metrics row, not a seat knob.
    case.assertEqual(set(env or {}) - {actors.BELIEF_ENV},
                     {"OPENCODE_CONFIG", actors.SEAT_ENV_PLAIN_CONFIG},
                     "knobs off: the snapshot-off config and nothing else (no arm, no trim)")
    case.assertEqual(env[actors.SEAT_ENV_PLAIN_CONFIG], "1")
    expect = dict(SNAPSHOT_ONLY_CONFIG)
    if role == "critic":
        expect["permission"] = aoc.seat_permission("critic")
    case.assertEqual(body, expect)
    if ws is not None:
        # One registry-owned directory per call, beside the lanes, never inside one.
        case.assertEqual(Path(env["OPENCODE_CONFIG"]).parent.parent,
                         Path(ws).parent / actors.SEAT_CONFIG_DIR,
                         "beside the lane, never inside the worktree")
