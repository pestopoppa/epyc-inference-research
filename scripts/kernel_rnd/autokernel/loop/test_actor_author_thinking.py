"""OAB-24: the author's reasoning switch (`--actor-author-thinking {default,off}`).

Operator, 2026-09-25: the local 27B AUTHOR runs with thinking OFF, author calls only;
the planner keeps reasoning on. DS41 run 10c's author decoded 74,288 tokens in 2,700 s
re-deriving the block_q8_2_x4 layout inside <think> and made zero edits.

What must hold:

* config: "off" puts `chat_template_kwargs: {"enable_thinking": false}` in the model
  `options` of the AUTHOR's per-call OPENCODE_CONFIG (plain and bounded seat), merged
  with `limit` on the same model entry; planner and critic configs never carry it, and
  "default" (the library default) is the historical config byte for byte;
* record: the arm label gains `+think-off` and the metrics row's `budgets` block names
  the switch;
* wire: opencode 1.18.31 really sends it. `OpencodeMockBody` runs the INSTALLED opencode
  against a local recording HTTP server (no model server anywhere: the provider's
  baseURL is rewritten to the mock in a scratch copy of the global config, under a
  scratch HOME/XDG so the real global config -- and :8083 -- are unreachable) and
  asserts the kwarg in the captured POST body of the author call, and its absence in the
  planner's.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import unittest

from autokernel.loop import actor_opencode_config as aoc, actors
from ..loop_test_support.actor_author_thinking_fixtures import (
    MODEL,
    KWARG,
    SCHEMA,
    REAL_GLOBAL,
    OPENCODE,
    _model_entry,
    run_opencode_against_mock,
    _chat_bodies,
)


class AuthorThinkingConfig(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self._tmp.name) / "lane"
        self.ws.mkdir()
        self.backend = actors.backend_for(MODEL, "high")

    def tearDown(self):
        self._tmp.cleanup()

    def test_model_thinking_block(self):
        self.assertEqual(aoc.model_thinking(MODEL, "default"), {})
        self.assertEqual(aoc.model_thinking(MODEL, "off"),
                         {"provider": {"qwen-gpu": {"models": {"qwen3.8-27b": {
                             "options": {"chat_template_kwargs": KWARG}}}}}})
        with self.assertRaises(ValueError):
            aoc.model_thinking(MODEL, "on")
        with self.assertRaises(ValueError):
            aoc.model_thinking("no-provider", "off")
        # A shared constant is never aliased into a config.
        block = aoc.model_thinking(MODEL, "off")
        _model_entry(block)["options"]["chat_template_kwargs"]["enable_thinking"] = True
        self.assertIs(aoc.THINKING_OFF_OPTIONS["chat_template_kwargs"]["enable_thinking"],
                      False)

    def test_limits_and_thinking_share_the_model_entry(self):
        for config in (
                aoc.build_plain_config(role="author", lane=self.ws, model=MODEL,
                                       context_limit=131072, output_limit=32768,
                                       thinking="off"),
                aoc.build_actor_config(role="author", lane=self.ws, model=MODEL,
                                       instructions_path=self.ws / "i.md",
                                       context_limit=131072, output_limit=32768,
                                       thinking="off")):
            self.assertEqual(config["provider"], {"qwen-gpu": {"models": {"qwen3.8-27b": {
                "limit": {"context": 131072, "output": 32768},
                "options": {"chat_template_kwargs": KWARG}}}}})

    def test_default_is_byte_identical(self):
        for kw in ({}, {"context_limit": 131072, "output_limit": 8192}):
            with self.subTest(**kw):
                self.assertEqual(
                    json.dumps(aoc.build_plain_config(role="author", lane=self.ws,
                                                      model=MODEL, lane_guard=True, **kw)),
                    json.dumps(aoc.build_plain_config(role="author", lane=self.ws,
                                                      model=MODEL, lane_guard=True,
                                                      thinking="default", **kw)))
                self.assertEqual(
                    json.dumps(aoc.build_actor_config(role="author", lane=self.ws,
                                                      model=MODEL,
                                                      instructions_path=self.ws / "i.md",
                                                      **kw)),
                    json.dumps(aoc.build_actor_config(role="author", lane=self.ws,
                                                      model=MODEL,
                                                      instructions_path=self.ws / "i.md",
                                                      thinking="default", **kw)))
        self.assertEqual(aoc.seat_label("plain"), "plain")
        self.assertEqual(aoc.seat_label("plain", thinking_off=False), "plain")

    def test_label(self):
        self.assertEqual(aoc.seat_label("bounded", context_limit=131072, output_limit=32768,
                                        thinking_off=True, concise=True),
                         "bounded+ctx128k+out32k+think-off+concise")

    # -- seat wiring: what `_seat_call` / `_seated` write (no call is run) -------------

    def _plain(self, role: str, seat: actors.ActorSeat) -> tuple[dict, dict]:
        env = actors._seat_call(seat, self.backend, role, self.ws, {})
        return env, json.loads(Path(env["OPENCODE_CONFIG"]).read_text())

    def test_plain_author_carries_it_planner_and_critic_do_not(self):
        seat = actors.ActorSeat(bounded=False, author_thinking="off", context_limit=131072,
                                output_limit=8192, author_output_limit=32768)
        env, config = self._plain("author", seat)
        self.assertEqual(_model_entry(config)["options"], {"chat_template_kwargs": KWARG})
        self.assertEqual(env[actors.SEAT_ENV_ARM], "plain+ctx128k+out32k+think-off")
        self.assertEqual(json.loads(env[actors.SEAT_ENV_BUDGETS])["thinking"], "off")
        for role in ("planner", "critic"):
            with self.subTest(role=role):
                env, config = self._plain(role, seat)
                self.assertNotIn("options", _model_entry(config))
                self.assertNotIn("think", env[actors.SEAT_ENV_ARM])
                self.assertNotIn("thinking", json.loads(env[actors.SEAT_ENV_BUDGETS]))

    def test_bounded_author_carries_it_planner_does_not(self):
        planner = actors.AgentPlanner(
            workspace=self.ws, backend=self.backend,
            seat=actors.ActorSeat(bounded=True, author_thinking="off"))
        _backend, env = planner._seated("author", {})
        config = json.loads(Path(env["OPENCODE_CONFIG"]).read_text())
        self.assertEqual(_model_entry(config), {"options": {"chat_template_kwargs": KWARG}})
        self.assertEqual(env[actors.SEAT_ENV_ARM], "bounded+think-off")
        _backend, env = planner._seated("planner", {})
        self.assertNotIn("provider", json.loads(Path(env["OPENCODE_CONFIG"]).read_text()))
        self.assertEqual(env[actors.SEAT_ENV_ARM], "bounded")

    def test_knobs_off_author_is_the_historical_call(self):
        env, config = self._plain("author", actors.ActorSeat(bounded=False))
        self.assertEqual(config, {"$schema": SCHEMA, "snapshot": False})
        self.assertNotIn(actors.SEAT_ENV_ARM, env)
        self.assertNotIn(actors.SEAT_ENV_BUDGETS, env)

    def test_thinking_alone_reaches_the_metrics_row(self):
        seat = actors.ActorSeat(bounded=False, author_thinking="off")
        env, _config = self._plain("author", seat)
        self.assertEqual(json.loads(env[actors.SEAT_ENV_BUDGETS]),
                         {"concise": False, "context_limit": 0, "output_limit": 0,
                          "thinking": "off"})
        block = actors._budgets_of(env, None, False, None)
        self.assertEqual(block["thinking"], "off")
        limits_only = {actors.SEAT_ENV_BUDGETS: json.dumps({"context_limit": 131072})}
        self.assertEqual(actors._budgets_of(limits_only, None, False, None)["thinking"],
                         "default")

    def test_cli_knob(self):
        from autokernel.loop import run
        # Operator 2026-09-26: the default moved to "medium" (test_actor_author_medium).
        self.assertEqual(aoc.DEFAULT_AUTHOR_THINKING, "medium")
        self.assertEqual(run._actor_thinking(argparse.Namespace(actor_author_thinking="off")),
                         {"author_thinking": "off", "author_action_rule": False})
        source = Path(run.__file__).read_text(encoding="utf-8")
        parser_source = Path(run.__file__).with_name("run_args.py").read_text(encoding="utf-8")
        block = parser_source[parser_source.index('"--actor-author-thinking"'):][:300]
        self.assertIn("DEFAULT_AUTHOR_THINKING", block)
        self.assertIn("THINKING_CHOICES", block)
        # The planner/author seat takes it; the critic's seat construction does not.
        critic = source[source.index("make_critic=lambda worker"):][:600]
        self.assertNotIn("_actor_thinking", critic)
        planner = source[source.index("def make_planner(worker)"):][:2400]
        self.assertIn("**_actor_thinking(args)", planner)


# -------------------------------------------------------------------------------------
# The wire: installed opencode -> recording mock server.
# -------------------------------------------------------------------------------------

@unittest.skipUnless(OPENCODE and REAL_GLOBAL.is_file()
                     and "http://127.0.0.1:8083/v1" in REAL_GLOBAL.read_text(errors="replace"),
                     "needs the installed opencode and the host's qwen-gpu global config")
class OpencodeMockBody(unittest.TestCase):

    def _assert_bodies(self, role: str, seat: actors.ActorSeat, expect: bool):
        records, _config, err = run_opencode_against_mock(role, seat)
        bodies = _chat_bodies(records)
        self.assertTrue(bodies, f"opencode sent no chat completion; stderr: {err}")
        for body in bodies:
            self.assertEqual(body.get("model"), "qwen3.8-27b")
            if expect:
                self.assertEqual(body.get("chat_template_kwargs"), KWARG)
            else:
                self.assertNotIn("chat_template_kwargs", body)
        return bodies

    def test_plain_author_body_carries_the_kwarg(self):
        bodies = self._assert_bodies("author", actors.ActorSeat(
            bounded=False, author_thinking="off", context_limit=131072,
            author_output_limit=32768, output_limit=8192), True)
        # The limit rides the same model entry; above opencode's 32000 ceiling the call's
        # env raises it (OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX), so 32768 reaches the wire.
        self.assertTrue(any(b.get("max_tokens") == 32768 for b in bodies))

    def test_plain_planner_body_does_not(self):
        self._assert_bodies("planner", actors.ActorSeat(
            bounded=False, author_thinking="off", context_limit=131072,
            planner_output_limit=16384, output_limit=8192), False)

    def test_bounded_author_body_carries_the_kwarg(self):
        self._assert_bodies("author", actors.ActorSeat(
            bounded=True, fan_out=False, author_thinking="off"), True)


if __name__ == "__main__":   # evidence dump: python3 -m autokernel.loop.test_actor_author_thinking
    import sys
    role = sys.argv[1] if len(sys.argv) > 1 else "author"
    records, config, err = run_opencode_against_mock(role, actors.ActorSeat(
        bounded=False, author_thinking="off", context_limit=131072,
        planner_output_limit=16384, author_output_limit=32768, output_limit=8192))
    print("PER-CALL CONFIG:", json.dumps(config, indent=2))
    for body in _chat_bodies(records):
        slim = {k: v for k, v in body.items() if k not in ("messages", "tools")}
        slim["messages"] = f"<{len(body.get('messages') or [])} messages>"
        slim["tools"] = f"<{len(body.get('tools') or [])} tools>"
        print("CAPTURED POST BODY:", json.dumps(slim, indent=2))
    print("STDERR TAIL:", err[-600:])
