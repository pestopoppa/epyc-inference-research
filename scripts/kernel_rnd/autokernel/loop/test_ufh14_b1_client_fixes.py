"""UFH14-B1 client fixes D1-D5 (model-independent, no network)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from . import actor_serving as serving
from . import actors


def _params():
    return serving.derive("http://127.0.0.1:1", props={
        "default_generation_settings": {"n_ctx": 200000}})


class ClientFixes(unittest.TestCase):
    def test_d1_d2_codex_argv(self):
        params = _params()
        extra = serving.codex_serving_args(params, "loc")
        b = actors.Backend("codex", "m", "high", "codex", codex_extra=extra)
        argv = b.argv("hi", Path("/w"))
        self.assertIn("model_auto_compact_token_limit=%d" % params.compact_at, argv)
        self.assertTrue(any("stream_idle_timeout_ms" in a for a in argv))
        self.assertEqual(argv.count("-c") , len(extra) // 2 + 1)
        self.assertEqual(actors.Backend("codex", "m", "high", "codex").argv("hi", Path("/w")),
                         ["codex", "exec", "--skip-git-repo-check", "-m", "m", "-c",
                          'model_reasoning_effort="high"', "-C", "/w", "hi"])

    def test_codex_helper_off_is_identity(self):
        b = actors.Backend("codex", "m", "high", "codex")
        self.assertIs(actors.codex_backend_with_serving(actors.ActorSeat(), b, "p", "http://127.0.0.1:1"), b)
        self.assertIs(actors.codex_backend_with_serving(None, b, "p", None), b)

    def test_d3_pin_and_reinject(self):
        with tempfile.TemporaryDirectory() as d:
            pin = serving.pin_task_prompt_for_compaction("DO THE TASK", d, "seat/1")
            seat = actors.ActorSeat(pin_task_prompt=True)
            out = actors.resume_with_pinned_prompt(seat, "continue", pin)
            self.assertIn("DO THE TASK", out)
            self.assertEqual(actors.resume_with_pinned_prompt(seat, out, pin), out)
            self.assertEqual(actors.resume_with_pinned_prompt(actors.ActorSeat(), "x", pin), "x")

    def test_d4_protocol_backend_agnostic(self):
        seat = actors.ActorSeat(answer_protocol="f2")
        self.assertTrue(actors.seat_answer_prompt(seat, "p").endswith(actors.ANSWER_JSON_FIRST_RULE))
        self.assertEqual(actors.seat_answer_prompt(actors.ActorSeat(), "p"), "p")
        self.assertEqual(serving.codex_answer_protocol_suffix("off", "r"), "")

    def test_d5_stagger(self):
        self.assertEqual(serving.compute_stagger_delays([0, 1, 2], 0.0), {0: 0.0, 1: 0.0, 2: 0.0})
        self.assertEqual(serving.compute_stagger_delays([0, 1, 2, 3], 5.0, [[0, 1, 2]]),
                         {0: 0.0, 1: 5.0, 2: 10.0, 3: 0.0})
        slept = []
        res = actors.launch_staggered([0, 1, 2], lambda i: i * 2, stagger_s=3.0,
                                      sleep_fn=slept.append)
        self.assertEqual(res, {0: 0, 1: 2, 2: 4})
        self.assertEqual(sorted(slept), [3.0, 6.0])
        with self.assertRaises(ValueError):
            actors.launch_staggered([0], lambda i: (_ for _ in ()).throw(ValueError()))


if __name__ == "__main__":
    unittest.main()
