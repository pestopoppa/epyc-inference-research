import importlib.util
import random
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts/benchmark/spec_splice_bandit_offline_replay.py"
_SPEC = importlib.util.spec_from_file_location("spec_splice_bandit_offline_replay", _PATH)
m = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = m
_SPEC.loader.exec_module(m)

COST = m.CostModel(40.0, 6.0)

CODE = """int add_alpha(int left, int right) {
    int total = left + right;
    log_value("alpha", total);
    return total;
}
int mul_gamma(int left, int right) {
    int product = left * right;
    log_value("gamma", product);
    return product;
}
"""
EDITED = CODE.replace('"gamma"', '"delta"').replace("add_alpha", "add_omega")
PROSE = (
    "Quarterly rainfall shifted unexpectedly while coastal farmers debated whether "
    "drought-tolerant millet could replace their traditional barley harvest."
)


def _run(arm, prompt, response):
    return m.replay(arm, [m.tokenize(prompt)], m.tokenize(response), COST)


def test_tokenizer_is_lossless():
    text = CODE + PROSE + "  \n\t"
    assert "".join(m.tokenize(text)) == text


def test_ngram_drafts_exact_continuation_of_latest_occurrence():
    d = m.NgramDrafter(2, 3)
    d.start([list("abXYZ_abQRS_ab")])
    assert d.draft(8) == list("QRS")
    assert d.draft(2) == list("QR")


def test_suffix_automaton_matches_brute_force_longest_suffix():
    rng = random.Random(1)
    seq = [rng.choice("abc") for _ in range(300)]
    d = m.SuffixAutomatonDrafter(4)
    text = ""
    for tok in seq:
        d.push(tok)
        text += tok
        # longest proper suffix that also ends earlier, then its first occurrence
        want = []
        for n in range(len(text) - 1, 1, -1):
            at = text.find(text[-n:])
            if at + n < len(text):
                want = list(text[at + n : at + n + 4])
                break
        assert d.draft(4) == want


def test_splice_beats_ngram_on_repetitive_code_edit():
    splice = _run("splice_k16", CODE, EDITED)
    ngram = _run("ngram_n6_k16", CODE, EDITED)
    plain = _run("no_draft", CODE, EDITED)
    assert splice.tokens == ngram.tokens == plain.tokens == len(m.tokenize(EDITED))
    assert splice.accepted > ngram.accepted
    assert splice.rounds < ngram.rounds < plain.rounds
    assert splice.wall_ms < plain.wall_ms


@pytest.mark.parametrize("arm", [a for a in m.ARMS if a != "no_draft"])
def test_no_arm_gains_on_novel_prose(arm):
    got = _run(arm, "Summarise the report.", PROSE)
    plain = _run("no_draft", "Summarise the report.", PROSE)
    assert got.accepted <= 4
    assert got.wall_ms >= 0.9 * plain.wall_ms


def test_splice_span_bonus_keeps_cursor_over_more_recent_decoy():
    d = m.SpliceDrafter(8)
    d.start([list("abcdefgh|zzcdQQ|")])
    for tok in "abc":
        d.push(tok)
    first = d.draft(8)
    d.push(first[0])
    d.push(first[1])
    assert d.cursor is not None and d.span >= 2
    assert d.draft(2) == list("abcdefgh|zzcdQQ|")[d.cursor : d.cursor + 2]


def test_fit_cost_model_recovers_linear_parameters():
    def arm(drafted, accepted):
        return {
            "net_predicted_tokens": 100,
            "total_draft_n": drafted,
            "total_draft_accepted": accepted,
            "net_predicted_ms": (100 - accepted) * 40.0 + drafted * 6.0,
        }

    fit = m.fit_cost_model(
        {"arms": {"none": arm(0, 0), "ngram-simple": arm(80, 60), "suffix-v5": arm(90, 70)}}
    )
    assert (fit.base_ms, fit.per_draft_token_ms) == (40.0, 6.0)


def test_ucb_prefers_higher_tok_s_over_higher_acceptance():
    # "heavy" commits more per round but its overhead makes it slower in wall time.
    arms = {"cheap": (3, 0.050), "heavy": (6, 0.200)}
    ucb = m.CostAwareUCB(list(arms), base_tok_s=25.0, c=0.25, seed=3)
    for _ in range(600):
        a = ucb.select()
        ucb.update(a, *arms[a])
    assert ucb.count["cheap"] > 5 * ucb.count["heavy"]
    assert ucb.mean("cheap") > ucb.mean("heavy")


def _table(rows):
    return [
        {a: m.ArmResult(tokens=100, wall_ms=ms) for a, ms in row.items()} for row in rows
    ]


def test_regret_against_oracle_and_best_fixed():
    table = _table([{"no_draft": 4000, "x": 1000}, {"no_draft": 2000, "x": 3000}])
    assert m.best_fixed_arm(table, ["no_draft", "x"]) == "x"
    got = m.regret(table, ["no_draft", "no_draft"], "x")
    assert got["cumulative_regret_vs_oracle_s"] == pytest.approx(3.0)
    assert got["per_step_regret_vs_oracle_s"] == pytest.approx(1.5)
    assert got["cumulative_regret_vs_best_fixed_s"] == pytest.approx(2.0)
    assert m.regret(table, ["x", "no_draft"], "x")[
        "cumulative_regret_vs_best_fixed_s"
    ] == pytest.approx(-1.0)


def test_bandit_is_deterministic_and_charges_switching():
    table = _table([{"no_draft": 4000, "x": 1000, "y": 1100}] * 30)
    arms = ["no_draft", "x", "y"]
    a = m.run_bandit(table, arms, COST, seed=7)
    assert a == m.run_bandit(table, arms, COST, seed=7)
    assert a["best_fixed_arm"] == "x"
    assert a["uplift_vs_best_fixed"] < 0  # exploration is never free
    slow = m.run_bandit(table, arms, COST, seed=7, switch_ms=500)
    assert slow["tok_s"] < a["tok_s"]


def test_mixed_orders_are_seeded_permutations():
    traces = [{"stratum": s} for s in ["coding"] * 3 + ["research_general"] * 5]
    a = m.mixed_orders(traces, 4)
    assert a == m.mixed_orders(traces, 4)
    assert all(sorted(o) == list(range(8)) for o in a.values())
    assert a["coding_then_research"][:3] == [0, 1, 2]
    assert a["interleaved"][:4] == [0, 3, 1, 4]


def test_round_bandit_commits_every_token_deterministically():
    traces = [m.make_trace("t", "coder", CODE, EDITED)] * 2
    a = m.run_round_bandit(traces, COST, seed=2)
    assert a == m.run_round_bandit(traces, COST, seed=2)
    assert a.tokens == 2 * len(m.tokenize(EDITED))


@pytest.mark.parametrize(
    "uplift,speedup,want",
    [
        (0.03, 1.2, "GO"),
        (0.0299, 1.2, "DROP"),
        (0.10, 1.0, "DROP"),
        (-0.05, 1.5, "DROP"),
    ],
)
def test_gate(uplift, speedup, want):
    got = m.gate_verdict(uplift, speedup, "splice_k16")
    assert got["verdict"] == want
    assert got["winning_fixed_drafter"] == "splice_k16"
