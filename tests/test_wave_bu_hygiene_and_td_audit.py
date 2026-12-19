"""Offline tests for scripts/analysis/wave_bu_hygiene_and_td_audit.py."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/analysis/wave_bu_hygiene_and_td_audit.py"
DATA = ROOT / "data/s2-dec19-pack3-20261219"
JSON_PATH = DATA / "WAVE-BU-TD-AND-HYGIENE-AUDIT.json"
MD_PATH = DATA / "WAVE-BU-TD-AND-HYGIENE-AUDIT.md"
PII = re.compile(r"\d{12,19}")

spec = importlib.util.spec_from_file_location("wave_bu_audit", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules["wave_bu_audit"] = mod
spec.loader.exec_module(mod)


def _scan(files):
    return mod.scan_hygiene(files)


# ---------------------------------------------------------------- scanner


def test_real_leak_in_routing_prompt_check():
    r = _scan({"src/routing/router.py": 'def route(prompt):\n    if "gpqa" in prompt:\n        return "architect"\n'})
    assert r["match_count"] == 1
    assert r["matches"][0]["classification"] == mod.LEAK
    assert "wave_bu_patch" in r["matches"][0]


def test_prompt_template_markdown_is_leak():
    r = _scan({"orchestration/prompts/x.md": "Report MMLU and GSM8K scores.\n"})
    assert r["matches"][0]["classification"] == mod.LEAK
    assert r["matches"][0]["terms"] == ["gsm8k", "mmlu"]


def test_prompt_builder_string_constant_is_leak_even_if_markdown_header():
    src = 'PROMPT = """\n## EXAMPLES: Competitive Programming (USACO)\n"""\n'
    r = _scan({"src/prompt_builders/constants.py": src})
    assert r["matches"][0]["classification"] == mod.LEAK


def test_comment_and_docstring_are_legit():
    src = '"""Never route on gpqa names."""\n\n# humaneval is prohibited here\nx = 1\n'
    r = _scan({"src/graph/foo.py": src})
    assert r["match_count"] == 2
    assert {m["classification"] for m in r["matches"]} == {mod.LEGIT}


def test_alias_table_and_guard_are_legit():
    src = '_SUITE_TO_TASK_TYPE = {\n    "mbpp": "code",\n}\nif contaminated("aime"):\n    pass\n'
    r = _scan({"src/routing/policy.py": src})
    assert [m["classification"] for m in r["matches"]] == [mod.LEGIT, mod.LEGIT]


def test_eval_and_guard_modules_are_legit():
    r = _scan({
        "src/security/gaia_egress_guard.py": 'SUITE = "gaia"\n',
        "src/autopilot_core/mutation_guards.py": 'BAD = ("gsm8k",)\n',
    })
    assert all(m["classification"] == mod.LEGIT for m in r["matches"])


@pytest.mark.parametrize("text", ["claimed = 1", "OpenAIMessage()", "disclaimer", "reclaimed_tokens"])
def test_word_boundaries_avoid_false_positives(text):
    assert _scan({"src/api/x.py": text + "\n"})["match_count"] == 0


def test_suffixed_suite_names_still_match():
    r = _scan({"src/api/x.py": 'S = "mmlu_pro"\nT = "gsm8k_00042"\n'})
    assert r["match_count"] == 2


# --------------------------------------------------- call-site classifier


def test_call_site_classifier():
    c = mod.classify_call_site
    assert c("llm_call(p, json_schema=schema)")["disposition"] == "ALREADY_TYPED"
    assert c('re.sub(r"^```(?:json)?", "", content)')["disposition"] == "CONVERT_JSON_SCHEMA"
    assert c("summary, commands = parse_reply(reply.text)")["disposition"] == "CONVERT_NATIVE_GBNF"
    assert c("Answer yes or no?\nreturn True")["disposition"] == "CONVERT_TYPED_DECISION"
    assert c("text = primitives.llm_call(prompt)")["disposition"] == "KEEP_FREEFORM_WITH_REASON"


def test_enclosing_def():
    lines = ["def outer():", "    x = 1", "    def inner():", "        return 2", "    return 3", "y = 4"]
    assert mod.enclosing_def(lines, 4)["function"] == "inner"
    e = mod.enclosing_def(lines, 2)
    assert (e["function"], e["start_line"], e["end_line"]) == ("outer", 1, 5)


# ---------------------------------------------------- schema-retry parser

RETRY_SRC = '''
_MAX_SCHEMA_RETRIES = 2

def f(self, schema, max_retries: int = 1):
    retry_budget = max(0, min(max_retries, _MAX_SCHEMA_RETRIES))
    if repair.status in ("parsed", "repaired"):
        pass
    while not ok and attempts <= retry_budget:
        result = self.llm_primitives.llm_call(p, json_schema=schema)
        ok, err, parsed = _validate_final_answer(result, schema)
'''


def test_schema_retry_parser():
    m = mod.parse_schema_retry(RETRY_SRC)
    assert m["max_schema_retries_const"] == 2
    assert m["retry_loop_lines"] == [8]
    assert m["max_retries_param_defaults"] == [1]
    assert m["effective_default_budget"] == 1
    assert m["max_total_llm_calls_default"] == 2
    assert m["retry_call_kinds"] == ["llm_call"]
    assert m["retry_passes_json_schema"] and m["pre_retry_repair"]
    assert m["validator"] == "_validate_final_answer"


def test_parse_events_summary(tmp_path):
    p = tmp_path / "pe.jsonl"
    rows = [{"site": "a", "status": "parsed", "kind": "k"}, {"site": "a", "status": "failed", "kind": "k"},
            {"site": "a", "status": "repaired", "kind": "k"}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot-json\n")
    s = mod.summarize_parse_events(str(p))
    assert s["events"] == 3 and s["sites"]["a"]["total"] == 3
    assert s["sites"]["a"]["failed_rate"] == pytest.approx(1 / 3)
    assert mod.summarize_parse_events(str(tmp_path / "missing"))["available"] is False


def test_scrub_masks_pii_and_rounds():
    out = mod.scrub({"x": 0.123456789, "s": "id " + "9" * 13 + " ok", "l": [1.0000004]})
    assert out["x"] == 0.123457 and not PII.search(out["s"]) and out["l"] == [1.0]


# ------------------------------------------------------- committed receipt


@pytest.fixture(scope="module")
def receipt():
    return json.loads(JSON_PATH.read_text())


def test_receipt_call_sites_complete(receipt):
    ids = {c["path"] for c in receipt["llm_call_sites"]}
    assert ids == {
        "orchestration/repl_memory/distillation/teachers.py",
        "src/api/routes/openai_compat.py",
        "src/api/routes/chat_pipeline/scout_stage.py",
        "src/api/routes/chat_pipeline/edit_stage.py",
    }
    assert len(receipt["llm_call_sites"]) == 5  # openai_compat has two anchors
    allowed = {"CONVERT_NATIVE_GBNF", "CONVERT_JSON_SCHEMA", "CONVERT_TYPED_DECISION", "KEEP_FREEFORM_WITH_REASON"}
    for c in receipt["llm_call_sites"]:
        assert c["disposition"] in allowed and c["recipe"] and c["enclosing"]["function"]
        assert abs(c["verified_line"] - c["requested_line"]) <= 5
        if c["disposition"] == "KEEP_FREEFORM_WITH_REASON":
            assert c["keep_reason"]


def test_receipt_retry_and_gates(receipt):
    assert {s["path"] for s in receipt["schema_retry_sites"]} == {
        "src/repl_environment/routing.py", "src/repl_environment/combined_ops.py"}
    for s in receipt["schema_retry_sites"]:
        assert s["mechanics"]["retry_loop_lines"] and s["mechanics"]["max_schema_retries_const"] == 2
        assert "total" in s["empirical"]
    assert {g["function"] for g in receipt["decision_gates"]} == {"_should_escalate", "_should_retry"}
    for g in receipt["decision_gates"]:
        k = g["shadow_knowline"]
        assert g["conditions"] and k["guardrails"] and k["question_schema"]["required"]


def test_receipt_hygiene_summary(receipt):
    h = receipt["hygiene_scan"]
    assert h["files_scanned"] > 100
    assert h["match_count"] == len(h["matches"]) == sum(h["by_classification"].values())
    leaks = {(m["file"], m["line"]) for m in h["matches"] if m["classification"] == mod.LEAK}
    assert ("src/classifiers/xmas_routing.py", 53) in leaks
    assert all(m["classification"] == mod.LEGIT for m in h["explicit_checks"]["tier_specs.py"])
    for m in h["matches"]:
        if m["classification"] == mod.LEAK:
            assert m["wave_bu_patch"]


def test_receipt_md_sections_and_no_pii():
    md = MD_PATH.read_text()
    for sec in ("## 1.", "## 2.", "## 3.", "## 4.", "Leaks to remove"):
        assert sec in md
    for blob in (md, JSON_PATH.read_text(), SCRIPT.read_text(), Path(__file__).read_text()):
        assert not PII.search(blob)
