#!/usr/bin/env python3
"""Unit tests for TOC-CMP-14 enable decision generator and CS-4 voice corpus harness."""

from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import wave

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.toc_cmp14_enable_decision import (  # noqa: E402
    COMPACTION_QUALITY_FLAG_SET,
    generate_decision_package,
    main as toc_cmp14_main,
)
from scripts.benchmark.cs4_voice_corpus_harness import (  # noqa: E402
    AWAITING_HUMAN_STATUS,
    CS4CorpusError,
    EXACT_VALUE_CATEGORIES,
    PARALINGUISTIC_CLASSES,
    RECORDED_STATUS,
    REQUIRED_SETS,
    canonical_manifest_sha256,
    generate_cs4_manifest,
    main as cs4_main,
    sha256_text,
    verify_corpus_manifest,
    verify_pcm_sha256,
)

LONG_NUM_RE = re.compile(r"(?<![0-9A-Za-z])\d{12,19}(?![0-9A-Za-z])")


def _make_wav_bytes(pcm_frames: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_frames)
    return buf.getvalue()


def test_toc_cmp14_flag_inventory_and_options() -> None:
    pkg = generate_decision_package()
    assert pkg["schema"] == "epyc.toc_cmp14_enable_decision.v1"
    assert pkg["live_inference_executed"] is False
    assert pkg["gpu_touched"] is False

    inv = pkg["flag_inventory_and_wiring"]
    assert inv["compaction_quality_flag_count"] == 6

    cq_flags = {
        r["name"]: r
        for r in inv["flags"]
        if r["group"] == "compaction_quality_set"
    }
    assert set(cq_flags) == set(COMPACTION_QUALITY_FLAG_SET)

    for name, rec in cq_flags.items():
        assert rec["default_test"] is False, name
        assert rec["default_prod"] is False, name
        assert rec["prod_wave_override"] is None, name
        assert rec["spec_yaml_posture"] == "baseline", name
        assert rec["source_call_site_count"] >= 1, name
        assert rec["test_call_site_count"] >= 1, name

    assert "two_level_condensation" in inv["context_arm_ab_confounders"]
    assert inv["structural_findings"]["all_6_compaction_quality_flags_default_off_test_and_prod"] is True
    assert inv["structural_findings"]["live_runtime_flags_json_disables_session_log"] is True
    assert inv["structural_findings"]["two_level_condensation_conflicts_with_toc_cmp4_context_arm_ab"] is True

    gates = inv["session_summary_gate_lines"]
    assert gates["two_level_condensation_branch"] is not None
    assert gates["compaction_shadow_gate"] is not None
    assert gates["monitor_construction_line"] is not None
    assert gates["reference_miss_audit_line"] is not None

    receipts = pkg["retained_receipts_and_toc_cmp4"]
    assert receipts["toc_cmp4_preregistration"]["present"] is True
    assert all(r["present"] for r in receipts["cf3c_retained_receipts"])

    decision = pkg["operator_decision_package"]
    option_ids = [opt["option_id"] for opt in decision["options"]]
    assert option_ids == ["A", "B", "C", "D"]
    assert decision["recommended_interim"] == "OPTION_A_DEFER_HOLD_OFF"
    assert decision["recommended_target"] == "OPTION_C_COMPACTION_SHADOW_POST_STACK_AND_TOCCMP4"
    assert decision["rejected_option"] == "OPTION_B_LIVE_DESTRUCTIVE_COMPACTION"


def test_toc_cmp14_cli_writes_clean_json(tmp_path: Path) -> None:
    out_file = tmp_path / "toc_cmp14_decision.json"
    rc = toc_cmp14_main(["--out", str(out_file)])
    assert rc == 0
    raw = out_file.read_text(encoding="utf-8")
    assert "/tmp/" not in raw
    assert LONG_NUM_RE.search(raw) is None
    parsed = json.loads(raw)
    assert parsed["task_id"] == "TOC-CMP-14"


def test_cs4_manifest_generation_and_completeness(tmp_path: Path) -> None:
    manifest = generate_cs4_manifest()
    summary = verify_corpus_manifest(manifest)
    assert summary["valid"] is True
    assert set(summary["per_set_counts"]) == set(REQUIRED_SETS)
    assert summary["awaiting_human_recording_count"] == summary["total_items"]
    assert summary["recorded_count"] == 0

    para_items = [i for i in manifest["items"] if i["set_name"] == "paralinguistic"]
    assert len(para_items) == len(PARALINGUISTIC_CLASSES) * 2 * 2
    for item in para_items:
        assert item["requires_human_recording"] is True
        assert item["audio_source_kind"] == "real_human_recording"
        assert item["recording_status"] == AWAITING_HUMAN_STATUS
        assert item["pcm_sha256"] is None

    out_file = tmp_path / "cs4_manifest.json"
    rc = cs4_main(["generate", "--out", str(out_file)])
    assert rc == 0
    raw = out_file.read_text(encoding="utf-8")
    assert "/tmp/" not in raw
    assert LONG_NUM_RE.search(raw) is None
    assert cs4_main(["verify", str(out_file)]) == 0


def test_cs4_pcm_sha256_binds_decoded_samples_and_rejects_mismatch(tmp_path: Path) -> None:
    pcm = (b"\x01\x00\xff\x7f" * 400)  # 800 frames of s16le mono
    expected_sha = hashlib.sha256(pcm).hexdigest()
    wav_bytes = _make_wav_bytes(pcm, sample_rate=16000, channels=1)
    assert hashlib.sha256(wav_bytes).hexdigest() != expected_sha

    res_raw = verify_pcm_sha256(pcm, expected_sha, sample_rate=16000, channels=1)
    res_wav = verify_pcm_sha256(wav_bytes, expected_sha, sample_rate=16000, channels=1)
    assert res_raw.pcm_sha256 == expected_sha
    assert res_wav.pcm_sha256 == expected_sha
    assert res_wav.sample_count == 800
    assert res_wav.duration_s == pytest.approx(0.05)

    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(wav_bytes)
    res_file = verify_pcm_sha256(wav_path, expected_sha, sample_rate=16000, channels=1)
    assert res_file.pcm_sha256 == expected_sha

    with pytest.raises(CS4CorpusError) as exc_bad_hash:
        verify_pcm_sha256(wav_path, "0" * 64)
    assert exc_bad_hash.value.reason == "pcm_sha256_mismatch"

    with pytest.raises(CS4CorpusError) as exc_missing_hash:
        verify_pcm_sha256(wav_path, "not-a-sha256")
    assert exc_missing_hash.value.reason == "invalid_pcm_sha256"

    with pytest.raises(CS4CorpusError) as exc_fmt:
        verify_pcm_sha256(wav_path, expected_sha, sample_rate=48000)
    assert exc_fmt.value.reason == "pcm_format_mismatch"


def test_cs4_rejects_synthetic_tts_in_paralinguistic_set() -> None:
    base = generate_cs4_manifest()
    mutated = copy.deepcopy(base)
    para = next(i for i in mutated["items"] if i["set_name"] == "paralinguistic")
    para["audio_source_kind"] = "synthetic_tts"
    mutated["frozen_manifest_sha256"] = canonical_manifest_sha256(mutated)

    with pytest.raises(CS4CorpusError) as exc:
        verify_corpus_manifest(mutated)
    assert exc.value.reason == "synthetic_tts_in_paralinguistic_set"

    mutated2 = copy.deepcopy(base)
    para2 = next(i for i in mutated2["items"] if i["set_name"] == "paralinguistic")
    para2["is_synthetic"] = True
    mutated2["frozen_manifest_sha256"] = canonical_manifest_sha256(mutated2)
    with pytest.raises(CS4CorpusError) as exc2:
        verify_corpus_manifest(mutated2)
    assert exc2.value.reason == "synthetic_tts_in_paralinguistic_set"

    mutated3 = copy.deepcopy(base)
    para3 = next(i for i in mutated3["items"] if i["set_name"] == "paralinguistic")
    para3["speaker_id"] = "synth-qwentts-en-01"
    mutated3["frozen_manifest_sha256"] = canonical_manifest_sha256(mutated3)
    with pytest.raises(CS4CorpusError) as exc3:
        verify_corpus_manifest(mutated3)
    assert exc3.value.reason == "synthetic_tts_in_paralinguistic_set"


def test_cs4_rejects_selection_confirmation_split_leaks() -> None:
    base = generate_cs4_manifest()

    # 1. Speaker leak across splits
    m_spk = copy.deepcopy(base)
    sel_item = next(i for i in m_spk["items"] if i["split"] == "selection")
    conf_item = next(i for i in m_spk["items"] if i["split"] == "confirmation")
    conf_item["speaker_id"] = sel_item["speaker_id"]
    m_spk["frozen_manifest_sha256"] = canonical_manifest_sha256(m_spk)
    with pytest.raises(CS4CorpusError) as exc_spk:
        verify_corpus_manifest(m_spk)
    assert exc_spk.value.reason == "speaker_split_leak"

    # 2. Dialogue leak across splits
    m_dlg = copy.deepcopy(base)
    sel_mt = next(
        i for i in m_dlg["items"]
        if i["set_name"] == "multi_turn_referent_interruption" and i["split"] == "selection"
    )
    conf_mt = next(
        i for i in m_dlg["items"]
        if i["set_name"] == "multi_turn_referent_interruption" and i["split"] == "confirmation"
    )
    conf_mt["dialogue_id"] = sel_mt["dialogue_id"]
    m_dlg["frozen_manifest_sha256"] = canonical_manifest_sha256(m_dlg)
    with pytest.raises(CS4CorpusError) as exc_dlg:
        verify_corpus_manifest(m_dlg)
    assert exc_dlg.value.reason == "dialogue_split_leak"

    # 3. Prompt text leak across splits
    m_txt = copy.deepcopy(base)
    sel_lang = next(
        i for i in m_txt["items"]
        if i["set_name"] == "language" and i["split"] == "selection"
    )
    conf_lang = next(
        i for i in m_txt["items"]
        if i["set_name"] == "language" and i["split"] == "confirmation"
    )
    conf_lang["prompt_text"] = sel_lang["prompt_text"]
    conf_lang["text_sha256"] = sha256_text(sel_lang["prompt_text"])
    m_txt["frozen_manifest_sha256"] = canonical_manifest_sha256(m_txt)
    with pytest.raises(CS4CorpusError) as exc_txt:
        verify_corpus_manifest(m_txt)
    assert exc_txt.value.reason == "text_split_leak"

    # 4. PCM hash leak across splits
    m_pcm = copy.deepcopy(base)
    shared_pcm_hash = hashlib.sha256(b"\x02\x00" * 160).hexdigest()
    for target in (
        next(i for i in m_pcm["items"] if i["set_name"] == "language" and i["split"] == "selection"),
        next(i for i in m_pcm["items"] if i["set_name"] == "language" and i["split"] == "confirmation"),
    ):
        target["recording_status"] = RECORDED_STATUS
        target["pcm_sha256"] = shared_pcm_hash
        target["sample_count"] = 160
        target["duration_s"] = 0.01
    m_pcm["frozen_manifest_sha256"] = canonical_manifest_sha256(m_pcm)
    with pytest.raises(CS4CorpusError) as exc_pcm:
        verify_corpus_manifest(m_pcm)
    assert exc_pcm.value.reason == "pcm_split_leak"


def test_cs4_rejects_routing_imbalance_exact_value_loss_and_tamper(tmp_path: Path) -> None:
    base = generate_cs4_manifest()

    # Exact-value token missing from reference answer
    m_exact = copy.deepcopy(base)
    ex_item = next(i for i in m_exact["items"] if i["set_name"] == "exact_value_fidelity")
    ex_item["reference_answer_text"] = "No exact value present here."
    m_exact["frozen_manifest_sha256"] = canonical_manifest_sha256(m_exact)
    with pytest.raises(CS4CorpusError) as exc_ex:
        verify_corpus_manifest(m_exact)
    assert exc_ex.value.reason == "exact_value_missing_from_answer"

    # Routing label imbalance
    m_route = copy.deepcopy(base)
    rt_item = next(
        i for i in m_route["items"]
        if i["set_name"] == "routing" and i["split"] == "selection" and i["routing_label"] == "LOCAL"
    )
    rt_item["routing_label"] = "ORCH"
    rt_item["routing_subcategory"] = "factual"
    m_route["frozen_manifest_sha256"] = canonical_manifest_sha256(m_route)
    with pytest.raises(CS4CorpusError) as exc_rt:
        verify_corpus_manifest(m_route)
    assert exc_rt.value.reason == "unbalanced_routing_labels"

    # Frozen manifest hash mismatch + CLI exit code 2
    m_tamper = copy.deepcopy(base)
    m_tamper["items"][0]["prompt_text"] = "Tampered prompt without updating freeze hash."
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(m_tamper), encoding="utf-8")
    assert cs4_main(["verify", str(tampered_path)]) == 2

    # Recorded PCM file under /tmp/ must be refused fail-closed
    pcm = b"\x05\x00\xfb\xff" * 800
    tmp_wav_path = tmp_path / "human_take_tmp.wav"
    tmp_wav_path.write_bytes(_make_wav_bytes(pcm, sample_rate=16000, channels=1))
    m_rec_tmp = copy.deepcopy(base)
    rec_tmp_item = next(
        i for i in m_rec_tmp["items"] if i["set_name"] == "language" and i["split"] == "selection"
    )
    rec_tmp_item["recording_status"] = RECORDED_STATUS
    rec_tmp_item["pcm_sha256"] = hashlib.sha256(pcm).hexdigest()
    rec_tmp_item["sample_count"] = 1600
    rec_tmp_item["duration_s"] = 0.1
    rec_tmp_item["pcm_path"] = str(tmp_wav_path)
    m_rec_tmp["frozen_manifest_sha256"] = canonical_manifest_sha256(m_rec_tmp)
    with pytest.raises(CS4CorpusError) as exc_tmp:
        verify_corpus_manifest(m_rec_tmp, verify_recorded_pcm_files=True)
    assert exc_tmp.value.reason == "ephemeral_tmp_path_forbidden"

    # Recorded PCM file under non-ephemeral path verified against manifest item on disk
    with tempfile.TemporaryDirectory(dir=REPO_ROOT / "tests", prefix="scratch_cs4_") as sdir:
        wav_path = Path(sdir) / "human_take.wav"
        wav_path.write_bytes(_make_wav_bytes(pcm, sample_rate=16000, channels=1))
        m_rec = copy.deepcopy(base)
        rec_item = next(
            i for i in m_rec["items"] if i["set_name"] == "language" and i["split"] == "selection"
        )
        rec_item["recording_status"] = RECORDED_STATUS
        rec_item["pcm_sha256"] = hashlib.sha256(pcm).hexdigest()
        rec_item["sample_count"] = 1600
        rec_item["duration_s"] = 0.1
        rec_item["pcm_path"] = str(wav_path)
        m_rec["frozen_manifest_sha256"] = canonical_manifest_sha256(m_rec)
        summary = verify_corpus_manifest(m_rec, verify_recorded_pcm_files=True)
        assert summary["recorded_count"] == 1
    assert set(EXACT_VALUE_CATEGORIES) == {"number", "proper_noun", "command", "url"}
