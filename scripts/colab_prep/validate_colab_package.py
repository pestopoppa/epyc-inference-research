#!/usr/bin/env python3
"""Offline validator for the Colab packages. Reads files only; never imports torch or touches a GPU."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402
import colab_flashhead_qwen4_cluster_fit as fh  # noqa: E402
import colab_photon_kv_compressor_27b as pk  # noqa: E402
import colab_qsa_softmax_pool_indexer as qsa  # noqa: E402
import colab_selector_fit as sf  # noqa: E402
import colab_tsuki_qwen4_smoke as ts  # noqa: E402
import make_notebooks  # noqa: E402

REQUIRED = ("id", "script", "target", "checkpoint", "export", "local_validation")
S2_RECEIPT = "data/w36-q4k-fix-20261208/QWEN4-FLASHHEAD-OFFLINE-SCREEN-1.json"
S2_SHA256 = "178867010721e3f0b3393761e02bd0f5d87fce6dc302551121ebdd744849af73"
SVD_BASELINE = {"name": "svd_r128_top8192", "rank": 128, "shortlist": 8192, "bytes_per_pos": 50604032,
                "top1": 0.9717, "high_id_top1": 0.9276, "multilingual_top1": 0.9624}


QSA_SCRIPTS = ("colab_qsa_softmax_pool_indexer.py", "colab_latent_rotation_steer_screen.py")   # manifest-validated packages outside make_notebooks.SCRIPTS
PHOTON_RECEIPT = "data/w36-q4k-fix-20261208/INF59-LUX-KV-POOLING-OFFLINE-SCREEN-1.json"
PHOTON_SHA256 = "61e749c1a068cdb23f755dc3e43228b4e72e1fd6b319833f0b48854c56db6539"


def validate_flashhead(m: dict, allow_fp32_c15520: bool = False) -> list[str]:
    errs = []
    try:
        cc.check_target([m["target"]["model_id"]])
        fh.check_cluster_config(m.get("cluster", {}), allow_fp32_c15520)
    except cc.GateError as exc:
        errs.append(str(exc))
    gate, prov = m.get("gate", {}), m.get("provenance", {})
    if not (gate.get("baseline") == SVD_BASELINE and gate.get("min_top1_margin", 0) >= 0.005
            and 0 < gate.get("max_bytes_per_pos", 0) <= 60_000_000 and gate.get("on_fail") == "DROP"
            and gate.get("min_heldout_prompts", 0) >= 20 and gate.get("min_heldout_vectors", 0) >= 1520):
        errs.append("SVD r=128 -> top-8192 comparison gate missing or weakened")
    receipt = HERE.parents[1] / S2_RECEIPT   # absent once the package is uploaded to Drive
    if not (prov.get("path") == S2_RECEIPT and prov.get("sha256") == S2_SHA256
            and prov.get("commit") == "EIR@756478c66"
            and (not receipt.exists() or cc.sha256_file(receipt) == S2_SHA256)):
        errs.append("S2 receipt provenance missing or mismatched")
    if m["export"]["format"] != "flashhead_cluster_npy" or m["export"]["sha256"] is not True:
        errs.append("export must be int8 centroids + index + SHA-256")
    return errs


def validate_selector_fit(m: dict) -> list[str]:
    errs = []
    g, sel, par = m.get("grounding", {}), m.get("selector", {}), m.get("parity_gate", {})
    tgt, lv, ex = m.get("target", {}), m.get("local_validation", {}), m.get("export", {})
    pre, budget = tgt.get("preflight_lattice_check", {}), m.get("budget_g4h", {})
    want = {"receipt_id": "DF2-LAT", "verdict": "GO", "holdout_oracle_headroom_H": 0.274, "lb95": 0.217,
            "tau_B_from": 5.647, "tau_B_to": 7.193}
    if any(g.get(k) != x for k, x in want.items()) or "not realized gain" not in g.get("note", ""):
        errs.append("DF2-LAT grounding missing or altered (oracle potential, not realized gain)")
    if not (sel.get("top_k") == 16 and sel.get("selector_rank") == 256 and sel.get("trunk") == "frozen"
            and sel.get("full_vocab_domino_gru_cotraining") is False
            and set(sel.get("tensors", [])) == {n.removeprefix("model.").removesuffix(".weight")
                                                for n in sf.TENSORS}):
        errs.append("selector must be frozen-trunk top_k=16 rank=256 candidate_selector")
    if not (tgt.get("default") == "qwen4_35b_a3b" and tgt.get("fallback", {}).get("target") == sf.FALLBACK
            and pre.get("required") is True and pre.get("selector_top_k") == 16):
        errs.append("preflight_lattice_check / target selection contract missing")
    if m.get("queue_rank") != "Immediate Queue #2" or tgt.get("legacy_27b_requires_override") is not True:
        errs.append("selector must be Immediate Queue #2 with legacy_27b_requires_override")
    try:   # no-throwaway guard: primary target and drafter are Qwen4
        cc.check_target([tgt.get("model_id", ""), tgt.get("drafter", "").replace(" DFlash2", "-DFlash2")])
    except cc.GateError as exc:
        errs.append(str(exc))
    if not (par.get("required_before_fit") is True and par.get("max_mismatches") == 0
            and par.get("on_fail") == "fail_closed"):
        errs.append("exact offline parity gate (max_mismatches=0) required")
    if not (ex.get("format") == "safetensors" and ex.get("sha256") is True
            and set(ex.get("files", [])) == {"selector.safetensors", "projection_layout.json"}):
        errs.append("export must be safetensors + layout + SHA-256")
    if not (0 < budget.get("min", 0) <= budget.get("max", 0) <= budget.get("ceiling_g4h", 0) <= 12):
        errs.append("budget must be within ceiling_g4h <= 12")
    if not (lv.get("heldout_acceptance_delta_min", 0) >= 0.02 and lv.get("decode_speedup_min", 0) >= 1.05
            and lv.get("prefill_ratio_min", 0) >= 0.98 and lv.get("inside_aa_band") is True
            and {"acceptance_delta", "projection_overhead_ms"} <= set(lv.get("receipt_fields", []))):
        errs.append("local acceptance/decode/prefill/A-A thresholds weakened")
    if not {"lattice_ids", "candidate_vocab_map"} <= set(m.get("checkpoint", {}).get("state", [])):
        errs.append("checkpoint must hold lattice_ids and candidate_vocab_map")
    return errs


def validate_photon_kv(m: dict) -> list[str]:
    errs = []
    g, comp, ex = m.get("grounding", {}), m.get("compressor", {}), m.get("export", {})
    lv, budget = m.get("local_validation", {}), m.get("budget_g4h", {})
    receipt = HERE.parents[1] / PHOTON_RECEIPT   # absent once the package is uploaded to Drive
    if not (g.get("receipt_id") == "INF59-LUX-KV-POOLING-OFFLINE-SCREEN-1" and g.get("verdict") == "GO"
            and g.get("commit") == "EIR@4a4133418" and g.get("path") == PHOTON_RECEIPT
            and g.get("sha256") == PHOTON_SHA256
            and (not receipt.exists() or cc.sha256_file(receipt) == PHOTON_SHA256)):
        errs.append("INF59 GO receipt grounding missing or mismatched")
    try:
        pk.verify_full_attn_layer_scope(m.get("layers", []))
    except cc.GateError as exc:
        errs.append(str(exc))
    if m.get("recurrent_layers_untouched") is not True or m.get("target", {}).get("trunk") != "frozen":
        errs.append("recurrent layers must stay untouched and the trunk frozen")
    if m.get("geometry") != {"n_head": 24, "n_head_kv": 4, "head_dim": 256, "n_rot": 64, "freq_base": 1e7}:
        errs.append("geometry differs from the screened 27B full-attention layers")
    if not (comp.get("rope_center_align_default") is False and comp.get("residual_rank") == 22
            and comp.get("chunk_ratio") == 10):
        errs.append("compressor must be RoPE-free by default, residual_rank=22, chunk_ratio=10")
    if not (0 < budget.get("min", 0) <= budget.get("max", 0) <= budget.get("ceiling_g4h", 0) <= 24):
        errs.append("budget must be within ceiling_g4h <= 24")
    if not (ex.get("format") == "safetensors" and ex.get("sha256") is True
            and ex.get("files") == ["qwen-kv-compressor.safetensors", "compressor_layout.json"]
            and ex.get("post_prefill_per_cell_bias_ref") == "379bf8695"):
        errs.append("export must be safetensors + layout + SHA-256 with per-cell bias ref")
    fields = {"retrieval_60_drop_pp", "budget_matched_control", "budget_matched_control_kld_delta",
              "budget_matched_control_retrieval_delta", "compressed_entries", "compression_ratio"}
    if not (lv.get("require_budget_matched_controls") is True and lv.get("contexts") == list(pk.CONTEXTS)
            and 0 <= lv.get("retrieval_60_max_drop_pp", 99) <= 2.0 and lv.get("decode_speedup_min", 0) >= 1.05
            and fields <= set(lv.get("receipt_fields", []))):
        errs.append("local budget-matched control / retrieval / decode gate weakened")
    if not {"layer_cursor", "chunk_split_hash"} <= set(m.get("checkpoint", {}).get("state", [])):
        errs.append("checkpoint must hold layer_cursor and chunk_split_hash")
    smoke = m.get("smoke_ceiling_g4h", 0)
    if not (m.get("mode_default") == "smoke" and 0 < smoke <= 2.0 and pk.parse_args([]).mode == "smoke"
            and m.get("smoke_steps") == 20 and m.get("smoke_interrupt_at") == 10):
        errs.append("PHOTON must default to a 20-step (interrupt at 10) smoke <= 2.0 G4-h")
    if not (m.get("queue_rank") == "Smoke 1-2h / HOLD Full (Qwen4-27B)"
            and "Qwen4-27B" in m.get("full_hold_reason", "")):
        errs.append("full-run hold for Qwen4-27B not recorded")
    return errs


def validate_qsa_softmax_pool(m: dict) -> list[str]:
    errs = []
    comp, ex, lv = m.get("pooler", {}), m.get("export", {}), m.get("local_validation", {})
    try:
        qsa.check_non_goals(m)
        qsa.verify_qsa_layer_scope(m.get("layers", []))
    except (cc.GateError, KeyError, TypeError) as exc:
        errs.append(str(exc))
    if m.get("gdn_layers_untouched") is not True:
        errs.append("GDN layers must stay untouched")
    if not (comp.get("probe_init") == "zeros (exact 4x mean-pool at step 0)" and comp.get("residual_init") == "zeros"):
        errs.append("probe/residual must be zero-init (exact 4x mean-pool at step 0)")
    if not (ex.get("format") == "safetensors" and ex.get("sha256") is True
            and ex.get("files") == [qsa.EXPORT_NAME]):
        errs.append("export must be qwen4-qsa-softmax-pool.safetensors + SHA-256")
    if not (lv.get("contexts") == [32768, 65536] and 0 <= lv.get("max_topk_recall_drop", 99) <= 0.02
            and 0 <= lv.get("max_mk_retrieval_drop", 99) <= 0.02
            and lv.get("require_mean_pool_baseline") is True
            and set(lv.get("key_quant_dtypes_reported", [])) == {"FP16", "Q8_0"}):
        errs.append("local recall/MK/baseline/quant gate weakened")
    if not {"layer_cursor", "capture_hash"} <= set(m.get("checkpoint", {}).get("state", [])):
        errs.append("checkpoint must hold layer_cursor and capture_hash")
    if not (m.get("mode_default") == "smoke" and 0 < m.get("smoke_ceiling_g4h", 0) <= qsa.SMOKE_CEILING_G4H
            and qsa.parse_args([]).mode == "smoke" and m.get("smoke_steps") == 20
            and m.get("smoke_interrupt_at") == 10):
        errs.append("QSA pool must default to a 20-step (interrupt at 10) smoke")
    return errs


def validate_latent_steer(m: dict) -> list[str]:
    errs = []
    import latent_steer_core as lsc
    if not (0 < m.get("budget_g4h", {}).get("ceiling_g4h", 99) <= 1.5):
        errs.append("latent steer budget ceiling must be <= 1.5 G4-h")
    if m.get("soft_prefix") is not False or m.get("llama_batch_embd", False) is not False:
        errs.append("soft_prefix / llama_batch_embd must be forbidden")
    if set(m.get("arms", [])) != set(lsc.ARMS) or len(lsc.ARMS) != 8:
        errs.append("all 8 arms required")
    g = m.get("gates", {})
    want = {"instance_vs_t0": 0.15, "instance_vs_l3": 0.10, "text_pass_drop_max": 0.02,
            "text_token_ratio_max": 0.9, "corruption_pass_drop_max": 0.03}
    if any(g.get(k) != v for k, v in want.items()) or g.get("paired_ci_low_positive") is not True \
            or g.get("l5_pass_ci_low_positive_alternative") is not True \
            or "GO_PHASE_0B" not in g.get("verdict", "") or "DROP" not in g.get("verdict", ""):
        errs.append("GO/DROP rules altered")
    try:
        lsc.enforce_phase0a_config({"budget_g4h": m["budget_g4h"]["ceiling_g4h"], "layers": m["layers"], "arms": m["arms"]})
    except (cc.GateError, KeyError, TypeError) as exc:
        errs.append(str(exc))
    return errs


def validate_manifest(m: dict, allow_fp32_c15520: bool = False) -> list[str]:
    if m.get("id") == "COLAB-LATENT-ROTATION-STEER-SCREEN-1":
        return validate_latent_steer(m)
    errs = [f"missing key {k}" for k in REQUIRED if k not in m]
    if errs:
        return errs
    ck, lv = m["checkpoint"], m["local_validation"]
    if not (ck["every_s"] <= cc.CKPT_EVERY_S and ck["session_stop_h"] <= cc.SESSION_STOP_H
            and ck["flush_deadline_h"] <= cc.FLUSH_DEADLINE_H and ck["hard_cap_h"] == 24
            and ck["keep_generations"] >= 2 and ck["resume"] == "fail_closed"
            and set(cc.STATE_KEYS) <= set(ck["state"])):
        errs.append("24h checkpoint/resume contract violated")
    # 32K/64K KV compression is gated at 0.02 nats; drafter packages stay at 0.005
    kld_ceiling = 0.02 if "PHOTON" in m["id"] or "QSA" in m["id"] else 0.005
    if not (0 < lv["kld_max_mean"] <= kld_ceiling and lv["min_abba_cycles"] >= 3
            and {"MI210", "ZEN5"} <= set(lv["devices"])
            and {"decode_tok_s", "prefill_tok_s", "kld_mean"} <= set(lv["receipt_fields"])):
        errs.append("local KLD/ABBA gate incomplete")
    if "TSUKI" in m["id"]:
        try:
            ts.validate_budget(m["budget"]["max_gpu_hours"], range(m["budget"]["min_seeds"]))
            ts.require_loopback(m["proxy"]["host"])
            cc.check_target([m["target"]["model_id"]])
        except (ValueError, KeyError, TypeError, cc.GateError) as exc:
            errs.append(str(exc))
        if (m.get("gates") != ts.RECEIPT_SCHEMA["gates"]
                or m["export"].get("tensor_count") != 80
                or m["export"].get("dtype") != "BF16"
                or m["export"].get("format") != "safetensors"
                or m["export"].get("sha256") is not True
                or m.get("proxy", {}).get("enabled") is not False
                or m["target"].get("overlay_tensor_count") != 80):
            errs.append("Tsuki 80 BF16 dense tensor / G1-G6 / no-proxy contract violated")
    elif "FLASHHEAD" in m["id"]:
        errs += validate_flashhead(m, allow_fp32_c15520)
    elif "PHOTON" in m["id"]:
        errs += validate_photon_kv(m)
    elif "QSA-SOFTMAX-POOL" in m["id"]:
        errs += validate_qsa_softmax_pool(m)
    elif "SELECTOR" in m["id"]:
        errs += validate_selector_fit(m)
    elif m["export"]["format"] != "gguf" or m["export"]["sha256"] is not True:
        errs.append("export must be GGUF + SHA-256")
    if "FT1" in m["id"]:
        try:
            cc.check_target([m["target"]["model_id"], *(d["model_id"] for d in m["drafters"].values())])
        except cc.GateError as exc:
            errs.append(str(exc))
    if "BLOCK16" in m["id"]:
        tgt = m["target"]
        try:
            cc.check_target([tgt.get("model_id", ""), tgt.get("drafter", "")])
        except cc.GateError as exc:
            errs.append(str(exc))
        if m.get("queue_rank") != "Immediate Queue #1" or tgt.get("legacy_27b_requires_override") is not True:
            errs.append("BLOCK16 must be Immediate Queue #1 with legacy_27b_requires_override")
        if (m["export"].get("require_block_size") != 16
                or m["export"].get("metadata", {}).get("dflash.block_size") != 16):
            errs.append("dflash.block_size=16 metadata requirement missing")
        if m["phase1"]["ceiling_g4h"] > 1.0 or m["phase2"]["requires"] != "phase1 GO":
            errs.append("phase gating violated")
    return errs


def validate_script(path: Path) -> list[str]:
    """Static zero-local-GPU check: no top-level ML imports, and main() calls the Colab guard."""
    tree = ast.parse(path.read_text())
    errs = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            if any(n.split(".")[0] in ("torch", "transformers", "vllm") for n in names):
                errs.append(f"{path.name}: top-level ML import")
    main = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
    if main is None or "require_colab" not in ast.unparse(main):
        errs.append(f"{path.name}: main() lacks require_colab guard")
    return errs


def validate_all() -> list[str]:
    errs = []
    paths = sorted((HERE / "manifests").glob("*.manifest.json"))
    want = len(make_notebooks.SCRIPTS) + len(QSA_SCRIPTS)
    if len(paths) != want:
        errs.append(f"expected {want} manifests, found {len(paths)}")
    for p in paths:
        m = json.loads(p.read_text())
        errs += [f"{p.name}: {e}" for e in validate_manifest(m)]
    for s in QSA_SCRIPTS:
        errs += validate_script(HERE / s)
    for s in make_notebooks.SCRIPTS:
        errs += validate_script(HERE / s)
        nb = (HERE / s).with_suffix(".ipynb")
        if not nb.exists() or nb.read_text() != make_notebooks.render(s):
            errs.append(f"{nb.name}: stale or missing (run make_notebooks.py)")
    return errs


if __name__ == "__main__":
    problems = validate_all()
    print("\n".join(problems) or "PASS")
    sys.exit(1 if problems else 0)
