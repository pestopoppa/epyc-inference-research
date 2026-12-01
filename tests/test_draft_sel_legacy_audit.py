"""Unit tests for scripts/audit/draft_sel_legacy_audit.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "audit"))

import draft_sel_legacy_audit as A  # noqa: E402


def _build_synthetic_workspace(tmp_path: Path) -> tuple[Path, Path]:
    research = tmp_path / "research"
    orch = tmp_path / "orch"
    (research / "orchestration").mkdir(parents=True)
    (research / "artifacts" / "serving-recipes").mkdir(parents=True)
    (orch / "orchestration" / "derived").mkdir(parents=True)
    (orch / "src" / "registry").mkdir(parents=True)
    (orch / "scripts" / "autopilot").mkdir(parents=True)

    master = {
        "server_mode": {
            "architect_critic": {
                "model_role": "qwen38_27b_q8_local",
                "shared_with": ["coder_escalation"],
                "acceleration": {"type": "speculative_decoding"},
            },
            "architect_general": {
                "model_role": "qwen38_flash_next_ud_iq4xs_local",
                "draft_model": "/models/mtp.gguf",
                "acceleration": {
                    "type": "speculative_decoding",
                    "spec_type": "draft-mtp",
                    "draft_max": 4,
                },
            },
            "frontdoor": {
                "model_role": "qwen36_35b_a3b_mtp_q8_local",
                "shared_with": ["worker_math"],
                "acceleration": {
                    "type": "speculative_decoding",
                    "spec_type": "draft-mtp",
                    "draft_max": 4,
                },
            },
        },
        "roles": {
            "qwen38_27b_q8_local": {
                "drafters": {
                    "dflash2": {
                        "spec_type": "draft-dflash",
                        "draft_model": "/models/dflash2.gguf",
                        "draft_max": 7,
                    }
                }
            },
            "qwen38_flash_next_ud_iq4xs_local": {
                "acceleration": {"type": "speculative_decoding", "spec_type": "draft-mtp"}
            },
            "qwen36_35b_a3b_mtp_q8_local": {
                "acceleration": {"type": "speculative_decoding"}
            },
            "worker_math": {
                "acceleration": {
                    "type": "speculative_decoding",
                    "k": 8,
                    "draft_role": "draft_qwen25",
                }
            },
            "dflash_qwen36_27b_f16_local": {
                "compatible_targets": ["qwen3.6-27b"],
                "acceleration": {"type": "dflash_pending"},
            },
            "plain_embed": {"acceleration": {"type": "none"}},
        },
    }
    lean = {
        "server_mode": {
            "architect_critic": {
                "model_role": "qwen38_27b_q8_local",
                "shared_with": ["coder_escalation"],
                "acceleration": {
                    "type": "speculative_decoding",
                    "spec_type": "draft-dflash",
                    "draft_max": 7,
                    "drafter_selection": {"drafter": "dflash2"},
                },
            },
            "architect_general": master["server_mode"]["architect_general"],
            "frontdoor": master["server_mode"]["frontdoor"],
        },
        "roles": {
            "coder_escalation": {
                "acceleration": {
                    "type": "none",
                    "drafter_selection": {"drafter": "dflash2", "inherited_by": "coder_escalation"},
                }
            },
            "worker_math": master["roles"]["worker_math"],
        },
    }
    topo = {
        "drafter_selection": {"architect_critic": "dflash2"},
        "numa_config": {
            "architect_general": {"spec_overrides": {"draft_max": 4, "p_split": 0}}
        },
    }
    priors = {"roles": {"architect_critic": {"requirements": {}, "runtime": {"flags": {}}}}}

    (research / "orchestration" / "model_registry.yaml").write_text(
        yaml.safe_dump(master), encoding="utf-8"
    )
    (orch / "orchestration" / "model_registry.yaml").write_text(
        yaml.safe_dump(lean), encoding="utf-8"
    )
    (orch / "orchestration" / "stack_topology.yaml").write_text(
        yaml.safe_dump(topo), encoding="utf-8"
    )
    (orch / "orchestration" / "derived" / "stack_priors.yaml").write_text(
        yaml.safe_dump(priors), encoding="utf-8"
    )
    (
        research / "artifacts" / "serving-recipes" / "qwen3.8-27b-q8-gpu-mtp.json"
    ).write_text(
        json.dumps({"spec_decode": {"type": "draft-mtp", "draft_n_max": 4}}),
        encoding="utf-8",
    )

    (orch / "src" / "registry" / "drafter_selection.py").write_text(
        "DRAFTER_FIELDS = ('spec_type', 'draft_model')\n", encoding="utf-8"
    )
    (orch / "scripts" / "autopilot" / "config_applicator.py").write_text(
        "path = 'server_mode.architect_critic.acceleration.draft_p_split'\n",
        encoding="utf-8",
    )
    return research, orch


def test_synthetic_audit_classifies_all_categories(tmp_path: Path):
    research, orch = _build_synthetic_workspace(tmp_path)
    out = A.run_audit(research_root=research, orch_root=orch)

    srv = out["server_and_alias_roles"]
    cat = out["catalogue_roles"]

    assert srv["architect_critic"]["classification"] == "clean"
    assert srv["coder_escalation"]["classification"] == "clean"
    assert srv["architect_general"]["classification"] == "dual_defined_conflict"
    assert srv["frontdoor"]["classification"] == "legacy_field_present"
    assert srv["worker_math"]["classification"] == "dual_defined_conflict"

    assert cat["dflash_qwen36_27b_f16_local"]["classification"] == "legacy_field_present"
    assert cat["plain_embed"]["classification"] == "clean"

    readers = out["code_readers"]
    assert readers["by_category"]["canonical_drafter_selection"] == 1
    assert readers["by_category"]["orphan_reader"] == 1
    assert out["summary"]["done_when_met"] is False
    assert set(out["summary"]["active_servers_emitting_legacy_drafter_warning"]) == {
        "architect_general",
        "frontdoor",
    }
    assert len(out["migration_plan"]) >= 3


def test_sanitize_no_tmp_paths_rejects_tmp():
    with pytest.raises(ValueError, match="/tmp/"):
        A.sanitize_no_tmp_paths({"x": "/tmp/bad"})


def test_real_audit_and_receipt_integrity():
    if not (
        Path(A.DEFAULT_RESEARCH_ROOT).exists() and Path(A.DEFAULT_ORCH_ROOT).exists()
    ):
        pytest.skip("real repos absent")
    out = A.run_audit()
    assert out["read_only_audit"] is True
    assert out["inference_executed"] is False
    assert out["gpu_touched"] is False
    assert out["summary"]["total_roles_audited"] > 20
    assert out["code_readers"]["total_reader_files"] >= 10
    assert "/tmp/" not in json.dumps(out)
    receipt = Path(A.DEFAULT_OUT)
    if receipt.exists():
        assert "/tmp/" not in receipt.read_text(encoding="utf-8")
