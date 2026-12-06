"""Offline checks of the published metadata snapshot."""

import json
from pathlib import Path

AUDIT = (Path(__file__).resolve().parents[1] / "data/c26-campaign-20261206"
         / "HARNESS-ADAPTER-ADOPT-ARTIFACT-AUDIT-1.json")


def test_artifact_inventory():
    audit = json.loads(AUDIT.read_text())
    artifacts = audit["artifacts"]
    required = {"repo_id", "path", "size_bytes", "size_gib", "sha256", "hash_source",
                "base_model_id", "lora_rank", "lora_alpha", "target_modules",
                "artifact_type", "offline_merge_go_nogo"}
    assert len(artifacts) == 12
    assert len({(a["repo_id"], a["path"]) for a in artifacts}) == len(artifacts)
    for artifact in artifacts:
        assert required <= artifact.keys()
        assert artifact["size_bytes"] > 0
        assert abs(artifact["size_gib"] - artifact["size_bytes"] / 1024**3) < 0.000001
        assert artifact["base_model_id"] and artifact["lora_rank"] and artifact["lora_alpha"]
        assert artifact["target_modules"]
        assert artifact["hash_source"] == "hf_lfs_sha256"
        assert len(artifact["sha256"]) == 64
        verdict = artifact["offline_merge_go_nogo"]
        assert verdict["verdict"] in {"go", "no-go"} and verdict["reason"]
    assert {a["artifact_type"] for a in artifacts} == {"peft_adapter", "lora_gguf", "merged_gguf"}


def test_codex_resolution_and_bucket_limit():
    audit = json.loads(AUDIT.read_text())
    resolution = audit["codex_q8_size_resolution"]
    match = [a for a in audit["artifacts"] if a["repo_id"] == resolution["repo_id"]
             and a["path"] == resolution["path"]]
    assert len(match) == 1 and match[0]["size_bytes"] == resolution["size_bytes"] == 27_820_099_264
    assert "26.4B" in resolution["conclusion"] and resolution["base_card"]
    bucket = audit["qwen4_checkpoint_bucket"]
    assert bucket["http_status"] == 401 and bucket["artifacts"] is None
