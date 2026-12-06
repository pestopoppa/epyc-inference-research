#!/usr/bin/env python3
"""Inventory HF metadata only; never fetch model weights or adapter tensors."""

import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/c26-campaign-20261206/HARNESS-ADAPTER-ADOPT-ARTIFACT-AUDIT-1.json"
API = "https://huggingface.co"
BUCKET = "harness-hub/harness-adapters-checkpoints"


def fetch(url, limit=5_000_000):
    with urlopen(Request(url, headers={"User-Agent": "artifact-metadata-audit/1"}), timeout=30) as response:
        data = response.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f"Metadata exceeds {limit} bytes: {url}")
        return data, response.headers.get("Link", "")


def listing(repo):
    url = f"{API}/api/models/{repo}/tree/main?recursive=true&limit=1000"
    result = []
    while url:
        data, link = fetch(url)
        result.extend(json.loads(data))
        url = next((part.split(";")[0].strip()[1:-1] for part in link.split(",")
                    if 'rel="next"' in part), None)
    return result


def config(repo, path):
    url = f"{API}/{repo}/resolve/main/{path}"
    return json.loads(fetch(url, 99_999)[0])


def main():
    artifacts = []
    sources = []
    for arm in ("pi", "hermes", "codex"):
        base_repo = f"harness-hub/Inkling-2-Mini-{arm}-adapted"
        for suffix in ("", "-GGUF"):
            repo = base_repo + suffix
            entries = listing(repo)
            sources.append(f"{API}/api/models/{repo}/tree/main?recursive=true&limit=1000")
            for entry in entries:
                path = entry["path"]
                if entry["type"] != "file" or not (path.endswith(".gguf") or path.endswith(".safetensors")):
                    continue
                if path.endswith(".safetensors"):
                    config_path = str(Path(path).parent / "adapter_config.json")
                    cfg = config(base_repo, config_path)
                    kind = "peft_adapter"
                    reason = ("No-go now: evaluator's PEFT BF16 merge requires base weights and disk headroom; "
                              "its 27B estimate alone is 164 GiB, above the reported ~27 GB free; "
                              "Inkling architecture and vLLM variants are not validated by that evaluator.")
                else:
                    cfg = config(base_repo, "adapter_config.json")
                    kind = "lora_gguf" if "lora" in path.lower() else "merged_gguf"
                    reason = ("No-go: evaluator forbids runtime LoRA and export-lora; use the PEFT adapter "
                              "for a BF16 merge after readiness and architecture checks." if kind == "lora_gguf" else
                              "No-go for offline merge: already merged and quantized; the evaluator's "
                              "PEFT BF16 merge path does not consume merged GGUF.")
                digest = entry.get("lfs", {}).get("oid")
                artifacts.append({
                    "repo_id": repo, "path": path, "size_bytes": entry["size"],
                    "size_gib": round(entry["size"] / 1024**3, 6),
                    "sha256": digest, "git_blob_oid": entry.get("oid"),
                    "hash_source": "hf_lfs_sha256" if digest else "git_blob_oid_only",
                    "base_model_id": cfg.get("base_model_name_or_path"),
                    "lora_rank": cfg.get("r"), "lora_alpha": cfg.get("lora_alpha"),
                    "target_modules": cfg.get("target_modules"),
                    "config_source": f"{API}/{base_repo}/blob/main/{config_path if kind == 'peft_adapter' else 'adapter_config.json'}",
                    "artifact_type": kind,
                    "offline_merge_go_nogo": {"verdict": "no-go", "reason": reason},
                })
    bucket_url = f"{API}/api/buckets/{BUCKET}/tree"
    try:
        data, _ = fetch(bucket_url)
        bucket = {"url": bucket_url, "status": "accessible", "response": json.loads(data)}
        raise RuntimeError("Bucket now accessible; implement complete paginated inventory before publishing")
    except HTTPError as exc:
        if exc.code not in (401, 403, 404):
            raise
        bucket = {"repo_id": BUCKET, "url": bucket_url, "http_status": exc.code,
                  "status": "inaccessible_or_not_found", "artifacts": None,
                  "note": "Inventory unknown; HTTP response cannot distinguish private from nonexistent."}
    codex = next(a for a in artifacts if "codex" in a["repo_id"] and a["artifact_type"] == "merged_gguf")
    payload = {
        "task_id": "HARNESS-ADAPTER-ADOPT-ARTIFACT-AUDIT-1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "sources": sources,
        "scope": "All GGUF and safetensors files in the six listed model repositories; metadata only.",
        "artifacts": artifacts, "qwen4_checkpoint_bucket": bucket,
        "codex_q8_size_resolution": {
            "repo_id": codex["repo_id"], "path": codex["path"], "size_bytes": codex["size_bytes"],
            "size_gib": codex["size_gib"],
            "conclusion": "HF metadata confirms approximately 28 decimal GB; the base model card states 26.4B total and 3.4B active parameters, not 276B. File content was not downloaded or validated.",
            "base_card": "https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/README.md",
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {len(artifacts)} artifacts to {OUTPUT}; bucket HTTP {bucket['http_status']}")


if __name__ == "__main__":
    main()
