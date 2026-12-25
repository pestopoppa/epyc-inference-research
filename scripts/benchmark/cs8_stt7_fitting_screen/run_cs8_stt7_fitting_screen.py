#!/usr/bin/env python3
"""Run the English VoxPopuli fitting screen from local predictions only."""

import argparse
import csv
import json
import os
import re
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

DEFAULT_ROOT = Path("/mnt/raid0/llm/tmp/cs8_stt7")
EIR_RELATIVE = Path("scripts/speech/stt_bakeoff/fitting_screen.py")
EIR_MODULE = next(
    (parent / EIR_RELATIVE for parent in Path(__file__).resolve().parents
     if (parent / EIR_RELATIVE).is_file()),
    Path("/workspace/repos/epyc-inference-research") / EIR_RELATIVE,
)
eir = SimpleNamespace(**runpy.run_path(str(EIR_MODULE)))

CONTROL = "openai-whisper-large-v3"
REQUIRED = (
    "nvidia-parakeet-tdt-0.6b-v3",
    "moondream-parakeet-ultra",
    "nvidia-nemotron-3.5-asr-streaming-0.6b",
    CONTROL,
)
BONUS = ("openai-whisper-large-v3-turbo", "nvidia-nemotron-speech-streaming-en-0.6b")
ARMS = REQUIRED + BONUS
FULL_ARMS = (REQUIRED[0], CONTROL, BONUS[0])
PRIMARY = "newwl4_3_panel"
PANEL = (
    "usefulsensors-moonshine-streaming-medium",
    "Qwen-Qwen3-ASR-0.6B",
    "mistralai-Voxtral-Mini-3B-2507",
)
PANELS = {PRIMARY: (PANEL, 1.0), "indep_4_panel": (PANEL + ("kyutai-stt-2.6b-en",), 0.75)}
OFFICIAL = "voxpopuli_test"
CLEANED = "voxpopuli_cleaned_aa_test"
SUBSET_SIZE = 628
FULL_SIZE = 1842
LEADERBOARD = "open_asr_leaderboard"
OPTIMIZATION = "asr-benchmark-optimization"
SCORER = Path("benchmark_fitting/score_voxpopuli_ref_errors.py")
OPT_CLI = Path("src/benchmark_optimization/cli.py")
PINS = {
    LEADERBOARD: "8a1fd3247ede149d1bfa38a9b03b1e5293c9d34f",
    OPTIMIZATION: eir.BENCHMARK_OPTIMIZATION_COMMIT,
}
RECEIPT = "CS-8-STT7-FITTING-SCREEN-RECEIPT.json"
GPU_LIBRARY = r"\blib(?:amdhip|hsa-runtime|hsakmt|amdocl|roc(?:blas|solver|fft|rand|m)|miopen|hip|cuda|cudnn|cublas|nccl|OpenCL|ze_loader|drm_amdgpu)[\w.-]*\.so"
MISSING = object()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n")


def manifest_index(rows, expected_count):
    indexed = {}
    for row in rows:
        key = row.get("audio_filepath")
        if not isinstance(key, str) or not key or key.startswith("sample_"):
            raise ValueError("manifest row lacks a usable audio_filepath")
        if key in indexed:
            raise ValueError("duplicate audio_filepath in manifest")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("pred_text"), str):
            raise TypeError("manifest row lacks text or pred_text")
        indexed[key] = row
    if len(indexed) != expected_count:
        raise ValueError(f"expected {expected_count} clips, found {len(indexed)}")
    return indexed


def join_official_reference(cleaned, official, expected_count=SUBSET_SIZE):
    indexed = manifest_index(cleaned, expected_count)
    missing = indexed.keys() - official.keys()
    if missing:
        raise ValueError(f"official-reference join missing {len(missing)} audio_filepath keys")
    return [{"audio_filepath": key, "text": official[key], "pred_text": indexed[key]["pred_text"]}
            for key in sorted(indexed)]


def adapt_edits(edits, model):
    for index, edit in enumerate(edits, 1):
        verdicts = edit.get("verdict") if isinstance(edit, dict) else None
        verdict = verdicts.get(model, MISSING) if isinstance(verdicts, dict) else MISSING
        eligible = verdict is not None and verdict != "excluded"
        decision = "unparseable"
        if verdict == "ref":
            decision = "accept_ref"
        elif verdict == "consensus":
            decision = "accept_hyp"
        elif not eligible:
            decision = "other"
        yield {"item_id": f"edit-{index}", "eligible": eligible, "decision": decision}


def leaderboard_edits(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    yield None


def max_k10temp(hwmon=Path("/sys/class/hwmon")):
    readings = [
        int(sensor.read_text()) / 1000
        for device in sorted(hwmon.glob("hwmon*"))
        if (device / "name").read_text().strip() == "k10temp"
        for sensor in sorted(device.glob("temp*_input"))
    ]
    if not readings:
        raise ValueError("no k10temp readings found")
    return max(readings)


def checkpoint_thermal():
    temperature = max_k10temp()
    if temperature > 75.0:
        raise ValueError(f"k10temp {temperature:.1f} C exceeds 75.0 C")
    return temperature


def reject_gpu_linkage(text):
    if re.search(GPU_LIBRARY, text, re.IGNORECASE):
        raise ValueError("GPU library linkage detected")


def command_output(argv):
    return subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()


def validate(root):
    if os.environ.get("HIP_VISIBLE_DEVICES") != "-1":
        raise ValueError("HIP_VISIBLE_DEVICES must be -1")
    temperature = checkpoint_thermal()
    reject_gpu_linkage(command_output(["ldd", sys.executable]))
    reject_gpu_linkage(Path("/proc/self/maps").read_text())
    for repo, pin in PINS.items():
        argv = ["git", "-C", str(root / repo)]
        if command_output([*argv, "rev-parse", "HEAD"]) != pin:
            raise ValueError(f"{repo} must be pinned to {pin}")
        if command_output([*argv, "status", "--porcelain", "--untracked-files=all"]):
            raise ValueError(f"{repo} checkout has local changes")
    for repo, entry in ((LEADERBOARD, SCORER), (OPTIMIZATION, OPT_CLI)):
        if not (root / repo / entry).is_file():
            raise ValueError(f"missing scorer entry point {repo / entry}")

    inventory = {OFFICIAL: {}, CLEANED: {}}
    for path in sorted((root / "bucket_preds").rglob("*.jsonl")):
        for split, files in inventory.items():
            suffix = f"_DATASET_hf-audio-open-asr-leaderboard_{split}.jsonl"
            if path.name.startswith("MODEL_") and path.name.endswith(suffix):
                model = path.name.removeprefix("MODEL_").removesuffix(suffix)
                if model in files:
                    raise ValueError(f"duplicate {split} manifest for {model}")
                files[model] = path

    indexes = {}
    for split, size, models in (
        (OFFICIAL, FULL_SIZE, (*FULL_ARMS, *PANELS["indep_4_panel"][0])),
        (CLEANED, SUBSET_SIZE, (*ARMS, *PANELS["indep_4_panel"][0])),
    ):
        missing = set(models) - inventory[split].keys()
        if missing:
            raise ValueError(f"missing {split} manifests: {', '.join(sorted(missing))}")
        indexes[split] = {
            model: manifest_index(read_jsonl(path), size)
            for model, path in inventory[split].items()
        }

    official = {key: row["text"] for key, row in indexes[OFFICIAL][CONTROL].items()}
    cleaned = {key: row["text"] for key, row in indexes[CLEANED][CONTROL].items()}
    for split, references in ((OFFICIAL, official), (CLEANED, cleaned)):
        for model, rows in indexes[split].items():
            if {key: row["text"] for key, row in rows.items()} != references:
                raise ValueError(f"{split} references or clip keys differ for {model}")
    joined = {
        model: join_official_reference(rows.values(), official, SUBSET_SIZE)
        for model, rows in indexes[CLEANED].items()
    }
    return temperature, inventory, indexes, joined


def run_scorer(root, repo, args):
    # Check the libraries actually loaded by each scorer in its own CPU process.
    bootstrap = """
import re
import runpy
import sys
from pathlib import Path

pattern, mode, target = sys.argv[1:4]
sys.argv = [target, *sys.argv[4:]]
if mode == "script":
    sys.path.insert(0, str(Path(target).parent))
    runpy.run_path(target, run_name="__main__")
else:
    runpy.run_module(target, run_name="__main__", alter_sys=True)
if re.search(pattern, Path("/proc/self/maps").read_text(), re.IGNORECASE):
    raise SystemExit("GPU library linkage detected in scorer")
"""
    env = {
        **os.environ,
        "PYTHONPATH": str(root / OPTIMIZATION / "src") if repo == OPTIMIZATION else "",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "USE_TORCH": "0",
        "USE_TF": "0",
        "USE_FLAX": "0",
        "CUDA_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "-1",
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", bootstrap, GPU_LIBRARY, *args],
        cwd=root / repo, env=env, capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise ValueError(f"{repo} failed: {result.stderr.strip() or result.stdout.strip()}")
    if "warning:" in result.stderr.lower():
        raise ValueError(f"{repo}: {result.stderr.strip()}")


def score_artifact(stage, root, artifacts, stem, edits, model):
    path = stage / f"{stem}.jsonl"
    write_jsonl(path, adapt_edits(edits, model))
    with path.open(encoding="utf-8") as source:
        metrics = eir.accept_ref(eir.parse_decisions(source))
    metrics["n_ref"] = metrics["n_accept_ref"]
    metrics["label"] = eir.label_for(metrics["accept_ref"])
    artifacts[stem] = {"path": str(root / "per_item" / path.name), "sha256": eir.sha256_file(path)}
    return metrics


def check_parity(metrics, upstream, context):
    for field in ("n_ref", "n_eligible"):
        if metrics[field] != int(upstream[field]):
            raise ValueError(f"{context}: {field} differs from upstream")


def leaderboard_scores(root, stage, artifacts, raw_hashes):
    output = stage / "leaderboard"
    run_scorer(root, LEADERBOARD, [
        "script", str(root / LEADERBOARD / SCORER),
        "--preds_dir", str(root / "bucket_preds"), "--out_dir", str(output),
    ])
    table = output / "ref_error_agreement_voxpopuli.csv"
    edits_path = output / "edits_voxpopuli.jsonl"
    raw_hashes.update({p.name: eir.sha256_file(p) for p in (table, edits_path)})
    with table.open(newline="", encoding="utf-8") as source:
        rows = {r["model"]: r for r in csv.DictReader(source)}
    edits = list(leaderboard_edits(edits_path))
    scores = {}
    for arm in ARMS:
        model = arm.replace("-", "/", 1)
        row = rows[model]
        metrics = score_artifact(stage, root, artifacts, f"leaderboard_voxpopuli_{arm}", edits, model)
        # Missing decisions are included by EIR even if omitted by upstream.
        if (metrics["n_ref"] != int(row["n_ref"])
                or metrics["n_eligible"] - metrics["n_unparseable"] != int(row["n_eligible"])):
            raise ValueError(f"leaderboard {arm}: parsed counts differ from CSV")
        for field in ("wer_official", "wer_corrected"):
            metrics[field] = float(row[field]) if row[field] else None
        metrics["n_wer_clips"] = int(row["n_wer_clips"])
        scores[arm] = metrics
    return scores


def refdis_scores(root, stage, artifacts, raw_hashes, split, rows, models, count):
    preds = stage / split
    preds.mkdir()
    for model, predictions in rows.items():
        path = preds / f"{model}.jsonl"
        write_jsonl(path, predictions)
        raw_hashes[f"{split}/{path.name}"] = eir.sha256_file(path)
    scores = {}
    for panel, (members, majority) in PANELS.items():
        output = stage / f"out_refdis_{split}_{panel}.json"
        run_scorer(root, OPTIMIZATION, [
            "module", "benchmark_optimization.cli", "ref-disagreement",
            "--preds", str(preds), "--language", "en", "--panel", ",".join(members),
            "--majority", str(majority), "--include-middle", "--min-run-len", "1",
            "--out", str(output),
        ])
        raw_hashes[output.name] = eir.sha256_file(output)
        payload = json.loads(output.read_text(encoding="utf-8"))
        params = {"majority": majority, "min_run_len": 1, "include_middle": True}
        if (
            payload["n_clips"] != count or payload["panel"] != list(members)
            or payload["params"] != params or payload["n_edits"] != len(payload["edits"])
        ):
            raise ValueError(f"unexpected ref-disagreement output for {split}/{panel}")
        arms = {}
        for arm in models:
            stem = f"refdis_{split}_{panel}_{arm}"
            metrics = score_artifact(stage, root, artifacts, stem, payload["edits"], arm)
            check_parity(metrics, payload["accept_ref"].get(arm, {"n_ref": 0, "n_eligible": 0}), stem)
            arms[arm] = metrics
        scores[panel] = {"panel": list(members), "n_clips": count, "params": params,
                         "upstream_count_parity": True, "arms": arms}
    return scores


def protocol():
    return {
        "gates": False,
        "control_arm": CONTROL,
        "languages": {"en": "measured", "it": "unmeasured", "de": "unmeasured", "fr": "unmeasured"},
    }


def decision_rule(leaderboard, subset):
    categories = {
        (True, True): "flagged_both_scorers",
        (True, False): "flagged_leaderboard_only",
        (False, False): "clean_both_scorers",
        (False, True): "flagged_refdis_only",
    }
    summary = {category: [] for category in categories.values()}
    summary["unmeasured"] = []
    for arm in ARMS:
        scores = (leaderboard[arm], subset[PRIMARY]["arms"][arm])
        category = "unmeasured"
        if all(score["n_eligible"] for score in scores):
            flags = tuple(score["label"] == eir.LABEL_UNTRUSTWORTHY for score in scores)
            category = categories[flags]
        summary[category].append(arm)
    return {
        "point_estimate_strictly_greater_than": eir.ACCEPT_REF_THRESHOLD,
        "combined_uses": ["leaderboard", PRIMARY],
        "combined_summary": summary,
        "cs8_stt6_holdout_note": "Use the CS-8.STT6 private holdout to assess flagged arms. "
                                "This public English screen is reporting only.",
    }


def guard_receipt(serialized):
    def check_integer(token):
        if 12 <= len(token.lstrip("-")) <= 19:
            raise ValueError("receipt contains a bare 12–19 digit integer")
        return int(token)

    json.loads(serialized, parse_int=check_integer)
    if len(serialized.encode("utf-8")) >= 150_000:
        raise ValueError("receipt must be under 150 KB")


def run(root, validated):
    initial_temp, inventory, indexes, joined = validated
    full_models = (*FULL_ARMS, *PANELS["indep_4_panel"][0])
    full_rows = {
        model: [row for _, row in sorted(indexes[OFFICIAL][model].items())]
        for model in full_models
    }
    with tempfile.TemporaryDirectory(prefix=".stt7-", dir=root) as work:
        stage = Path(work)
        artifacts = {}
        raw_hashes = {}
        leaderboard = leaderboard_scores(root, stage, artifacts, raw_hashes)
        after_leaderboard = checkpoint_thermal()
        subset = refdis_scores(root, stage, artifacts, raw_hashes, "628", joined, ARMS, SUBSET_SIZE)
        after_subset = checkpoint_thermal()
        full = refdis_scores(root, stage, artifacts, raw_hashes, "1842", full_rows, FULL_ARMS, FULL_SIZE)
        comparison = {}
        for panel in PANELS:
            comparison[panel] = {}
            for arm in FULL_ARMS:
                small, large = (result[panel]["arms"][arm] for result in (subset, full))
                a, b = small["accept_ref"], large["accept_ref"]
                comparison[panel][arm] = {
                    "label_consistent": small["label"] == large["label"] if None not in (a, b) else None,
                    "accept_ref_delta_full_minus_subset": b - a if None not in (a, b) else None,
                }
        overlap = {
            model: sum(row["pred_text"] == indexes[OFFICIAL][model][row["audio_filepath"]]["pred_text"]
                       for row in joined[model])
            for model in full_models
        }
        receipt = {
            "screen": "CS-8.STT7",
            **protocol(),
            "required_arms": REQUIRED,
            "bonus_reference_arms": BONUS,
            "decision_rule": decision_rule(leaderboard, subset),
            "leaderboard": leaderboard,
            "ref_disagreement": {"subset": subset, "full": full},
            "official_reference_join": {"matched": SUBSET_SIZE, "missing": 0, "key": "audio_filepath"},
            "full_split_consistency": {"by_panel": comparison, "identical_overlap_hypotheses": overlap},
            "tools": {
                repo: {"commit": PINS[repo], "entry_point_sha256": eir.sha256_file(root / repo / entry)}
                for repo, entry in ((LEADERBOARD, SCORER), (OPTIMIZATION, OPT_CLI))
            },
            "eir_fitting_screen_sha256": eir.sha256_file(EIR_MODULE),
            "manifest_sha256": {
                path.relative_to(root).as_posix(): eir.sha256_file(path)
                for files in inventory.values() for path in files.values()
            },
            "scorer_input_and_output_sha256": raw_hashes,
            "per_item_artifacts": artifacts,
            "max_k10temp_c": max(initial_temp, after_leaderboard, after_subset, checkpoint_thermal()),
            "hip_visible_devices": "-1",
            "gpu_linkage_count": 0,
        }
        serialized = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        guard_receipt(serialized)
        pending = stage / RECEIPT
        pending.write_text(serialized, encoding="utf-8")
        (root / "per_item").mkdir(exist_ok=True)
        for stem, artifact in artifacts.items():
            (stage / f"{stem}.jsonl").replace(artifact["path"])
        pending.replace(root / RECEIPT)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    root = Path(os.environ.get("CS8_STT7_ROOT", DEFAULT_ROOT)).resolve()
    try:
        validated = validate(root)
        if args.run:
            run(root, validated)
            print(root / RECEIPT)
        else:
            print(f"Dry run passed. k10temp {validated[0]:.1f} C, HIP_VISIBLE_DEVICES=-1, zero GPU linkage.")
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"CS-8.STT7: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
