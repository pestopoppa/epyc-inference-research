"""Unit tests for scripts/benchmark/np_ctx_depth_matrix.py (no server, no compute)."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("ndm", HERE.parent / "scripts/benchmark/np_ctx_depth_matrix.py")
ndm = importlib.util.module_from_spec(SPEC)
sys.modules["ndm"] = ndm
SPEC.loader.exec_module(ndm)
ROW_SOURCE = HERE.parent / "scripts/benchmark/np_ctx_depth_matrix_row.py"

SERVER = {"id": "t", "device": "gpu", "argv_file": "", "n_ctx_train": 262144, "kv_bytes_per_token": 1024 * 1024,
          "non_kv_gib": 10.0, "capacity_gib": 110.0, "arms": {"INCUMBENT": {"store": "/s/a"}},
          "kv_mode_by_np": {"8": {"mode": "unified", "evidence": "e8"}, "default": {"mode": "split", "evidence": "d"}},
          "prefill_tok_s_prior": 1000, "decode_tok_s_prior": 50}


def test_capacity_skip_and_c_scaling():
    sp = ndm.plan_server(SERVER, ["1k", "64k", "100k"], [1, 8], 64, 256)
    # 1 MiB/token: np1 x 100k ~ 100 GiB > budget 100 GiB? per_slot 102720 tok -> 100.3 GiB -> skipped
    by = {(c["np"], c["depth"]): c["status"] for c in sp["cells"]}
    assert by[(1, "1k")] == "PLANNED" and by[(1, "64k")] == "PLANNED"
    assert by[(1, "100k")] == "SKIPPED_CAPACITY"
    assert by[(8, "64k")] == "SKIPPED_CAPACITY"
    l1 = next(L for L in sp["launches"] if L["np"] == 1)
    assert l1["c"] % 256 == 0 and l1["c"] >= 65536 + 64 + 256
    assert l1["kv_mode"] == "split" and l1["n_ctx_seq"] == l1["c"]


def test_kv_mode_per_np_and_n_ctx_seq():
    s = dict(SERVER, kv_bytes_per_token=1.0)
    sp = ndm.plan_server(s, ["1k", "100k"], [2, 8], 64, 256)
    l2 = next(L for L in sp["launches"] if L["np"] == 2)
    l8 = next(L for L in sp["launches"] if L["np"] == 8)
    assert l2["kv_mode"] == "split" and l2["n_ctx_seq"] == l2["c"] // 2
    assert l8["kv_mode"] == "unified" and l8["n_ctx_seq"] == l8["c"] and l8["n_ctx_seq_over_train"]
    assert l8["max_position"] <= s["n_ctx_train"]


def test_requires_ctx_extension_flagged_not_run():
    s = dict(SERVER, kv_bytes_per_token=1.0, n_ctx_train=32768)
    sp = ndm.plan_server(s, ["1k", "64k"], [1], 64, 256)
    by = {c["depth"]: c["status"] for c in sp["cells"]}
    assert by["64k"] == "REQUIRES_CTX_EXTENSION"
    assert sp["launches"][0]["depths"] == ["1k"]


def test_documents_distinct_and_deterministic(tmp_path):
    for i in range(6):
        (tmp_path / f"f{i}.md").write_text(f"doc {i} " * 500)
    src = [str(p) for p in tmp_path.glob("*.md")]
    a = ndm.build_documents(src, 4, 20000)
    b = ndm.build_documents(list(reversed(src)), 4, 20000)
    assert a == b
    assert len({d[:4096] for d in a}) == 4 and all(len(d) >= 20000 for d in a)
    m = ndm.doc_manifest(a)
    assert len({x["sha256"] for x in m}) == 4


def test_corpus_is_reusable_after_source_files_change(tmp_path):
    for index in range(2):
        (tmp_path / f"doc{index}.md").write_text(f"document {index}\n" * 200)
    config = {"documents": {"sources": [f"{tmp_path}/*.md"], "min_chars": 3000}, "grid": {"nps": [1, 2]}}
    receipt = ndm.prepare_corpus(config)
    (tmp_path / "doc0.md").write_text("new text\n" * 500)
    assert ndm.verify_corpus(receipt, 2, 3000) == receipt["documents"]
    assert ndm.prepare_corpus(config)["manifest"] != receipt["manifest"]
    receipt["documents"][1] += " altered"
    with pytest.raises(ValueError, match="changed documents"):
        ndm.verify_corpus(receipt, 2, 3000)


def _fake(delays=None):
    calls = []

    def req(stream, prompt, n):
        calls.append((stream, len(prompt)))
        prev = max([L for s, L in calls[:-1] if s == stream] or [0])
        return {"timings": {"prompt_n": len(prompt) - prev, "prompt_ms": (len(prompt) - prev) / 2.0,
                            "predicted_n": n, "predicted_ms": n * 10.0, "draft_n": 10, "draft_n_accepted": 4,
                            "cache_n": prev}}
    return req, calls


def test_run_steps_incremental_prefill_and_aggregate():
    req, calls = _fake()
    toks = [list(range(200000)) for _ in range(2)]
    L = {"np": 2, "depths": ["1k", "8k"]}
    rows = ndm.run_steps(req, toks, L, 64, 1e9, {"arm": "A", "server": "t"})
    assert [r["depth"] for r in rows] == ["1k", "8k"]
    r8 = rows[1]
    assert all(s["prompt_n"] == 8192 - 1024 for s in r8["streams"])      # only the delta is prefilled
    assert r8["prefill_incremental_tok_s_med"] == pytest.approx(2000.0)
    assert r8["decode_tok_s_per_request_med"] == pytest.approx(100.0)
    assert r8["decode_tok_s_aggregate"] == pytest.approx(200.0)
    assert r8["draft_acceptance"] == pytest.approx(0.4)
    assert all(ndm.verify_row(r) for r in rows)


def test_run_steps_step_cap_stops_deeper():
    req, _ = _fake()
    toks = [list(range(200000))]
    rows = ndm.run_steps(req, toks, {"np": 1, "depths": ["1k", "8k", "32k"]}, 8, -1.0, {"arm": "A"})
    assert rows[0]["status"] == "MEASURED"
    assert [r["status"] for r in rows[1:]] == ["STOPPED_STEP_CAP", "STOPPED_STEP_CAP"]


def test_export_catalog_shape_and_hash_check():
    req, _ = _fake()
    rows = []
    for arm in ("INCUMBENT", "C22"):
        rows += ndm.run_steps(req, [list(range(10000))], {"np": 1, "depths": ["1k"]}, 8, 1e9,
                              {"arm": arm, "server": "t", "kv_mode": "split", "c": 2048, "n_ctx_seq": 2048})
    rec = ndm.export_catalog(rows, "x", "T", "H", "src", ["INCUMBENT", "C22"])
    assert rec["matrix_columns"][:2] == ["context depth", "np"] and len(rec["matrix_columns"]) == 8
    assert rec["matrix"][0][:2] == ["1k", "1"] and rec["matrix"][0][2] != ""
    assert {s["arm"] for s in rec["study"]} == {"INCUMBENT", "C22"}
    bad = dict(rows[0], decode_tok_s_aggregate=1.0)
    with pytest.raises(SystemExit):
        ndm.export_catalog([bad], "x", "T", "H", "src", ["INCUMBENT"])


def test_launch_argv_rewrites(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps(["@@BIN@@", "-m", "m.gguf", "-np", "4", "-c", "999", "--kv-unified", "--port", "1",
                             "--slot-save-path", "/x"]))
    s = dict(SERVER, argv_file=str(p))
    a = ndm.launch_argv(s, {"np": 8, "c": 1024, "kv_mode": "split"}, "/store/bin", 5555)
    assert a[0] == "/store/bin/llama-server"
    assert a[a.index("-np") + 1] == "8" and a[a.index("-c") + 1] == "1024" and a[a.index("--port") + 1] == "5555"
    assert "--no-kv-unified" in a and "--kv-unified" not in a and "--slot-save-path" not in a


def test_block_order_balances_first_position():
    arms = ["INCUMBENT", "INCUMBENT2", "C21", "C22"]
    firsts = [ndm.block_order(arms, b)[0] for b in range(8)]
    assert set(firsts) == set(arms) and all(sorted(ndm.block_order(arms, b)) == sorted(arms) for b in range(8))


def test_resolve_paired_ci_and_aa_guard():
    rows = []
    for b in range(6):
        for arm, v in (("INCUMBENT", 100.0), ("INCUMBENT2", 100.0 + (0.5 if b % 2 else -0.5)), ("C22", 96.0 + (b % 2) * 0.4)):
            rows.append({"kind": "repeat", "np": 4, "depth": "1k", "status": "MEASURED", "block": b, "arm": arm,
                         "decode_tok_s_aggregate": v})
    r = ndm.resolve(rows, 4, "1k", "decode_tok_s_aggregate", "INCUMBENT", "INCUMBENT2", 5, 0.02)
    assert r["blocks"] == 6 and r["aa_ok"]
    assert r["arms"]["C22"]["ci95"][1] < 1.0 and r["futility_look"]["C22"] == "decided"


def test_short_decode_and_partial_concurrency_are_not_measured():
    tokenized = [list(range(11000)) for _ in range(2)]
    launch = {"np": 2, "depths": ["1k", "8k"]}
    req, _ = _fake()
    rows = ndm.run_steps(req, tokenized, launch, 800, 1000, {}, min_decode_s=75)
    assert [r["status"] for r in rows] == ["SHORT_DECODE", "STOPPED_AFTER_UNSCORED"]

    def request(stream, prompt, n):
        if stream:
            raise ValueError("failed slot")
        return {"timings": {"prompt_n": len(prompt), "prompt_ms": 100.0, "predicted_n": n,
                            "predicted_ms": 80000.0}}

    rows = ndm.run_steps(request, tokenized, launch, 800, 1000, {}, min_decode_s=75)
    assert [r["status"] for r in rows] == ["ERRORS", "STOPPED_AFTER_UNSCORED"]
    assert rows[0]["request_ok_fraction"] == 0.5


def test_resume_requires_incremental_prefix_and_writes_incrementally():
    tokenized = [list(range(11000))]
    launch = {"np": 1, "depths": ["8k"]}
    req, _ = _fake()
    written = []
    ndm.run_steps(req, tokenized, launch, 8000, 1000, {}, record=written.append, start_after="1k")
    assert [r["status"] for r in written] == ["ERRORS"]
    req, _ = _fake()
    req(0, tokenized[0][:1024], 1)
    written.clear()
    ndm.run_steps(req, tokenized, launch, 8000, 1000, {}, record=written.append, start_after="1k", min_decode_s=75)
    assert [r["status"] for r in written] == ["MEASURED"]


def test_slot_timeout_after_grant_ends_leaves_the_cell_open_for_resume():
    granted = True
    recorded = []

    def grant():
        if not granted:
            raise ndm.WindowClosed()

    def request(_stream, _prompt, _count):
        nonlocal granted
        granted = False
        raise TimeoutError("grant-limited slot request expired")

    with pytest.raises(ndm.WindowClosed):
        ndm.run_steps(request, [list(range(1024))], {"np": 1, "depths": ["1k"]}, 64, 1000, {},
                      record=recorded.append, before_step=grant)
    assert recorded == []


def test_capture_refuses_tampering_rebinding_and_duplicate_cells(tmp_path):
    path = tmp_path / "capture.jsonl"
    row = ndm.seal({"run_sha256": "study", "arm": "C22", "np": 4, "depth": "32k", "status": "MEASURED"})
    rows = []
    ndm.append_cell(path, rows, row)
    assert ndm.capture_rows(path, "study") == [row]
    with pytest.raises(ValueError, match="different study"):
        ndm.capture_rows(path, "new study")
    with pytest.raises(ValueError, match="duplicate"):
        ndm.append_cell(path, rows, row)
    path.write_text(path.read_text().replace("MEASURED", "CHANGED"))
    with pytest.raises(ValueError, match="tampered"):
        ndm.capture_rows(path, "study")


def test_runtime_grant_requires_matching_port_affinity_and_gpu_token():
    env = {"FILLER_ID": "matrix", "FILLER_DEADLINE": str(int(ndm.time.time()) + 300),
           "FILLER_PORTS": "1234", "FILLER_CPUS": "88-95", "FILLER_THREADS": "8",
           "FILLER_STOPFILE": "/tmp/row-owned-stop", "FILLER_NEEDGPU": "1"}
    assert ndm.grant_contract("gpu", 1234, env, set(range(88, 96)))["threads"] == 8
    with pytest.raises(ValueError, match="port"):
        ndm.grant_contract("gpu", 2234, env, set(range(88, 96)))
    with pytest.raises(ValueError, match="affinity"):
        ndm.grant_contract("gpu", 1234, env, {88})
    with pytest.raises(ValueError, match="GPU token"):
        ndm.grant_contract("gpu", 1234, dict(env, FILLER_NEEDGPU="0"), set(range(88, 96)))


def test_runtime_retains_smt_booking_and_requires_exact_serving_subset():
    env = {"FILLER_ID": "matrix", "FILLER_DEADLINE": str(int(ndm.time.time()) + 300),
           "FILLER_PORTS": "1234", "FILLER_CPUS": "0-191", "FILLER_THREADS": "96",
           "FILLER_STOPFILE": "/tmp/row-owned-stop"}
    grant = ndm.grant_contract("cpu", 1234, env, set(range(96)), serving_cpus="0-95")
    assert grant["booked_cpus"] == list(range(192))
    assert grant["cpus"] == list(range(96))
    with pytest.raises(ValueError, match="within grant"):
        ndm.grant_contract("cpu", 1234, dict(env, FILLER_CPUS="24-191"), set(range(96)), serving_cpus="0-95")
    with pytest.raises(ValueError, match="differs|serving CPUs"):
        ndm.grant_contract("cpu", 1234, env, set(range(192)), serving_cpus="0-95")


def test_resolution_only_stops_on_registered_aa_futility(tmp_path):
    protocol = {"arms": dict.fromkeys(("INCUMBENT", "INCUMBENT2", "C21", "C22")),
                "repeat_cells": [{"np": 4, "depth": "1k", "look": 5, "aa_max": 0.02}]}
    rows = [{"kind": "repeat", "np": 4, "depth": "1k", "status": "MEASURED", "block": b,
             "arm": arm, "decode_tok_s_aggregate": 103.0 if arm == "INCUMBENT2" else 100.0}
            for b in range(5) for arm in protocol["arms"]]
    assert not ndm.early_aa_futility(protocol, rows, 4, "1k", 4)
    assert not ndm.early_aa_futility(protocol, rows[:-1], 4, "1k", 5)
    assert ndm.early_aa_futility(protocol, rows, 4, "1k", 5)


def test_model_content_pins_reject_size_and_mtime_preserving_replacement(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"abc")
    draft = tmp_path / "draft.gguf"
    draft.write_bytes(b"draft")
    template = tmp_path / "chat.jinja"
    template.write_bytes(b"template")
    vocab = tmp_path / "vocab.txt"
    vocab.write_bytes(b"vocab")
    argv = tmp_path / "argv.json"
    argv.write_text(json.dumps(["@@BIN@@", "-m", str(model), "-md", str(draft), "--chat-template-file", str(template)]))
    server = dict(SERVER, argv_file=str(argv), arms={"C22": {"store": "/s/a", "env": {"LLAMA_MTP_DRAFT_VOCAB": str(vocab)}}})
    config = tmp_path / "config.json"
    config.write_text(json.dumps(server))
    pins = ndm.prepare_model_pins(config, server)
    inputs = ndm.verify_model_pins(pins, config, server)["C22"]
    assert {Path(item["path"]).name: item["sha256"] for item in inputs} == {
        path.name: ndm.sha256(path) for path in (model, draft, template, vocab)}
    prior = model.stat()
    model.write_bytes(b"def")
    os.utime(model, ns=(prior.st_atime_ns, prior.st_mtime_ns))
    assert model.stat().st_mtime_ns == prior.st_mtime_ns and model.stat().st_size == prior.st_size
    with pytest.raises(ValueError, match="cached model-input custody changed"):
        ndm.verify_model_pins(pins, config, server)


def test_host_preflight_is_pinned_to_the_current_boot_and_changes_study_identity(tmp_path):
    receipt = tmp_path / "health.json"
    boot = tmp_path / "boot-id"
    boot.write_text("before-reset\n")
    receipt.write_text(json.dumps({"boot_id": "before-reset", "preflight": "PASS"}))
    old_sha = ndm.sha256(receipt)
    first = ndm.host_identity(receipt, old_sha, boot)
    boot.write_text("after-reset\n")
    with pytest.raises(ValueError, match="different boot"):
        ndm.host_identity(receipt, old_sha, boot)
    receipt.write_text(json.dumps({"boot_id": "after-reset", "preflight": "PASS"}))
    with pytest.raises(ValueError, match="digest"):
        ndm.host_identity(receipt, old_sha, boot)
    second = ndm.host_identity(receipt, ndm.sha256(receipt), boot)
    assert first != second
    old_study = ndm.hashlib.sha256(ndm.canon({"host": first}).encode()).hexdigest()
    new_study = ndm.hashlib.sha256(ndm.canon({"host": second}).encode()).hexdigest()
    row = ndm.seal({"run_sha256": old_study, "arm": "C22", "np": 1, "depth": "1k", "status": "MEASURED"})
    capture = tmp_path / "old-capture.jsonl"
    ndm.append_cell(capture, [], row)
    with pytest.raises(ValueError, match="different study"):
        ndm.capture_rows(capture, new_study)
    assert ndm.capture_rows(tmp_path / "new-capture.jsonl", new_study) == []


def test_matrix_separates_terminal_futility_from_complete_grid():
    expect = {("grid", "C22", 1, "1k", None)}
    absent = ndm.capture_result("study", expect, [], SERVER, smoke=False, stopped_aa=False)
    assert (absent["terminal"], absent["complete"], absent["verdict"]) == (True, False, "INCOMPLETE_MATRIX")
    futility = ndm.capture_result("study", expect, [], SERVER, smoke=False, stopped_aa=True)
    assert (futility["terminal"], futility["complete"], futility["verdict"]) == (True, False, "FUTILITY_HARNESS_AA")
    row = {"kind": "grid", "arm": "C22", "np": 1, "depth": "1k", "status": "MEASURED"}
    complete = ndm.capture_result("study", expect, [row], SERVER, smoke=False, stopped_aa=False)
    assert complete["complete"] and complete["verdict"] == "MATRIX_CAPTURED"
    refused = ndm.capture_result("study", expect, [dict(row, status="SHORT_DECODE")], SERVER, smoke=False, stopped_aa=False)
    assert not refused["complete"] and not refused["missing"] and refused["measured"] == 0
    assert refused["refused"] == [{"cell": ["grid", "C22", 1, "1k", None], "status": "SHORT_DECODE"}]


def test_split_resolution_and_grids_cover_each_signed_cell_once():
    config = ndm.load_config(HERE.parent / "configs/np_ctx_depth_matrix/c22_matrix.json")
    grid = config["grid"]
    counts = {}
    resolution_count = 0
    for server in config["servers"]:
        n_predict = ndm.server_n_predict(server, grid["n_predict"])
        plan = ndm.plan_server(server, grid["depths"], grid["nps"], n_predict, grid["margin"])
        recipes = list(ndm.launch_recipes(server, plan, n_predict, grid["margin"], grid_only=True))
        assert {launch["np"] for arm, launch, _, _, _ in recipes if arm == "C22"} == {1, 2, 4, 8}
        for arm, launch, _, kind, _ in recipes:
            assert kind == "grid"
            counts[arm] = counts.get(arm, 0) + len(launch["depths"])
        repeats = list(ndm.launch_recipes(server, plan, n_predict, grid["margin"], repeats_only=True))
        if repeats:
            assert server["id"] == "a3b_gpu"
            assert {length for _, _, length, _, _ in repeats} == {4096}
            resolution_count += len(repeats)
    assert counts == {"INCUMBENT": 99, "C21": 99, "C22": 99, "INCUMBENT2": 25}
    assert resolution_count == 40 and sum(counts.values()) + resolution_count == 362


def test_rowflow_stage_seals_recipe_and_distinguishes_completion_from_smoke(tmp_path):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture model")
    inputs = tmp_path / "input-pins.json"
    health = tmp_path / "host-health.json"
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    health.write_text(json.dumps({"boot_id": boot, "preflight": "PASS"}))
    docs = tmp_path / "content.md"
    docs.write_text("Example prompt\n" * 10)
    argv = tmp_path / "argv.json"
    argv.write_text(json.dumps(["@@BIN@@", "-m", str(model), "-t", "96"]))
    server = dict(SERVER, id="example", device="cpu", argv_file="argv.json", placement={"cpus": "0-95", "source": "fixture"})
    recipe = tmp_path / "config.json"
    recipe.write_text(json.dumps({"grid": {"depths": ["1k"], "nps": [1], "n_predict": 64, "margin": 256},
                                  "documents": {"sources": [str(docs)], "min_chars": 100}, "servers": [server]}))
    config = ndm.load_config(recipe)
    inputs.write_text(json.dumps(ndm.prepare_model_pins(recipe, config["servers"][0])))
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps(ndm.prepare_corpus(config)))
    engine = tmp_path / "engine.sh"
    engine.touch()
    (tmp_path / "ak_row_harness.py").write_text("def alloc_ports(row, count):\n    return [27500]\n")
    row = tmp_path / "matrix-row"
    subprocess.run([sys.executable, "-I", "-B", str(ROW_SOURCE), "--config", str(recipe), "--server", "example",
                    "--scope", "grid-only", "--input-pins", str(inputs), "--host-health", str(health), "--corpus", str(corpus),
                    "--engine", str(engine), "--owner", "fixture", "--handoff-task", "fixture", "--out", str(row),
                    "--estimate-s", "2400", "--min-window-s", "1800", "--max-window-s", "3600", "--smoke-s", "600"], check=True)
    subprocess.run(["/bin/bash", "-n", str(row / "launch.sh")], check=True)
    subprocess.run(["/usr/bin/sha256sum", "--check", "--status", "SOURCE.sha256"], cwd=row, check=True)
    spec = json.loads((row / "spec.json").read_text())
    assert spec["regions"] == "0-95" and "shape_override" not in spec
    assert json.loads((row / "binding.json").read_text())["serving_cpus"] == "0-95"
    subprocess.run([sys.executable, "-I", "-B", str(row / "job.py"), "--selftest"], check=True)
    job = [sys.executable, "-I", "-B", str(row / "job.py"), "--complete"]
    (row / "out-smoke").mkdir()
    (row / "out-smoke/RESULT.json").write_text('{"terminal": true}')
    assert subprocess.run(job).returncode == 1
    (row / "out").mkdir()
    (row / "out/RESULT.json").write_text('{"terminal": true, "complete": false}')
    assert subprocess.run(job).returncode == 0


def test_production_t96_is_an_exact_serving_mask_not_a_cpu_count():
    config = HERE.parent / "configs/np_ctx_depth_matrix/c22_matrix.json"
    server = next(s for s in ndm.load_config(config)["servers"] if s["id"] == "q38fn_cpu")
    ndm.validate_placement(server, {"cpus": list(range(96))}, False)
    with pytest.raises(ValueError, match="serving placement"):
        ndm.validate_placement(server, {"cpus": list(range(96, 192))}, False)
    ndm.validate_placement(server, {"cpus": list(range(4))}, True)


def _bad_req(n, ms):
    def req(s, prompt, n_predict):
        return {"timings": {"prompt_n": len(prompt), "prompt_ms": 10.0, "predicted_n": n, "predicted_ms": ms,
                            "cache_n": 0}}
    return req


@pytest.mark.parametrize("n,ms,np_n,kw", [
    (1, 0.001, 1, {}),                 # classic 1-token / 1e6 tok/s placeholder (n_predict=1)
    (1, 5.0, 8, {}),                   # predicted_n=1 < n_predict
    (8, 0.001, 8, {}),                 # 1us clamp => 8e6 tok/s
    (8, 10.0, 8, {"max_decode_tok_s": 100.0}),  # 800 tok/s > configured ceiling
])
def test_run_steps_rejects_placeholder_decode(n, ms, np_n, kw):
    rows = ndm.run_steps(_bad_req(n, ms), [list(range(2000))], {"np": 1, "depths": ["1k"]}, np_n, 1e9, {}, **kw)
    r = rows[0]
    assert r["status"] == "ERRORS" and not r["streams"][0]["ok"]
    assert "invalid" in r["streams"][0]["error"]
    assert r["decode_tok_s_per_request_med"] is None and r["decode_tok_s_aggregate"] is None
