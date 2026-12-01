import json
import math
import sqlite3
import struct

import pytest

import sol_score as ss


def _s(x: str) -> bytes:
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, kv: dict, tensors: list):
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(kv))
    for k, v in kv.items():
        out += _s(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + _s(v)
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", v)
    for name, dims, ttype in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<I", ttype) + struct.pack("<Q", 0)
    path.write_bytes(out)
    return path


def test_gap_closed_formula_and_bounds():
    assert ss.gap_closed(tk=2.0, tb=2.0, tsol=1.0)["S"] == pytest.approx(0.5)      # baseline
    assert ss.gap_closed(tk=1.0, tb=2.0, tsol=1.0)["S"] == pytest.approx(1.0)      # at SOL
    assert ss.gap_closed(tk=1.5, tb=2.0, tsol=1.0)["S"] == pytest.approx(1 / 1.5)
    worse = ss.gap_closed(tk=4.0, tb=2.0, tsol=1.0)["S"]
    assert 0 < worse < 0.5                                                         # bounded below by 0


def test_s_monotone_in_candidate_speed():
    vals = [ss.gap_closed(tk, 2.0, 1.0)["S"] for tk in (2.0, 1.8, 1.5, 1.2, 1.0)]
    assert vals == sorted(vals) and all(0 < v <= 1 for v in vals)


@pytest.mark.parametrize("tk,tb,tsol", [(0.9, 2.0, 1.0), (1.0, 0.9, 1.0), (1.0, 1.0, 1.0)])
def test_bound_audit_when_below_bound_or_baseline_at_bound(tk, tb, tsol):
    r = ss.gap_closed(tk, tb, tsol)
    assert r["status"] == ss.BOUND_AUDIT and r["S"] is None


@pytest.mark.parametrize("bad", [(0, 1, 1), (1, -1, 1), (float("nan"), 1, 1), (1, 1, math.inf), (None, 1, 1)])
def test_indeterminate_on_nonsense(bad):
    assert ss.gap_closed(*bad)["status"] == ss.INDETERMINATE


def test_gguf_bytes_and_active_expert_scaling(tmp_path):
    p = write_gguf(tmp_path / "m.gguf",
                   {"x.n_routed_experts": 8, "x.num_experts_per_tok": 2},
                   [("token_embd.weight", (64, 100), 8),            # 1 row: 64/32*34 bytes
                    ("blk.0.attn_q.weight", (64, 64), 8),           # full
                    ("blk.0.ffn_gate_exps.weight", (64, 64, 8), 8)])  # x 2/8
    h = ss.read_gguf_header(p)
    r = ss.active_bytes_per_token(h)
    def q8(n):
        return n // 32 * 34
    assert r["total_bytes"] == q8(6400) + q8(4096) + q8(32768)
    assert r["active_bytes"] == pytest.approx(q8(6400) / 100 + q8(4096) + q8(32768) * 2 / 8)
    assert r["moe_tensors_scaled"] == 1 and r["expert_count"] == 8 and r["expert_used_count"] == 2


def test_dense_model_counts_everything_and_bad_files_refused(tmp_path):
    p = write_gguf(tmp_path / "d.gguf", {}, [("blk.0.w.weight", (64, 64), 1)])
    assert ss.active_bytes_per_token(ss.read_gguf_header(p))["active_bytes"] == 64 * 64 * 2
    junk = tmp_path / "j.gguf"
    junk.write_bytes(b"NOPE" + b"\0" * 64)
    with pytest.raises(ss.GgufError):
        ss.read_gguf_header(junk)
    with pytest.raises(ss.GgufError):
        ss.tensor_bytes((33,), 8)      # not a multiple of the block
    with pytest.raises(ss.GgufError):
        ss.tensor_bytes((32,), 999)


def test_sharded_headers_merge(tmp_path):
    write_gguf(tmp_path / "m-00001-of-00002.gguf", {"x.n_routed_experts": 4}, [("a.weight", (32,), 8)])
    write_gguf(tmp_path / "m-00002-of-00002.gguf", {}, [("b.weight", (32,), 8)])
    h = ss.read_gguf_header_sharded(tmp_path / "m-00001-of-00002.gguf")
    assert [t[0] for t in h["tensors"]] == ["a.weight", "b.weight"] and h["metadata"]["x.n_routed_experts"] == 4


def test_tsol_seconds():
    assert ss.tsol_seconds(260e9, 260.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        ss.tsol_seconds(0, 1)


def test_residency_tags():
    assert ss.residency_tag(ngl=99, device_none=False, vram_bytes=50 << 30) == "GPU-RESIDENT"
    assert ss.residency_tag(ngl=0, device_none=True, vram_bytes=0) == "CPU-RESIDENT"
    assert ss.residency_tag(ngl=0, device_none=True, vram_bytes=60 << 30) == "HYBRID"
    assert ss.residency_tag(ngl=None, device_none=False, vram_bytes=None) == "UNKNOWN"


def test_with_sol_column_is_descriptive_and_non_mutating():
    row = {"id": "k1", "anchor_tok_s": 10.0, "candidate_tok_s": 12.0, "effect_pct": 20.0}
    out = ss.with_sol_column(row, tsol=0.05, residency="CPU-RESIDENT")
    assert "sol_gap_closed" not in row and out["effect_pct"] == 20.0
    col = out["sol_gap_closed"]
    assert col["authority"] == "descriptive_only" and col["promotion_input"] is False
    assert col["S"] == pytest.approx(1 / (1 + (1 / 12 - 0.05) / (1 / 10 - 0.05)))
    assert ss.with_sol_column({"anchor_tok_s": 10.0}, tsol=0.05, residency="x")["sol_gap_closed"]["status"] \
        == ss.INDETERMINATE


def test_spearman_and_ties():
    assert ss.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert ss.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert ss.spearman([1, 1, 1], [1, 2, 3]) is None and ss.spearman([1, 2], [1, 2]) is None
    assert ss.rank([5, 5, 1]) == [2.5, 2.5, 1.0]


def test_retro_over_synthetic_campaign(tmp_path):
    model = write_gguf(tmp_path / "m.gguf", {}, [("blk.0.w.weight", (4096, 4096), 8)])   # ~17.8 MB
    census = tmp_path / "census.json"
    census.write_text(json.dumps({"ceiling_gbps": 1638.0, "cpu": {"ceiling_gbps": {
        "half-48t": 100.0, "quarter-24t": 50.0}}}))
    db_dir = tmp_path / "camp" / "store"
    db_dir.mkdir(parents=True)
    con = sqlite3.connect(db_dir / "experiments.db")
    con.execute("create table experiments (attempt_id, effect_fraction, status, payload)")
    tsol = ss.active_bytes_per_token(ss.read_gguf_header(model))["active_bytes"] / 100e9
    for i, (a, c) in enumerate([(1 / (tsol * 4), 1 / (tsol * 3)), (1 / (tsol * 4), 1 / (tsol * 2)),
                                (1 / (tsol * 4), 1 / (tsol * 1.5)), (1 / (tsol * 4), 1 / (tsol * 0.5))]):
        payload = {"comparison": {"anchor_tok_s": a, "candidate_tok_s": c, "noise_floor_pct": 1.0,
                                  "residency": {"median_vram_bytes": 0}},
                   "research_scope": {"recipe": {"original_serving_arms": {"anchor": {
                       "backend": "cpu", "argv": ["x", "-m", str(model), "-t", "48", "-ngl", "0",
                                                  "--device", "none"]}}}}}
        con.execute("insert into experiments values (?,?,?,?)", (f"a{i}", c / a - 1, "kept", json.dumps(payload)))
    con.execute("insert into experiments values ('x', 0.1, 'measured_null', '{}')")
    con.commit()
    con.close()
    doc = ss.retro(tmp_path, census)
    assert doc["keep_rows"] == 4 and doc["by_device"] == {"cpu": 4}      # only status=kept
    assert doc["status_counts"][ss.OK] == 3 and doc["status_counts"][ss.BOUND_AUDIT] == 1
    assert doc["promotion_input"] is False
    assert doc["rank_correlation"]["spearman_S_vs_effect_pct"] == pytest.approx(1.0)
    assert all(r["residency"] == "CPU-RESIDENT" for r in doc["rows"])


def test_missing_model_is_indeterminate_unless_proxy_tagged(tmp_path):
    proxy = write_gguf(tmp_path / "p.gguf", {}, [("w.weight", (4096, 4096), 8)])
    row = {"attempt_id": "a", "effect_fraction": 0.1, "payload": {
        "comparison": {"anchor_tok_s": 10.0, "candidate_tok_s": 11.0},
        "research_scope": {"recipe": {"original_serving_arms": {"anchor": {
            "backend": "cpu", "argv": ["x", "-m", "/nonexistent/old.gguf", "-t", "48", "-ngl", "0"]}}}}}}
    bw = {"cpu-48t": 1.0, "cpu-24t": 1.0, "gpu": 1.0}
    assert ss.score_kept_row(row, bw, {})["sol_gap_closed"]["status"] == ss.INDETERMINATE
    tagged = ss.score_kept_row(row, bw, {}, {"/nonexistent/old.gguf": str(proxy)})
    assert tagged["bytes_source"].startswith("proxy_gguf:")


def test_q1_0_and_q2_0_ggml_block_sizes():
    assert ss.tensor_bytes((128,), 41) == 18   # GGML_TYPE_Q1_0
    assert ss.tensor_bytes((64,), 42) == 18    # GGML_TYPE_Q2_0


def test_kendall_tau_b_and_ties():
    assert ss.kendall_tau_b([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert ss.kendall_tau_b([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert ss.kendall_tau_b([1, 1, 1], [1, 2, 3]) is None
    assert ss.kendall_tau_b([1, 2], [1, 2]) is None
    tau = ss.kendall_tau_b([1.0, 2.0, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0])
    assert tau is not None and 0.8 < tau < 1.0


def test_sample_median_gpu_row_and_dual_device_retro(tmp_path):
    cpu_model = write_gguf(tmp_path / "cpu.gguf", {}, [("blk.0.w.weight", (4096, 4096), 8)])
    gpu_model = write_gguf(tmp_path / "gpu.gguf", {}, [("blk.0.w.weight", (4096, 4096), 8)])
    census = tmp_path / "census.json"
    census.write_text(json.dumps({
        "ceiling_gbps": 1638.0,
        "target_gbps": 1200.0,
        "cpu": {"ceiling_gbps": {"half-48t": 248.8, "quarter-24t": 124.8, "full-host": 539.3}},
    }))
    # Synthetic legacy GPU store with anchor_samples / candidate_samples (loop-memory shape)
    lm_db = tmp_path / "loop_memory" / "experiments.db"
    lm_db.parent.mkdir(parents=True)
    con = sqlite3.connect(lm_db)
    con.execute("create table experiments (attempt_id, effect_fraction, status, payload)")
    gpu_tsol = ss.active_bytes_per_token(ss.read_gguf_header(gpu_model))["active_bytes"] / 1200e9
    for i, (mult_a, mult_c) in enumerate([(4.0, 3.5), (4.0, 3.0), (4.0, 2.2), (4.0, 0.5)]):
        a = 1.0 / (gpu_tsol * mult_a)
        c = 1.0 / (gpu_tsol * mult_c)
        payload = {
            "mechanism_id": f"akm-gpu-{i}",
            "comparison": {
                "surface": "tg128",
                "anchor_samples": [a * 0.99, a, a * 1.01],
                "candidate_samples": [c * 0.99, c, c * 1.01],
                "noise_floor_pct": 1.188,
                "residency": {"peak_vram_bytes": 2 << 30, "peak_kfd_processes": 1, "sclk_max_mhz": 1700},
            },
        }
        con.execute("insert into experiments values (?,?,?,?)",
                    (f"g{i}", c / a - 1.0, "kept", json.dumps(payload)))
    con.commit()
    con.close()

    cpu_tsol = ss.active_bytes_per_token(ss.read_gguf_header(cpu_model))["active_bytes"] / 248.8e9
    extra_rows = [
        {
            "attempt_id": f"c{i}",
            "campaign": "c25-cpu",
            "era": "E22",
            "backend": "cpu",
            "model": str(cpu_model),
            "anchor_tok_s": 1.0 / (cpu_tsol * 4.0),
            "candidate_tok_s": 1.0 / (cpu_tsol * mult_c),
            "noise_floor_pct": 2.483,
            "bandwidth_key": "cpu-48t",
            "bandwidth_gbps": 248.8,
            "residency": "CPU-RESIDENT",
        }
        for i, mult_c in enumerate((3.6, 3.0, 2.0))
    ]
    doc = ss.retro(
        tmp_path / "empty_campaigns",
        census,
        extra_stores=[("loop-memory", lm_db)],
        extra_rows=extra_rows,
        bw_overrides={"gpu": 1200.0},
        model_resolver=lambda _r: (str(gpu_model), "vram_and_run_anchor_gguf"),
    )
    assert doc["by_device"] == {"cpu": 3, "gpu": 4}
    assert doc["by_device_status"]["gpu"] == {ss.OK: 3, ss.BOUND_AUDIT: 1, ss.INDETERMINATE: 0}
    assert doc["by_device_status"]["cpu"] == {ss.OK: 3, ss.BOUND_AUDIT: 0, ss.INDETERMINATE: 0}
    assert doc["by_device_rank_correlation"]["gpu"]["spearman_S_vs_effect_over_noise_floor"] == pytest.approx(1.0)
    assert doc["by_device_rank_correlation"]["gpu"]["kendall_S_vs_effect_over_noise_floor"] == pytest.approx(1.0)
    assert doc["by_device_rank_correlation"]["cpu"]["spearman_S_vs_effect_over_noise_floor"] == pytest.approx(1.0)
    assert doc["by_device_rank_correlation"]["cpu"]["kendall_S_vs_effect_over_noise_floor"] == pytest.approx(1.0)
    gpu_rows = [r for r in doc["rows"] if r["backend"] == "hip"]
    assert all(r["residency"] == "GPU-RESIDENT" for r in gpu_rows)


def test_descriptive_only_guard_never_enters_promotion_paths():
    import ast
    from pathlib import Path

    # 1. Every status emitted by with_sol_column carries descriptive_only & promotion_input=False
    for row, tsol in (
        ({"anchor_tok_s": 10.0, "candidate_tok_s": 12.0, "kept": True}, 0.05),   # OK
        ({"anchor_tok_s": 10.0, "candidate_tok_s": 30.0, "kept": True}, 0.05),   # BOUND-AUDIT
        ({"anchor_tok_s": 10.0, "kept": True}, None),                            # INDETERMINATE
    ):
        before = dict(row)
        out = ss.with_sol_column(row, tsol=tsol, residency="GPU-RESIDENT")
        assert row == before
        assert out["kept"] is True
        col = out["sol_gap_closed"]
        assert col["authority"] == "descriptive_only"
        assert col["promotion_input"] is False

    # 2. Static AST guard: no promotion/gate module imports sol_score or reads sol_gap_closed
    loop_dir = Path(ss.__file__).resolve().parent / "loop"
    for mod_name in ("promotion_evidence.py", "cross_target.py", "surface_fold.py", "gates.py"):
        src = (loop_dir / mod_name).read_text(encoding="utf-8")
        tree = ast.parse(src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.add(node.module)
                imported.update(alias.name for alias in node.names)
        assert "sol_score" not in imported, f"{mod_name} must never import sol_score"
        assert "sol_gap_closed" not in src, f"{mod_name} must never read sol_gap_closed"
