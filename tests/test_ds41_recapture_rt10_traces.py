"""Tests for scripts/ds41_recapture_rt10_traces.py (no model, no inference)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rt10r", REPO / "scripts/ds41_recapture_rt10_traces.py")
rt = importlib.util.module_from_spec(spec)
sys.modules["rt10r"] = rt
spec.loader.exec_module(rt)

ROW = np.dtype([("sample_id", "<u4"), ("pos", "<u4"), ("step", "<u4"),
                ("spec_block", "<u2"), ("phase", "u1"), ("acc", "u1")])


def write_shard(d: Path, domain: str, n_layers: int = 40, top_k: int = 6, per_sample: int = 40, n_dec: int = 8,
                acc: int = 255, seed: int = 0) -> Path:
    shard = d / domain / "shard-00000"
    shard.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    n = 2 * per_sample
    rows = np.zeros(n, ROW)
    for s in range(2):
        sl = slice(s * per_sample, (s + 1) * per_sample)
        rows["sample_id"][sl] = s
        rows["pos"][sl] = np.arange(per_sample)
        rows["phase"][sl] = [0] * (per_sample - n_dec) + [1] * n_dec
        rows["acc"][sl] = [255] * (per_sample - n_dec) + [acc] * n_dec
    ids = rng.integers(0, 384, size=(n, n_layers, top_k)).astype("<i2")
    rows.tofile(shard / "routing_trace.rows.bin")
    ids.tofile(shard / "routing_trace.ids.i16")
    sha = hashlib.sha256((shard / "routing_trace.ids.i16").read_bytes()).hexdigest()
    man = {"schema": "epyc.moe.routing_trace.v1", "arch": "deepseek41", "batch_size": 512,
           "layers": [{"layer": i, "n_experts": 384, "top_k": top_k, "id_dtype": "int16"} for i in range(n_layers)],
           "samples": [{"sample_id": s, "domain": domain, "start_row": s * per_sample, "n_rows": per_sample}
                       for s in range(2)],
           "ids": {"dtype": "int16", "sha256": sha}}
    (shard / "routing_trace.json").write_text(json.dumps(man))
    return shard


def src_manifest(tmp: Path) -> Path:
    p = tmp / "src.json"
    p.write_text(json.dumps({"task_id": "RT-10", "model": "/models/ds41.gguf", "n_layers": 40, "n_experts": 384,
                             "prose_manifest": {"ids": {"sha256": "x"}, "rows_sha256": "y", "layers": []},
                             "code_manifest": {"ids": {"sha256": "x"}, "rows_sha256": "y", "layers": []}}))
    return p


def test_parse_cpulist():
    assert rt.parse_cpulist("0-2,5,48-50\n") == {0, 1, 2, 5, 48, 49, 50}
    assert rt.parse_cpulist("") == set()


def test_busy_llama_pids(tmp_path):
    def mk(pid, argv, cpus):
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(b"\0".join(x.encode() for x in argv) + b"\0")
        (d / "status").write_text(f"Name:\tx\nCpus_allowed_list:\t{cpus}\n")
    mk(10, ["/x/llama-speculative", "-m", "m"], "48-95")
    mk(11, ["/x/llama-server"], "0-27")
    mk(12, ["python3", "llama-foo"], "48-95")
    mk(13, ["/x/llama-bench"], "60")
    (tmp_path / "self").mkdir()
    hits = rt.busy_llama_pids(tmp_path, self_pid=1)
    assert sorted(h["pid"] for h in hits) == [10, 13]
    assert rt.busy_llama_pids(tmp_path, self_pid=10)[0]["pid"] == 13


def test_frozen_violation():
    assert rt.frozen_violation(Path("/mnt/raid0/llm/kernels/production/cpu/bin/llama-moe-trace"))
    assert rt.frozen_violation(Path("/x/llama-v11/bin/llama-moe-trace")) == "v11"
    assert rt.frozen_violation(rt.DEFAULT_BINARY) is None


def test_build_capture_contract(tmp_path):
    c = rt.build_capture("code", Path("/b/llama-moe-trace"), Path("/m.gguf"), Path("/c.txt"), tmp_path / "code")
    assert c["argv"][:6] == ["numactl", "--cpunodebind=2,3", "--interleave=1,2,3", "taskset", "-c", "48-95"]
    assert c["argv"][6] == "/b/llama-moe-trace"
    assert "llama-cli" not in " ".join(c["argv"])
    assert "--kv-unified" not in c["argv"]
    assert "build-s240-exp/bin/llama-moe-trace" in str(rt.DEFAULT_BINARY)
    e = c["env"]
    assert e["HIP_VISIBLE_DEVICES"] == "-1"
    assert e["MOE_TRACE_OUT"] == str(tmp_path / "code") and e["MOE_TRACE_DOMAIN"] == "code"
    assert e["MOE_TRACE_MAX_SAMPLES"] == "2" and e["MOE_TRACE_DECODE_TOKENS"] == "32"
    assert e["MOE_TRACE_SHARD_SAMPLES"] == "0"
    a = c["argv"][6:]
    assert a[a.index("-b") + 1] == a[a.index("-ub") + 1] == "512"
    assert int(a[a.index("-c") + 1]) >= 512 + 32
    assert a[a.index("-ngl") + 1] == "0" and a[a.index("-t") + 1] == "48"


def test_default_corpus_deterministic():
    for dom in rt.DOMAINS:
        t1, u1 = rt.default_corpus(dom)
        t2, u2 = rt.default_corpus(dom)
        assert t1 == t2 and u1 == u2 and len(t1) > 10_000
    assert all(u.endswith(".py") for u in rt.default_corpus("code")[1])


def test_audit_shard_ok_and_null_labels(tmp_path):
    s = write_shard(tmp_path, "prose")
    a = rt.audit_shard(s)
    assert a["rows"] == 80 and a["decode_rows"] == 16 and a["n_layers"] == 40 and a["top_k"] == 6
    assert a["acc_labels"] == "NULL_ALL" and a["decode_null_acc_rows"] == 16
    s2 = write_shard(tmp_path, "code", acc=1)
    assert rt.audit_shard(s2)["acc_labels"] == "LABELLED"


def test_audit_shard_rejects_wrong_layers_and_size(tmp_path):
    with pytest.raises(ValueError, match="39 layers"):
        rt.audit_shard(write_shard(tmp_path / "a", "prose", n_layers=39))
    s = write_shard(tmp_path / "b", "prose")
    with open(s / "routing_trace.ids.i16", "ab") as f:
        f.write(b"\0\0")
    with pytest.raises(ValueError, match="ids.i16"):
        rt.audit_shard(s)


def test_audit_shard_rejects_sha_mismatch(tmp_path):
    s = write_shard(tmp_path, "prose")
    m = json.loads((s / "routing_trace.json").read_text())
    m["ids"]["sha256"] = "0" * 64
    (s / "routing_trace.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="sha256"):
        rt.audit_shard(s)


def test_build_manifest_and_analysis_cmds(tmp_path):
    audits = {d: rt.audit_shard(write_shard(tmp_path, d, seed=i)) for i, d in enumerate(rt.DOMAINS)}
    src = json.loads(src_manifest(tmp_path).read_text())
    m = rt.build_manifest(src, audits)
    assert m["task_id"] == "RT-10R" and m["model"] == "/models/ds41.gguf" and m["n_layers"] == 40
    for d in rt.DOMAINS:
        assert m[f"{d}_manifest"]["ids"]["sha256"] == audits[d]["ids_sha256"]
        assert m[f"{d}_manifest"]["rows_sha256"] == audits[d]["rows_sha256"]
        assert len(m[f"{d}_manifest"]["layers"]) == 40
    cmds = rt.analysis_cmds(Path("/n.json"), {"prose": "/p", "code": "/c"}, py="py")
    assert cmds[0][1].endswith("ds41_verify_p2_census_oracle.py")
    assert cmds[1][1].endswith("ds41_verify_p5_cost_controller.py")
    for c in cmds:
        assert c[c.index("--manifest") + 1] == "/n.json"
        assert "prose=/p" in c and "code=/c" in c


def test_dry_run_touches_nothing(tmp_path, capsys):
    root = tmp_path / "traces"
    rc = rt.main(["--dry-run", "--trace-root", str(root), "--src-manifest", str(src_manifest(tmp_path)),
                  "--receipt", str(tmp_path / "r.json")])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True and set(out["captures"]) == {"prose", "code"}
    assert not root.exists() and not (tmp_path / "r.json").exists()


def test_main_refuses_frozen_binary(tmp_path):
    assert rt.main(["--binary", "/x/v11/llama-moe-trace", "--src-manifest", str(src_manifest(tmp_path)),
                    "--trace-root", str(tmp_path / "t")]) == 2


def test_main_blocks_missing_binary_and_busy(tmp_path, monkeypatch):
    args = ["--src-manifest", str(src_manifest(tmp_path)), "--trace-root", str(tmp_path / "t"),
            "--receipt", str(tmp_path / "r.json")]
    assert rt.main(["--binary", str(tmp_path / "nope"), *args]) == 3
    b = tmp_path / "llama-moe-trace"
    b.write_text("")
    monkeypatch.setattr(rt, "busy_llama_pids", lambda *a, **k: [{"pid": 1, "exe": "llama-speculative"}])
    assert rt.main(["--binary", str(b), *args]) == 4


def test_main_capture_path_mocked(tmp_path, monkeypatch):
    """Capture is mocked: fake run() writes a shard where MOE_TRACE_OUT points; analysis is mocked too."""
    b = tmp_path / "llama-moe-trace"
    b.write_text("")
    monkeypatch.setattr(rt, "busy_llama_pids", lambda *a, **k: [])
    calls = []

    def fake_run(cmd, env_extra=None, timeout=None, log=None):
        calls.append((cmd, env_extra))
        if env_extra and "MOE_TRACE_OUT" in env_extra:
            out = Path(env_extra["MOE_TRACE_OUT"])
            write_shard(out.parent, out.name, acc=1)
            return 0
        out = Path(cmd[cmd.index("--out") + 1])
        out.write_text(json.dumps({"status": "OK"}))
        return 0
    monkeypatch.setattr(rt, "run", fake_run)
    monkeypatch.setattr(rt, "P2_OUT", tmp_path / "p2.json")
    monkeypatch.setattr(rt, "P5_OUT", tmp_path / "p5.json")
    rc = rt.main(["--binary", str(b), "--src-manifest", str(src_manifest(tmp_path)),
                  "--trace-root", str(tmp_path / "t"), "--new-manifest", str(tmp_path / "t/new.json"),
                  "--receipt", str(tmp_path / "r.json")])
    assert rc == 0
    assert [c[1]["MOE_TRACE_DOMAIN"] for c in calls[:2]] == ["prose", "code"]
    assert all(c[0][0] == "numactl" for c in calls[:2])
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["status"] == "OK" and r["acc_label_caveat"] is False
    assert all(r["corpora"][d]["sha256"] for d in rt.DOMAINS)
    assert (tmp_path / "t/corpus/prose.txt").exists()
    # second run refuses to clobber existing shards
    assert rt.main(["--binary", str(b), "--src-manifest", str(src_manifest(tmp_path)),
                    "--trace-root", str(tmp_path / "t"), "--receipt", str(tmp_path / "r2.json")]) == 5


def test_skip_capture_end_to_end_real_p2_p5(tmp_path, monkeypatch):
    """Synthetic 40-layer shards -> real P2 + P5 scripts with the regenerated manifest -> status OK."""
    root = tmp_path / "t"
    for i, d in enumerate(rt.DOMAINS):
        write_shard(root, d, per_sample=60, n_dec=24, acc=1, seed=i)
    monkeypatch.setattr(rt, "P2_OUT", tmp_path / "p2.json")
    monkeypatch.setattr(rt, "P5_OUT", tmp_path / "p5.json")
    rc = rt.main(["--skip-capture", "--src-manifest", str(src_manifest(tmp_path)), "--trace-root", str(root),
                  "--new-manifest", str(root / "new.json"), "--receipt", str(tmp_path / "r.json")])
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["analysis"]["p2"]["rc"] == 0 and r["analysis"]["p5"]["rc"] == 0, r["analysis"]
    p2 = json.loads((tmp_path / "p2.json").read_text())
    assert all(p2["domains"][d]["status"] == "OK" for d in rt.DOMAINS)
    assert p2["status"] == "OK" and rc == 0
    assert json.loads((tmp_path / "p5.json").read_text())["status"] == "OK"


def test_skip_capture_missing_shard(tmp_path):
    assert rt.main(["--skip-capture", "--src-manifest", str(src_manifest(tmp_path)),
                    "--trace-root", str(tmp_path / "t"), "--receipt", str(tmp_path / "r.json")]) == 7
    assert json.loads((tmp_path / "r.json").read_text())["status"] == "NO_SHARD_prose"
