import json
import subprocess
import sys
from pathlib import Path

import pytest

import run_colab_fitq2_qwen4_pilot as pilot


def test_gate_rejects_missing_and_explicit_no_go(tmp_path):
    with pytest.raises(ValueError, match="requires --gate-receipt"):
        pilot.check_gate(None, False, False)
    receipt = tmp_path / "receipt.json"
    pilot.save(receipt, {"id": pilot.GATE, "verdict": "NO_GO"})
    with pytest.raises(ValueError, match="requires a GO receipt"):
        pilot.check_gate(receipt, True, True)
    pilot.save(receipt, {"id": pilot.GATE, "status": "GO"})
    assert pilot.check_gate(receipt, False, False)["sha256"] == pilot.sha256(receipt)


def test_effective_bpw():
    assert pilot.effective_bpw(96 + 64, 256) == 5
    with pytest.raises(ValueError):
        pilot.effective_bpw(96, 0)


def test_aa_requires_exact_logits_and_zero_kld():
    pilot.verify_aa(True, 0.0)
    with pytest.raises(ValueError, match="bit-identical"):
        pilot.verify_aa(False, 0.0)
    with pytest.raises(ValueError, match="zero KLD"):
        pilot.verify_aa(True, 1e-12)


@pytest.mark.parametrize(("bpw", "kl", "ppl", "aa", "expected"), [
    (3, .04, 5.2, True, "GO"),
    (3, .11, 5.2, True, "NO_GO"),
    (3, .04, 5.6, True, "NO_GO"),
    (4, .04, 5.2, True, "NO_GO"),
    (3, .04, 5.2, False, "NO_GO"),
    (3, float("nan"), 5.2, True, "NO_GO"),
])
def test_verdict(bpw, kl, ppl, aa, expected):
    assert pilot.verdict(bpw, kl, 5, ppl, aa) == expected


def test_layer_resume(tmp_path):
    first = tmp_path / "synthetic-layer-0.bin"
    assert pilot.synthetic_layer(first, bytes(96))
    first_mtime = first.stat().st_mtime_ns
    assert pilot.dry_run(tmp_path)["layers_written"] == 1
    assert pilot.dry_run(tmp_path)["layers_written"] == 0
    assert first.stat().st_mtime_ns == first_mtime
    first.write_bytes(b"partial")
    with pytest.raises(ValueError, match="invalid synthetic checkpoint"):
        pilot.dry_run(tmp_path)


def test_cli_dry_run(tmp_path):
    script = Path(pilot.__file__)
    run = subprocess.run([sys.executable, str(script), "--dry-run", "--out-dir", str(tmp_path)],
                         check=False, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    receipt = json.loads((tmp_path / f"{pilot.PILOT}.synthetic.json").read_text())
    assert receipt["synthetic"] and receipt["verdict"] == "GO"
    assert receipt["effective_bpw"] == 3 and receipt["aa_kld"] == 0
    assert not (tmp_path / "budget.json").exists()


def test_refused_gate_never_calls_install(tmp_path):
    cli = pilot.parser(tmp_path)
    args = cli.parse_args([])
    with pytest.raises(ValueError, match="requires --gate-receipt"):
        pilot.execute(args, setup=lambda *_: pytest.fail("installation started before gate"))
    assert not list(tmp_path.iterdir())


def test_native_conversion_resumes_same_layer_directory(tmp_path, monkeypatch):
    conversions = []
    work = tmp_path / "fitq-work"

    def fake_command(argv, deadline, env):
        if "download" in argv:
            argv[-1].write_text("/pinned-model")
        elif "convert" in argv:
            assert argv[argv.index("--work") + 1] == work
            assert "--keep-work" in argv and "--low-disk-noresume" not in argv
            conversions.append(argv)
            if len(conversions) == 1:
                work.mkdir()
                (work / "committed-layer").write_bytes(b"native layer checkpoint")
            else:
                assert (work / "committed-layer").read_bytes() == b"native layer checkpoint"
            raise subprocess.TimeoutExpired(argv, deadline)

    monkeypatch.setattr(pilot, "command", fake_command)
    for deadline in (20, 40):
        with pytest.raises(subprocess.TimeoutExpired):
            pilot.pipeline(tmp_path, deadline, lambda *_, **__: None)
    assert conversions[0] == conversions[1]


def test_remote_archive_uses_manifest_for_large_weights(tmp_path, monkeypatch):
    import tarfile

    import remote_fitq2_qwen4 as remote

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    with (checkpoint / "model.safetensors").open("wb") as shard:
        shard.truncate(remote.LIMIT_BYTES)
    pilot.save(checkpoint / "fitq_manifest.json", {"meta": {"weights_sha256": "digest"}})
    pilot.save(tmp_path / "export.json", {"weights_sha256": "digest"})
    archive_path = tmp_path / "out.tar.gz"
    monkeypatch.setattr(remote, "ARCHIVE", archive_path)
    remote.publish(tmp_path)
    with tarfile.open(archive_path) as archive:
        assert set(archive.getnames()) == {"export.json", "checkpoint/fitq_manifest.json"}
