import copy
import json
import py_compile
import random
import struct
import sys
from pathlib import Path

import pytest

PREP = Path(__file__).resolve().parents[1] / "scripts" / "colab_prep"
sys.path.insert(0, str(PREP))

import colab_common as cc  # noqa: E402
import colab_df2_block16_sweep as b16  # noqa: E402
import colab_df2_ft1_qwen4_realign as ft1  # noqa: E402
import validate_colab_package as val  # noqa: E402


def manifest(name):
    return json.loads((PREP / "manifests" / f"{name}.manifest.json").read_text())


def test_packages_validate_and_compile(tmp_path):
    assert val.validate_all() == []
    for p in PREP.glob("*.py"):
        py_compile.compile(str(p), cfile=str(tmp_path / (p.name + "c")), doraise=True)


def test_validator_rejects_broken_manifests():
    m = copy.deepcopy(manifest("colab_df2_block16_sweep"))
    del m["export"]["metadata"]["dflash.block_size"]
    assert val.validate_manifest(m)
    m = copy.deepcopy(manifest("colab_df2_ft1_qwen4_realign"))
    m["target"]["model_id"] = "Qwen/Qwen3.8-27B"
    m["checkpoint"]["session_stop_h"] = 24
    assert len(val.validate_manifest(m)) == 2


def test_qwen4_enforced():
    ft1.preflight(ft1.parse_args([]))
    legacy = ["--target-id", "Qwen/Qwen3.8-27B"]
    with pytest.raises(cc.GateError, match="legacy 27B"):
        ft1.preflight(ft1.parse_args(legacy))
    ft1.preflight(ft1.parse_args(legacy + ["--allow-legacy-27b"]))
    with pytest.raises(cc.GateError):
        cc.check_target(["Qwen/Qwen3.6-35B-A3B"])
    with pytest.raises(cc.GateError, match="P1"):
        ft1.preflight(ft1.parse_args(["--drafter", "mtp_1207"]))


def test_no_local_execution():
    with pytest.raises(cc.GateError):
        cc.require_colab(env={})


def gguf_bytes(block):
    kvs = b""
    if block is not None:
        key = b"dflash.block_size"
        kvs = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, block)
    return b"GGUF" + struct.pack("<IQQ", 3, 0, int(block is not None)) + kvs


@pytest.mark.parametrize("block", [None, 8, 16])
def test_block16_export_guard(tmp_path, block):
    path = tmp_path / "x.gguf"
    path.write_bytes(gguf_bytes(block))
    m = manifest("colab_df2_block16_sweep")
    if block != 16:
        with pytest.raises(cc.GateError):
            cc.export_contract(path, m)
        return
    receipt = json.loads(cc.export_contract(path, m).read_text())
    assert [r["device"] for r in receipt["receipts"]] == ["MI210", "ZEN5"]
    assert receipt["sha256"] == cc.sha256_file(path)


def test_go_gate(tmp_path):
    gate = manifest("colab_df2_block16_sweep")["phase1"]["go_gate"]
    good = {"finite_loss": True, "resume_smoke_pass": True, "peak_vram_frac": 0.6,
            "slots_1_7_acceptance_drop": 0.01, "accepted_per_round_ratio_b16_over_b8": 1.1,
            "projected_full_g4h": 24}
    assert b16.decide(good, gate) == ("GO", [])
    assert b16.decide({}, gate)[0] == "DROP"
    assert b16.decide(good | {"projected_full_g4h": 40}, gate)[0] == "DROP"
    with pytest.raises(cc.GateError):
        b16.read_decision(tmp_path)
    (tmp_path / "phase1_decision.json").write_text(json.dumps({"decision": "GO", "metrics": {}}))
    with pytest.raises(cc.GateError):
        b16.read_decision(tmp_path)


class Toy:
    def __init__(self):
        self.w, self.cursor = 0.0, 0

    def train_step(self):
        self.w += random.random()
        self.cursor += 1
        return {"epoch": self.cursor // 8, "loss": self.w, "val_kl": 1 / self.cursor}

    def state_blobs(self):
        blobs = {k: b"-" for k in cc.STATE_KEYS if k != "rng"}
        return blobs | {"model": repr(self.w).encode(), "data_cursor": str(self.cursor).encode()}

    def load_blobs(self, b):
        self.w, self.cursor = float(b["model"]), int(b["data_cursor"])


def test_checkpoint_resume_round_trip(tmp_path):
    random.seed(7)
    straight = Toy()
    assert cc.run_session(straight, cc.CheckpointStore(tmp_path / "a", {}), 20, 16) == "COMPLETE"
    random.seed(7)
    store = cc.CheckpointStore(tmp_path / "b", {"data": "x"})
    cc.run_session(Toy(), store, 10, 16)
    random.seed(999)
    resumed = Toy()
    cc.run_session(resumed, store, 20, 16)
    assert (resumed.w, resumed.cursor) == (straight.w, straight.cursor)
    progress, _ = store.load()
    assert progress["step"] == 20 and progress["epoch"] == 2 and progress["best_val_kl"] == 1 / 20
    with pytest.raises(cc.GateError, match="binding"):
        cc.CheckpointStore(tmp_path / "b", {"data": "y"}).load()
    (tmp_path / "b" / store.latest() / "model.bin").write_bytes(b"corrupt")
    with pytest.raises(cc.GateError, match="sha256"):
        store.load()


def test_wall_clock_stop_and_periodic_saves(tmp_path):
    now = [0.0]

    class Slow(Toy):
        def train_step(self):
            now[0] += 1700
            return super().train_step()

    saves = []
    store = cc.CheckpointStore(tmp_path, {}, sync_hook=saves.append)
    status = cc.run_session(Slow(), store, 1000, 100, clock=lambda: now[0])
    assert status == "SESSION_STOP" and now[0] < cc.SESSION_STOP_H * 3600
    assert len(saves) > 30 and len(list(tmp_path.glob("gen-*"))) == 2
