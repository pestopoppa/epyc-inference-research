#!/mnt/raid0/llm/dsenv/bin/python3
"""Pack a photon-capture dump into a PhotonTrainer capture (.pt)."""
import argparse, json, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
PREP = Path("/mnt/raid0/llm/tmp/eir_hpr_simfix_20261208/scripts/colab_prep")  # colab_common, manifest
sys.path[:0] = ["/tmp", str(PREP)]  # the /tmp compressor script takes precedence
import numpy as np
import torch
import colab_photon_kv_compressor_27b as ph

MANIFEST = json.loads((PREP / "manifests/colab_photon_kv_compressor_27b.manifest.json").read_text())


def pack(dump: Path, out: Path) -> Path:
    meta = json.loads((dump / "meta.json").read_text())
    T, NQ, D, geo = meta["T"], meta["NQ"], meta["head_dim"], MANIFEST["geometry"]
    got = (meta["n_head_q"], meta["n_head_kv"], D)
    assert got == (geo["n_head"], geo["n_head_kv"], geo["head_dim"]), f"geometry {got}"
    cfg = MANIFEST["compressor"]
    assert NQ <= cfg["local"] and T > cfg["sink"] + cfg["local"], f"T={T} NQ={NQ} unusable for training"
    pieces = [bytes.fromhex(h).decode("utf-8", "surrogateescape") for h in meta["token_pieces_hex"]]
    assert len(pieces) == T
    cap = {"q": {}, "k": {}, "v": {}, "lexical": torch.tensor(ph.lexical_scores(pieces), dtype=torch.float32)}
    for il in ph.verify_full_attn_layer_scope(meta["layers"]):
        for key, heads, rows in (("q", got[0], NQ), ("k", got[1], T), ("v", got[1], T)):
            a = np.fromfile(dump / f"{key}_{il}.bin", dtype="<f4")
            assert a.size == rows * heads * D and np.isfinite(a).all(), f"bad {key}_{il}.bin"
            cap[key][il] = torch.from_numpy(a.reshape(rows, heads, D).transpose(1, 0, 2).copy())
    torch.save(cap, out)
    return out


def self_test():
    torch.set_num_threads(8)
    T, NQ, geo = 1408, 256, MANIFEST["geometry"]
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for il in MANIFEST["layers"]:
            for key, heads, rows in (("q", 24, NQ), ("k", 4, T), ("v", 4, T)):
                rng.standard_normal((rows, heads, 256), dtype=np.float32).tofile(d / f"{key}_{il}.bin")
        words = [f" tok{i % 97}" if i % 5 == 0 else " the" for i in range(T)]
        (d / "meta.json").write_text(json.dumps({"layers": MANIFEST["layers"], "n_head_q": 24, "n_head_kv": 4,
            "head_dim": 256, "T": T, "NQ": NQ, "token_pieces_hex": [w.encode().hex() for w in words]}))
        path = pack(d, d / "cap.pt")
        tr = ph.PhotonTrainer([str(path)], MANIFEST)
        losses = [tr.train_step()["loss"] for _ in range(2)]
        assert all(np.isfinite(losses))
        tensors = {}
        for name, t in tr.model.state_dict().items():
            il, kv, part = name.removeprefix("weights.").split("_")
            tensors[f"blk.{il}.kv_compressor.{kv}_{part}.weight"] = (list(t.shape), ph.sf._tensor_bytes(t.float()))
        (d / "export").mkdir()
        receipt = ph.export_compressor(d / "export", tensors, MANIFEST)
        assert receipt.exists()
        print(f"PASS losses={losses} tensors={len(tensors)} files={sorted(p.name for p in (d / 'export').iterdir())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
    elif args.dump_dir:
        print(pack(args.dump_dir, args.out or args.dump_dir / "capture.pt"))
    else:
        ap.error("--dump-dir or --self-test required")
