# %% [markdown]
# # COLAB-FLASHHEAD-QWEN4-CLUSTER-FIT-1
# Fit int8 raw-mean vocabulary clusters (c=7760, b=32, p=512), then GO/DROP against SVD r=128 -> top-8192
# on held-out hidden states. Colab NVIDIA only. No local gather-kernel work before GO.

# %%
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/drive/MyDrive/colab_prep")
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402

MANIFEST = HERE / "manifests" / "colab_flashhead_qwen4_cluster_fit.manifest.json"
PINNED = {"centroid_kind": "raw_mean", "centroid_dtype": "int8", "n_clusters": 7760,
          "block_size": 32, "probe_k": 512}
FP32_OVERRIDE = PINNED | {"centroid_dtype": "fp32", "n_clusters": 15520, "block_size": 16}


# %%
def check_cluster_config(cfg: dict, allow_fp32_c15520: bool = False) -> None:
    got = {k: cfg.get(k) for k in PINNED}
    if got == PINNED or (allow_fp32_c15520 and got == FP32_OVERRIDE):
        return
    raise cc.GateError(f"cluster config must be {PINNED} (fp32 c=15520 is 127 MB of centroids alone and "
                       f"needs --allow-fp32-c15520), got {got}")


def decide(metrics: dict, gate: dict) -> tuple[str, list[str]]:
    """GO only if held-out FlashHead clearly beats SVD on the same vectors; anything missing is DROP."""
    base, flash, svd = gate["baseline"], metrics.get("flash", {}), metrics.get("svd", {})
    nan = float("nan")   # every comparison with a missing value is False

    def non_inferior(key):
        return flash.get(key, nan) >= svd.get(key, nan) and flash.get(key, nan) >= base[key]

    margin = gate["min_top1_margin"]
    checks = {
        "heldout": metrics.get("heldout_disjoint_from_screen") is True
        and metrics.get("n_prompts", 0) >= gate["min_heldout_prompts"]
        and metrics.get("n_vectors", 0) >= gate["min_heldout_vectors"],
        # both the same-set SVD and the screen's SVD number must be cleared by the margin
        "top1": flash.get("top1", nan) - svd.get("top1", nan) >= margin
        and flash.get("top1", nan) - base["top1"] >= margin,
        "high_id_top1": non_inferior("high_id_top1"),
        "multilingual_top1": non_inferior("multilingual_top1"),
        "size": 0 < metrics.get("bytes_per_pos", 0) <= gate["max_bytes_per_pos"],
    }
    failed = [k for k, ok in checks.items() if not ok]
    return ("DROP" if failed else "GO"), failed


# %%
def balanced_assign(unit_rows, unit_centroids, block: int, chunk: int = 8192):
    """Each cluster takes exactly `block` rows: unplaced rows bid for their best open cluster."""
    import torch
    n, c = unit_rows.shape[0], unit_centroids.shape[0]
    if n != c * block:
        raise cc.GateError(f"vocab {n} != clusters {c} * block {block}")
    assign = torch.full((n,), -1, dtype=torch.long, device=unit_rows.device)
    room = torch.full((c,), block, dtype=torch.long, device=unit_rows.device)
    while (todo := (assign < 0).nonzero().flatten()).numel():
        open_ids = (room > 0).nonzero().flatten()
        score, pick = [], []
        for part in todo.split(chunk):
            s, i = (unit_rows[part] @ unit_centroids[open_ids].T).max(1)
            score.append(s)
            pick.append(open_ids[i])
        score, pick = torch.cat(score), torch.cat(pick)
        order = score.argsort(descending=True, stable=True)
        order = order[pick[order].argsort(stable=True)]          # by cluster, best bid first
        _, counts = torch.unique_consecutive(pick[order], return_counts=True)
        starts = (counts.cumsum(0) - counts).repeat_interleave(counts)
        rank = torch.arange(order.numel(), device=order.device) - starts
        won = order[rank < room[pick[order]]]
        assign[todo[won]] = pick[won]
        room -= torch.bincount(pick[won], minlength=c)
    return assign


def quantize_int8(rows):
    scale = rows.abs().amax(1).clamp_min(1e-12) / 127
    return (rows / scale[:, None]).round().clamp(-127, 127).char(), scale


def npy_bytes(array) -> bytes:
    import numpy as np
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    return buf.getvalue()


class ClusterFit:
    """cc.run_session adapter: one balanced spherical k-means iteration per step."""

    def __init__(self, weights, cfg: dict):
        import torch
        self.w, self.cfg, self.step = weights, cfg, 0
        self.unit = torch.nn.functional.normalize(weights, dim=1)
        gen = torch.Generator().manual_seed(cfg["seed"])
        seeds = torch.randperm(weights.shape[0], generator=gen)[:cfg["n_clusters"]]
        self.centroids = self.unit[seeds.to(weights.device)].clone()
        self.assign = None

    def train_step(self):
        import torch
        self.assign = balanced_assign(self.unit, self.centroids, self.cfg["block_size"])
        loss = 1 - (self.unit * self.centroids[self.assign]).sum(1).mean().item()
        total = torch.zeros_like(self.centroids).index_add_(0, self.assign, self.unit)
        self.centroids = torch.nn.functional.normalize(total, dim=1)
        self.step += 1
        return {"epoch": self.step, "loss": loss, "val_kl": None}

    def state_blobs(self):
        return {"model": npy_bytes(self.centroids.cpu().numpy()), "optimizer": npy_bytes(self.assign.cpu().numpy()),
                "scheduler": b"-", "scaler": b"-", "data_cursor": str(self.step).encode()}

    def load_blobs(self, blobs):
        import numpy as np
        import torch

        def load(key):
            return torch.from_numpy(np.load(io.BytesIO(blobs[key]), allow_pickle=False)).to(self.w.device)

        self.centroids, self.assign, self.step = load("model"), load("optimizer"), int(blobs["data_cursor"])

    def artifacts(self):
        """(int8 centroids, fp32 scales, int32 c x b token index); centroids are means of the RAW rows."""
        import torch
        c, b = self.cfg["n_clusters"], self.cfg["block_size"]
        index = self.assign.argsort(stable=True).reshape(c, b)
        mean = torch.cat([self.w[index[i:i + 512]].mean(1) for i in range(0, c, 512)])
        if self.cfg["centroid_dtype"] == "fp32":
            return mean, torch.ones(c, device=mean.device), index.to(torch.int32)
        q, scale = quantize_int8(mean)
        return q, scale, index.to(torch.int32)


# %%
def evaluate(weights, h, domains, centroids, scales, index, cfg: dict, base: dict, chunk: int = 256) -> dict:
    """Top-1 containment (shortlists are exactly rescored) for FlashHead and the SVD baseline."""
    import torch
    dequant = centroids.float() * scales[:, None]
    _, vecs = torch.linalg.eigh((weights.T @ weights).double())
    basis = vecs[:, -base["rank"]:].float()
    q, scale = quantize_int8(weights @ basis)
    factor = q.float() * scale[:, None]
    probe = min(cfg["probe_k"], index.shape[0])
    shortlist = min(base["shortlist"], weights.shape[0])
    cluster_of = torch.empty(weights.shape[0], dtype=torch.long, device=weights.device)
    cluster_of[index.long().flatten()] = torch.arange(
        index.shape[0], device=weights.device).repeat_interleave(index.shape[1])
    truth, hit_flash, hit_svd = [], [], []
    for part in h.split(chunk):
        top = (part @ weights.T).argmax(1)
        probed = (part @ dequant.T).topk(probe, 1).indices
        hit_flash.append((probed == cluster_of[top][:, None]).any(1))
        hit_svd.append(((part @ basis @ factor.T).topk(shortlist, 1).indices == top[:, None]).any(1))
        truth.append(top)
    truth = torch.cat(truth).cpu()
    slices = {"top1": torch.ones_like(truth, dtype=torch.bool), "high_id_top1": truth >= 65536,
              "multilingual_top1": torch.tensor([d == "multilingual" for d in domains])}
    out = {}
    for name, hits in (("flash", torch.cat(hit_flash).cpu()), ("svd", torch.cat(hit_svd).cpu())):
        # an empty slice is left out, which the gate treats as a failure
        out[name] = {k: hits[m].float().mean().item() for k, m in slices.items() if m.any()}
    return out


def bytes_per_pos(cfg: dict, hidden: int, row_bytes: int = 2176) -> int:
    """Screen accounting: all centroids (+fp32 scale) plus probed Q8_0 rows."""
    per_centroid = hidden * 4 if cfg["centroid_dtype"] == "fp32" else hidden + 4
    return cfg["n_clusters"] * per_centroid + cfg["probe_k"] * cfg["block_size"] * row_bytes


def export_artifacts(out: Path, files: dict[str, bytes], manifest: dict, decision: dict) -> Path:
    """Write the cluster files, SHA256SUMS, the gate decision and the local validation checklist."""
    if set(files) != set(manifest["export"]["files"]):
        raise cc.GateError(f"export needs exactly {manifest['export']['files']}")
    digests = {}
    for name, data in sorted(files.items()):
        cc.write_atomic(out / name, data)
        digests[name] = hashlib.sha256(data).hexdigest()
        if cc.sha256_file(out / name) != digests[name]:
            raise cc.GateError(f"readback mismatch: {name}")
    cc.write_atomic(out / "SHA256SUMS", "".join(f"{d}  {n}\n" for n, d in digests.items()).encode())
    cc.write_atomic(out / "gate_decision.json", json.dumps(decision, indent=1).encode())
    lv = manifest["local_validation"]
    receipt = {"package": manifest["id"], "sha256": digests, "decision": decision["decision"],
               "checklist": [{"check": c, "result": None} for c in lv["checklist"]],
               "receipts": [{f: None for f in lv["receipt_fields"]} | {"device": d} for d in lv["devices"]]}
    path = out / "cluster.validation.json"
    cc.write_atomic(path, json.dumps(receipt, indent=1).encode())
    return path


# %%
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="dequantized output weight, float32 .npy [vocab, hidden]")
    ap.add_argument("--heldout", help=".npz: h [n, hidden], prompt_id [n], domain [n]")
    ap.add_argument("--heldout-disjoint-from-screen", action="store_true",
                    help="attest that no held-out prompt was one of the 20 screen prompts")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive/colab_runs/flashhead-qwen4")
    ap.add_argument("--allow-fp32-c15520", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    m = json.loads(MANIFEST.read_text())
    cfg = dict(m["cluster"])
    if args.allow_fp32_c15520:
        cfg |= FP32_OVERRIDE
    check_cluster_config(cfg, args.allow_fp32_c15520)
    gpu = cc.require_colab()
    if not (args.weights and args.heldout):
        raise cc.GateError("--weights and --heldout are required")
    import numpy as np
    import torch
    weights = torch.from_numpy(np.load(args.weights, allow_pickle=False)).float().cuda()
    if list(weights.shape) != [m["target"]["vocab_size"], m["target"]["hidden_size"]]:
        raise cc.GateError(f"weights shape {list(weights.shape)} does not match the target")
    root = Path(args.drive_root)
    binding = {"weights": cc.sha256_file(Path(args.weights)), "heldout": cc.sha256_file(Path(args.heldout)),
               "cluster": {k: cfg[k] for k in (*PINNED, "iterations", "seed")}}
    fit = ClusterFit(weights, cfg)
    store = cc.CheckpointStore(root / "ckpt", binding)
    status = cc.run_session(fit, store, cfg["iterations"], cfg["ceiling_g4h"], session_age_s=cc.vm_uptime_s())
    print(status, gpu)
    if status != "COMPLETE":
        return 0
    data = np.load(args.heldout, allow_pickle=False)
    centroids, scales, index = fit.artifacts()
    h = torch.from_numpy(data["h"]).float().cuda()
    metrics = evaluate(weights, h, data["domain"].tolist(), centroids, scales, index, cfg, m["gate"]["baseline"])
    metrics |= {"n_vectors": len(h), "n_prompts": len(set(data["prompt_id"].tolist())),
                "heldout_disjoint_from_screen": args.heldout_disjoint_from_screen,
                "bytes_per_pos": bytes_per_pos(cfg, weights.shape[1])}
    decision, failed = decide(metrics, m["gate"])
    files = {n: npy_bytes(a.cpu().numpy()) for n, a in zip(m["export"]["files"], (centroids, scales, index))}
    receipt = {"decision": decision, "failed": failed, "metrics": metrics, "gpu": gpu, "binding": binding,
               "provenance": m["provenance"]}
    print(decision, failed, export_artifacts(root / "export", files, m, receipt))
    return 0


# %%
# In Colab: mount Drive, then call main(["--weights", ..., "--heldout", ..., "--heldout-disjoint-from-screen"]).
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sys.exit(main())
