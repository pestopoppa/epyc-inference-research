# %% [markdown]
# # COLAB-SELECTOR-FIT-1
# Fit only the DFlash2 top-16 candidate selector on captured lattices (frozen trunk). Exact offline
# server-parity replay must pass before any fitting. Targets Qwen4-35B-A3B DFlash2; legacy 27B needs
# --allow-legacy-27b. Colab NVIDIA only.

# %%
import argparse
import hashlib
import io
import json
import math
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path("/content/drive/MyDrive/colab_prep")
sys.path.insert(0, str(HERE))
import colab_common as cc  # noqa: E402

MANIFEST = HERE / "manifests" / "colab_selector_fit.manifest.json"
TOP_K = 16
TARGETS = ("qwen4_35b_a3b", "qwen38_27b_dflash2")
FALLBACK = "qwen38_27b_dflash2"
PREFIX = "model.candidate_selector."   # HF names used by df2_model.py / gguf_to_hf.py
TENSORS = (PREFIX + "predecessor_codebook", PREFIX + "successor_codebook", PREFIX + "hidden_projection.weight")
LATTICE_KEYS = ("hidden", "cand", "unary", "anchor_token", "labels", "valid")


# %%
def verify_candidate_lattice_preflight(geometry: dict, target: str) -> dict:
    """The target drafter must expose the same top-16 selector lattice as 27B DFlash2."""
    if target not in TARGETS:
        raise cc.GateError(f"unknown target {target!r}; choose from {TARGETS}")
    problems = []
    if geometry.get("has_candidate_selector") is not True:
        problems.append("no candidate_selector")
    if geometry.get("selector_top_k") != TOP_K:
        problems.append(f"selector_top_k={geometry.get('selector_top_k')!r}, need {TOP_K}")
    for key in ("selector_rank", "vocab_size", "hidden_size"):
        if type(geometry.get(key)) is not int or geometry[key] <= 0:
            problems.append(f"{key}={geometry.get(key)!r} must be a positive int")
    names = {n.removeprefix("model.").removesuffix(".weight") for n in geometry.get("tensor_names") or ()}
    missing = [n for n in TENSORS if n.removeprefix("model.").removesuffix(".weight") not in names]
    if missing:
        problems.append(f"missing tensors {missing}")
    if problems:
        hint = (f"rerun with --target {FALLBACK} --allow-legacy-27b" if target != FALLBACK
                else "check --drafter-dir points at z-lab/Qwen3.8-27B-DFlash2")
        raise cc.GateError(f"lattice preflight failed for {target}: {'; '.join(problems)}. Fallback: {hint}")
    return {"passed": True, "target": target} | {
        k: geometry[k] for k in ("selector_top_k", "selector_rank", "vocab_size", "hidden_size")}


def verify_offline_server_parity(records: list[dict]) -> dict:
    """Replayed accepted count (matching draft/target prefix) must equal the live server's on every block."""
    if not records:
        raise cc.GateError("parity replay needs captured records; got none")
    mismatches, first = 0, None
    for i, rec in enumerate(records):
        draft = rec.get("draft_tokens", rec.get("selected_tokens"))
        target, live = rec.get("target_tokens"), rec.get("live_accepted_count")
        if (not draft or not isinstance(target, list) or type(live) is not int
                or rec.get("selected_tokens", draft) != draft):
            raise cc.GateError(f"malformed parity record {i}")
        replayed = 0
        for a, b in zip(draft, target):
            if a != b:
                break
            replayed += 1
        if replayed != live:
            mismatches += 1
            first = first or {"index": i, "step": rec.get("step"), "replayed": replayed, "live": live}
    result = {"passed": not mismatches, "total_steps": len(records), "mismatches": mismatches,
              "first_mismatch": first}
    if mismatches:
        raise cc.GateError(f"offline server parity failed: {result}")
    return result


def evaluate_selector_fit_gate(receipt: dict) -> dict:
    """GO only if parity is exact and BOTH devices clear every threshold; anything missing is DROP."""
    def num(row, key):
        v = row.get(key)
        return float(v) if type(v) in (int, float) and math.isfinite(v) else float("nan")

    failed = []
    if type(receipt.get("parity_mismatches")) is not int or receipt["parity_mismatches"] != 0:
        failed.append("parity_mismatches")
    rows = receipt.get("receipts") or []
    for device in ("MI210", "ZEN5"):
        match = [r for r in rows if r.get("device") == device]
        if len(match) != 1:
            failed.append(f"{device}:receipt")
            continue
        r = match[0]
        checks = {"acceptance_delta": num(r, "acceptance_delta") >= 0.02,
                  "decode_ratio": num(r, "decode_ratio") >= 1.05,
                  "prefill_ratio": num(r, "prefill_ratio") >= 0.98,
                  "kld_mean": 0 <= num(r, "kld_mean") <= 0.005,
                  "inside_aa_band": r.get("inside_aa_band") is True,
                  "abba_cycles": num(r, "abba_cycles") >= 3}
        failed += [f"{device}:{k}" for k, ok in checks.items() if not ok]
    return {"decision": "DROP" if failed else "GO", "failed": failed}


# %%
_DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16"}


def safetensors_bytes(tensors: dict[str, tuple[list[int], bytes]]) -> bytes:
    """Deterministic F32 safetensors writer: {name: (shape, little-endian bytes)}."""
    header, offset = {}, 0
    for name in sorted(tensors):
        shape, data = tensors[name]
        if len(data) != 4 * math.prod(shape):
            raise cc.GateError(f"{name}: byte length does not match shape {shape}")
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    head = json.dumps(header, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    return struct.pack("<Q", len(head)) + head + b"".join(tensors[n][1] for n in sorted(tensors))


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def drafter_geometry(drafter_dir: Path) -> dict:
    """Geometry from an HF drafter's config.json and safetensors headers (no weights are read)."""
    cfg = json.loads((drafter_dir / "config.json").read_text())
    d = cfg.get("dflash_config", {})
    names = [n for p in sorted(drafter_dir.glob("*.safetensors")) for n in read_safetensors_header(p)[0]]
    return {"selector_top_k": d.get("selector_top_k"), "selector_rank": d.get("selector_rank"),
            "vocab_size": cfg.get("vocab_size"), "hidden_size": cfg.get("hidden_size"),
            "has_candidate_selector": any("candidate_selector." in n for n in names), "tensor_names": names}


def load_base_selector(drafter_dir: Path) -> dict:
    import torch
    out = {}
    for path in sorted(drafter_dir.glob("*.safetensors")):
        header, base = read_safetensors_header(path)
        with open(path, "rb") as f:
            for name in TENSORS:
                bare = name.removeprefix("model.")
                hkey = next((k for k in (name, bare, "model." + name) if k in header), None)
                if hkey is None or name in out:
                    continue
                info = header[hkey]
                begin, end = info["data_offsets"]
                f.seek(base + begin)
                raw = torch.frombuffer(bytearray(f.read(end - begin)), dtype=torch.uint8)
                out[name] = raw.view(getattr(torch, _DTYPES[info["dtype"]])).reshape(info["shape"]).float()
    if set(out) != set(TENSORS):
        raise cc.GateError(f"drafter lacks selector tensors {sorted(set(TENSORS) - set(out))}")
    return out


# %%
def _tensor_bytes(t) -> bytes:
    import torch
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _torch_blob(obj) -> bytes:
    import torch
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _torch_unblob(data: bytes):
    import torch
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


class SelectorHead:
    """cc.run_session adapter training df2_model.py's candidate selector on a captured lattice.

    lattice: hidden [N,S,H] (drafter h[:,1:]), cand/labels [N,S] or [N,S,16], unary [N,S,16] (candidate
    logits), anchor_token [N], valid [N,S]. Only codebook rows named in candidate_vocab_map are trained;
    every other row is exported unchanged.
    """

    def __init__(self, base: dict, lattice: dict, cfg: dict, device: str = "cpu"):
        import torch
        if set(LATTICE_KEYS) - set(lattice) or set(TENSORS) - set(base):
            raise cc.GateError(f"need lattice {LATTICE_KEYS} and base tensors {TENSORS}")
        pred, succ, proj = (base[n].float() for n in TENSORS)
        vocab, rank = pred.shape
        n, s = lattice["labels"].shape
        want = {"hidden": (n, s, proj.shape[1]), "cand": (n, s, TOP_K), "unary": (n, s, TOP_K),
                "anchor_token": (n,), "valid": (n, s)}
        bad = [k for k, shape in want.items() if tuple(lattice[k].shape) != shape]
        if bad or n == 0 or succ.shape != pred.shape or proj.shape[0] != rank:
            raise cc.GateError(f"lattice/selector shape mismatch: {bad}")
        self.lat = {k: lattice[k] for k in LATTICE_KEYS}
        self.lat["labels"] = lattice["labels"].long().clamp(0, vocab - 1)
        anchor = lattice["anchor_token"].long().clamp(0, vocab - 1)
        cand = lattice["cand"].long()
        if cand.min() < 0 or cand.max() >= vocab:
            raise cc.GateError("candidate id outside the vocabulary")
        # teacher-forced predecessor: anchor at j=1, true token after
        prev = torch.cat([anchor[:, None], self.lat["labels"][:, :-1]], 1)
        self.vocab_map = torch.unique(torch.cat([prev.flatten(), cand.flatten()]))
        self.prev_idx = torch.searchsorted(self.vocab_map, prev)
        self.cand_idx = torch.searchsorted(self.vocab_map, cand)
        self.cfg, self.device, self.base = cfg, device, {"pred": pred, "succ": succ}
        self.pred, self.succ, self.proj = (
            t.clone().to(device).requires_grad_(True) for t in (pred[self.vocab_map], succ[self.vocab_map], proj))
        self.opt = torch.optim.AdamW([self.pred, self.succ, self.proj], lr=cfg["lr"],
                                     weight_decay=cfg["weight_decay"])
        self.n, self.step, self.cursor, self.epoch = n, 0, 0, 0
        self.order = self._permutation(0)

    def _permutation(self, epoch: int):
        import torch
        return torch.randperm(self.n, generator=torch.Generator().manual_seed(self.cfg["seed"] + epoch))

    def scores(self, rows):
        import torch
        hid = self.lat["hidden"][rows].to(self.device).float() @ self.proj.T
        pred = self.pred[self.prev_idx[rows].to(self.device)]
        succ = self.succ[self.cand_idx[rows].to(self.device)]
        unary = self.lat["unary"][rows].to(self.device).float()
        return unary + torch.einsum("abr,abkr->abk", pred * hid, succ)

    def loss(self, rows, weight=None):
        """selector_loss of DF2Drafter.loss. `weight` [A,S] replaces the fixed decay ('match' mode)."""
        import torch
        scores = self.scores(rows)
        lab = self.lat["labels"][rows].to(self.device)
        valid = self.lat["valid"][rows].to(self.device).bool()
        hit = self.lat["cand"][rows].to(self.device).long() == lab[..., None]
        if weight is None:
            j = torch.arange(lab.shape[1], device=self.device).float()
            gamma = self.cfg["gamma"]
            weight = (torch.exp(-j / gamma) if gamma > 0 else torch.ones_like(j))[None] * valid
        ce = torch.nn.functional.cross_entropy(
            scores.reshape(-1, scores.shape[-1]), hit.float().argmax(-1).reshape(-1), reduction="none")
        ws = weight * (hit.any(-1) & valid)
        return (ce.view_as(ws) * ws).sum() / ws.sum().clamp(min=1e-6)

    def train_step(self):
        if self.cursor >= self.n:
            self.epoch, self.cursor = self.epoch + 1, 0
            self.order = self._permutation(self.epoch)
        rows = self.order[self.cursor:self.cursor + self.cfg["batch_size"]]
        loss = self.loss(rows)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.cursor += len(rows)
        self.step += 1
        return {"epoch": self.epoch, "loss": loss.item(), "val_kl": None}

    def state_blobs(self):
        weights = {k: getattr(self, k).detach().cpu() for k in ("pred", "succ", "proj")}
        return {"model": _torch_blob(weights), "optimizer": _torch_blob(self.opt.state_dict()),
                "scheduler": b"-", "scaler": b"-",
                "data_cursor": json.dumps({"step": self.step, "cursor": self.cursor, "epoch": self.epoch}).encode(),
                "lattice_ids": _torch_blob(self.order), "candidate_vocab_map": _torch_blob(self.vocab_map)}

    def load_blobs(self, blobs):
        import torch
        if not {"lattice_ids", "candidate_vocab_map"} <= set(blobs):
            raise cc.GateError("checkpoint lacks lattice_ids / candidate_vocab_map")
        if not torch.equal(_torch_unblob(blobs["candidate_vocab_map"]), self.vocab_map):
            raise cc.GateError("candidate_vocab_map differs from this lattice")
        weights = _torch_unblob(blobs["model"])
        with torch.no_grad():
            for k, v in weights.items():
                getattr(self, k).copy_(v)
        self.opt.load_state_dict(_torch_unblob(blobs["optimizer"]))
        self.order = _torch_unblob(blobs["lattice_ids"])
        for k, v in json.loads(blobs["data_cursor"]).items():
            setattr(self, k, v)

    def full_tensors(self) -> dict:
        out = {}
        for name, key in zip(TENSORS[:2], ("pred", "succ")):
            out[name] = self.base[key].clone()
            out[name][self.vocab_map] = getattr(self, key).detach().cpu()
        out[TENSORS[2]] = self.proj.detach().cpu()
        return out


# %%
def export_selector(out: Path, head: SelectorHead, manifest: dict, parity: dict) -> Path:
    tensors = head.full_tensors()
    vocab, rank = tensors[TENSORS[0]].shape
    layout = {"package": manifest["id"], "top_k": TOP_K, "selector_rank": rank, "vocab_size": vocab,
              "hidden_size": tensors[TENSORS[2]].shape[1], "dtype": "F32",
              "tensors": {n: list(t.shape) for n, t in tensors.items()},
              "hidden_projection_layout": "row-major [selector_rank, hidden_size], no bias",
              "score": "unary + sum_r(predecessor[prev] * (hidden_projection @ h) * successor[cand])",
              "trained_vocab_rows": len(head.vocab_map), "gguf_note": manifest["export"]["gguf_note"]}
    files = {"selector.safetensors": safetensors_bytes(
        {n: (list(t.shape), _tensor_bytes(t)) for n, t in tensors.items()}),
        "projection_layout.json": json.dumps(layout, indent=1, sort_keys=True).encode()}
    digests = {}
    for name, data in files.items():
        cc.write_atomic(out / name, data)
        digests[name] = hashlib.sha256(data).hexdigest()
        if cc.sha256_file(out / name) != digests[name]:
            raise cc.GateError(f"readback mismatch: {name}")
    cc.write_atomic(out / "SHA256SUMS", "".join(f"{d}  {n}\n" for n, d in digests.items()).encode())
    lv = manifest["local_validation"]
    receipt = {"package": manifest["id"], "sha256": digests, "colab_parity": parity, "parity_mismatches": None,
               "checklist": [{"check": c, "result": None} for c in lv["checklist"]],
               "receipts": [{f: None for f in lv["receipt_fields"]} | {"device": d} for d in lv["devices"]]}
    path = out / "selector.validation.json"
    cc.write_atomic(path, json.dumps(receipt, indent=1).encode())
    return path


def train_selector_with_checkpoints(base: dict, lattice: dict, parity_records: list[dict], root: Path,
                                    manifest: dict, total_steps: int | None = None, device: str = "cpu",
                                    target: str = "qwen4_35b_a3b", session_age_s: float = 0.0) -> dict:
    """Parity gate, then fit with Drive checkpoint/resume; export once the fit is COMPLETE."""
    parity = verify_offline_server_parity(parity_records)   # hard gate: nothing is fitted before this
    cfg = manifest["selector"]
    head = SelectorHead(base, lattice, cfg, device)

    def digest(tensors, keys):
        h = hashlib.sha256()
        for k in keys:
            t = tensors[k]
            h.update(f"{k}{tuple(t.shape)}{t.dtype}".encode())
            h.update(_tensor_bytes(t))
        return h.hexdigest()

    binding = {"target": target, "base": digest(base, TENSORS), "lattice": digest(lattice, LATTICE_KEYS),
               "parity": hashlib.sha256(json.dumps(parity_records, sort_keys=True).encode()).hexdigest(),
               "config": {k: cfg[k] for k in ("gamma", "lr", "weight_decay", "batch_size", "seed")}}
    status = cc.run_session(head, cc.CheckpointStore(root / "ckpt", binding),
                            cfg["total_steps"] if total_steps is None else total_steps,
                            manifest["budget_g4h"]["ceiling_g4h"], session_age_s=session_age_s)
    export = export_selector(root / "export", head, manifest, parity) if status == "COMPLETE" else None
    return {"status": status, "export": export, "parity": parity, "head": head}


# %%
def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=TARGETS, default="qwen4_35b_a3b")
    ap.add_argument("--drafter-dir", help="HF drafter: config.json + *.safetensors")
    ap.add_argument("--lattice", help=f"torch.save dict of tensors {LATTICE_KEYS}")
    ap.add_argument("--parity-records", help="JSONL: draft_tokens, target_tokens, live_accepted_count")
    ap.add_argument("--drive-root", help="default: MyDrive/colab_runs/selector-fit/<target>")
    ap.add_argument("--allow-legacy-27b", action="store_true")
    ap.add_argument("--target-model", help="auto-capture: HF id/dir or module:factory (default: manifest target)")
    ap.add_argument("--capture-prompts", help="auto-capture: JSONL prompts (used when --lattice/--parity-records "
                                              "are omitted)")
    ap.add_argument("--drafter-id", help="auto-capture: drafter HF dir, DFlash2 GGUF or Hub id "
                                         "(default: manifest target.drafter_id)")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-anchors-per-prompt", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--total-steps", type=int, help="override manifest selector.total_steps")
    ap.add_argument("--profile-override", action="append", default=[],
                    help="model_profile.yaml dotted key=value override (auto-capture geometry)")
    return ap.parse_args(argv)


def preflight(args) -> dict:
    """No-throwaway rule: the retiring 27B target or drafter needs --allow-legacy-27b."""
    m = json.loads(MANIFEST.read_text())
    tgt = m["target"]
    chosen = tgt["fallback"] if args.target == FALLBACK else tgt
    ids = [chosen["model_id"], chosen["drafter"]]
    for spec in (getattr(args, "drafter_id", None), getattr(args, "target_model", None)):
        if spec and "27b" in spec.lower():
            ids.append(spec)
    if args.drafter_dir:   # a 27B drafter must not slip in under the Qwen4 target
        config = Path(args.drafter_dir) / "config.json"
        seen = args.drafter_dir + (config.read_text() if config.exists() else "")
        if "qwen3.8-27b" in seen.lower():
            ids.append(args.drafter_dir)
            if "27b" not in args.drafter_dir.lower():
                ids.append("config.json names Qwen3.8-27B")
    cc.check_target(ids, args.allow_legacy_27b)
    return m


def auto_capture(args, m: dict, root: Path) -> dict:
    """Capture lattice + parity records with df2_colab_trainer (real target + DF2Drafter forwards) and point
    args.drafter_dir / --lattice / --parity-records at them. The gates in main() still run afterwards."""
    if not args.capture_prompts:
        raise cc.GateError("--lattice/--parity-records omitted: auto-capture needs --capture-prompts")
    import df2_colab_trainer as dct
    tgt = m["target"]["fallback"] if args.target == FALLBACK else m["target"]
    profile_name = "qwen38_27b" if args.target == FALLBACK else args.target
    prof = dct.load_profile(profile_name, args.profile_override)
    cap = root / "capture"
    if not args.drafter_dir:
        spec = args.drafter_id or tgt.get("drafter_id") or tgt["drafter"]
        args.drafter_dir = str(dct.load_or_capture_warm_start(spec, cap / "drafter-hf", block_size=8))
    print(verify_candidate_lattice_preflight(drafter_geometry(Path(args.drafter_dir)), args.target))
    model, tok = dct.load_target_model(args.target_model or tgt["model_id"], args.device)
    drafter = dct.load_drafter(args.drafter_dir, model, profile_name=profile_name, block_size=8,
                               device=args.device, profile_overrides=args.profile_override)
    geometry = dct.capture_selector_lattice_and_parity(
        model, drafter, dct.read_prompts(args.capture_prompts, tok), prof.target["target_layer_ids"],
        cap / "lattice.pt", cap / "parity.jsonl", block_size=8, top_k=TOP_K, tap_source=prof.tap_source,
        device=args.device, hc_streams=int(prof.target.get("hc_streams", 1)), max_new_tokens=args.max_new_tokens,
        max_anchors_per_prompt=args.max_anchors_per_prompt, eos_token_id=prof.target.get("eos_token_id"),
        hidden_size=int(prof.target["hidden_size"]))
    del model, drafter
    __import__("gc").collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    args.lattice, args.parity_records = geometry["lattice"], geometry["parity"]
    cc.write_atomic(cap / "capture.json", json.dumps({k: v for k, v in geometry.items() if k != "tensor_names"},
                                                     indent=1).encode())
    return geometry


def main(argv=None) -> int:
    args = parse_args(argv)
    m = preflight(args)
    gpu = cc.require_colab()
    root = Path(args.drive_root or f"/content/drive/MyDrive/colab_runs/selector-fit/{args.target}")
    if not (args.lattice and args.parity_records):
        auto_capture(args, m, root)
    if not (args.drafter_dir and args.lattice and args.parity_records):
        raise cc.GateError("--drafter-dir, --lattice and --parity-records are required")
    drafter = Path(args.drafter_dir)
    print(verify_candidate_lattice_preflight(drafter_geometry(drafter), args.target))
    records = [json.loads(ln) for ln in Path(args.parity_records).read_text().splitlines() if ln.strip()]
    print(verify_offline_server_parity(records))
    import torch
    lattice = torch.load(args.lattice, map_location="cpu", weights_only=True)
    result = train_selector_with_checkpoints(load_base_selector(drafter), lattice, records, root, m,
                                             total_steps=args.total_steps, device=args.device, target=args.target,
                                             session_age_s=cc.vm_uptime_s())
    print(result["status"], result["export"], gpu)
    return 0


# %%
# In Colab: mount Drive, then main(["--capture-prompts", "prompts.jsonl"]) (auto-capture with the shipped
# df2_colab_trainer adapter), or main(["--drafter-dir", ..., "--lattice", ..., "--parity-records", ...]).
if __name__ == "__main__" and "ipykernel" not in sys.modules:
    sys.exit(main())
