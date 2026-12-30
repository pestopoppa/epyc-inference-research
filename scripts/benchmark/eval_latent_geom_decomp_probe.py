"""Offline geometry diagnostics. Only cached activation arrays and seeded controls."""

from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "data/eval_selfforge12b_latent_geom_probe"
TASK = "EVAL-LATENT-GEOM-PROBE-CPU-1"
TMP = Path("/mnt/raid0/llm/tmp")
SEED = 5121
TIE = 1e-4


def views(sentences, dtype=np.float64):
    """Each step contains its own nonempty [tokens, features] matrix."""
    rows = [np.asarray(x, dtype=dtype) for x in sentences]
    if not rows or any(x.ndim != 2 or not len(x) for x in rows):
        raise ValueError("expected nonempty sentences")
    return {
        "pooled": np.stack([x.mean(0) for x in rows]),
        "final_token": np.stack([x[-1] for x in rows]),
    }


def compare(a, b):
    if a is None or b is None:
        return None
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    c = float(np.clip(a @ b, -1, 1))
    # Stable even for almost identical axes, without a D x D allocation.
    return dict(abs_cos=abs(c), projector_fro=float(np.sqrt(2) * np.linalg.norm(a - c * b)))


def local(h, axis, pivots=None):
    d = np.diff(h, axis=0)
    proj = d @ axis
    orth = np.hypot.reduce(d - proj[:, None] * axis, axis=1)
    norm = np.hypot.reduce(d, axis=1)
    if pivots is None:
        pivots = ["unlabelled"] * len(d)
    if len(pivots) != len(d):
        raise ValueError("one pivot per retained edge")
    steps = [
        dict(
            pivot=p, parallel=float(abs(a)), orthogonal=float(o), ratio=float(o / n) if n else None
        )
        for p, a, o, n in zip(pivots, proj, orth, norm)
    ]
    bins = []
    for ids in np.array_split(np.argsort(-orth, kind="stable"), 10):
        bins.append(
            dict(
                n=len(ids),
                pivots=dict(Counter(pivots[i] for i in ids)),
                mean_orth=float(orth[ids].mean()) if len(ids) else None,
            )
        )
    ratios = [s["ratio"] for s in steps if s["ratio"] is not None]
    return dict(
        steps=steps,
        deciles_high_first=bins,
        zero_steps=len(d) - len(ratios),
        mean_ratio=float(np.mean(ratios)) if ratios else None,
        mean_orth=float(orth.mean()),
    )


def decompose(h, *, dtype=np.float64, exclude_anchor=False, pivots=None, eps=1e-12):
    """Return JSON metrics and the identifiable feature-space line, if any."""
    h = np.asarray(h, dtype=dtype)
    if h.ndim != 2 or not h.shape[1] or h.dtype not in (np.float32, np.float64):
        raise ValueError("expected [T,D] in float32 or float64")
    if exclude_anchor:
        h = h[:-1]
        if pivots is not None:
            pivots = pivots[:-1]
    t, d = h.shape
    m = dict(
        t=t,
        d=d,
        dtype=str(h.dtype),
        exclude_anchor=exclude_anchor,
        short_chain=t < 3,
        rank=None,
        eligible=False,
        main_only=False,
        local=None,
    )
    if not np.isfinite(h).all():
        return dict(m, status="nonfinite_input"), None
    if t < 2:
        return dict(m, status="short_chain", rank=0), None
    with np.errstate(over="ignore", invalid="ignore"):
        x = h - h.mean(0)
        if not np.isfinite(x).all():
            return dict(m, status="nonfinite_center"), None
        if np.all(h == h[0]):
            return dict(m, status="degenerate", rank=0), None
        _, s, v = np.linalg.svd(x, full_matrices=False)
        tol = max(x.shape) * np.finfo(x.dtype).eps * float(s[0])
        r = min(t - 1, int((s > tol).sum()))
        lam = s[:r] ** 2
        total = float(lam.sum(dtype=np.float64)) if np.isfinite(lam.sum()) else np.inf
    if not np.isfinite(total) or not np.isfinite(s).all():
        return dict(m, status="nonfinite_denominator"), None
    if not total or (lam == 0).any():
        return dict(m, status="degenerate" if not r else "underflow", rank=r), None

    def entropy(w):
        p = w.astype(float) / w.astype(float).sum()
        return float(-p @ np.log(p))

    a, b = float(lam[0]), float(lam[1]) if r > 1 else 0.0
    tied = r > 1 and float(s[0] - s[1]) <= TIE * float(s[0])
    er = entropy(lam[1:]) if r > 1 else None
    full = entropy(lam)
    axis = None if tied else v[0]
    ratio = a / (b + eps)
    if not np.isfinite(ratio):
        return dict(m, status="nonfinite_ratio", rank=r), None
    m.update(
        status="near_tie" if tied else "ok",
        eligible=not tied,
        near_tie=tied,
        rank=r,
        residual_rank=r - 1,
        main_only=r == 1,
        s=s[:r].tolist(),
        eigenvalues=lam.tolist(),
        rho_1=a / total,
        gap_ratio=(a - b) / total,
        lambda_ratio=ratio,
        h_full=full,
        k_star=float(np.exp(full)),
        h_res=er,
        h_res_normalized=float(er / np.log(r - 1)) if r > 2 else None,
        k_eff_res=float(np.exp(er)) if r > 1 else 0.0,
    )
    if axis is not None:
        m["local"] = local(h, axis, pivots)
    return m, axis


def permutation(h, seed=SEED):
    order = np.random.default_rng(seed).permutation(len(h))
    a, _ = decompose(h)
    if not a["eligible"]:
        raise ValueError(a["status"])
    b, _ = decompose(np.asarray(h)[order])
    return dict(
        order=order.tolist(),
        max_eigen_delta=float(np.max(np.abs(np.array(a["eigenvalues"]) - b["eigenvalues"]))),
        original=a["local"]["mean_orth"],
        shuffled=b["local"]["mean_orth"],
        ratio_before=a["local"]["mean_ratio"],
        ratio_after=b["local"]["mean_ratio"],
    )


def speckl(student, teacher, speckl_beta=0.0, eps=1e-12):
    """Equations 8–13. Return raw KL and the weighted contribution separately."""
    import torch

    if (
        any(
            x.device.type != "cpu" or x.ndim != 2 or x.dtype not in (torch.float32, torch.float64)
            for x in (student, teacher)
        )
        or student.shape[1] != teacher.shape[1]
    ):
        raise ValueError("expected CPU float matrices with shared feature space")
    reference = teacher.detach().numpy()
    m, u = decompose(reference, dtype=reference.dtype)
    if u is None:
        raise ValueError(m["status"])
    axis = torch.as_tensor(u, dtype=student.dtype)
    x = student - student.mean(0)
    energy = x.square().sum()
    if not torch.isfinite(energy) or energy <= 0 or torch.all(student == student[0]):
        raise ValueError("undefined student variance")
    z = x @ axis
    mass = z.square().sum() / energy
    rho = m["rho_1"]
    main = rho * (np.log(rho) - mass.clamp_min(eps).log())
    n = m["residual_rank"]
    residual = student.new_zeros(())
    if n:
        values = torch.linalg.svdvals(x - z[:, None] * axis)[:n].square() / energy
        values = torch.nn.functional.pad(values, (0, n - len(values)))
        target = sum(m["eigenvalues"][1:]) / sum(m["eigenvalues"]) / n
        residual = target * (np.log(target) - values.clamp_min(eps).log()).sum()
    raw = main + residual
    return dict(
        loss=speckl_beta * raw,
        raw=raw,
        main=main,
        residual=residual,
        main_only=not n,
        student_mass=mass,
        teacher_mass=rho,
    )


def controls():
    rng = np.random.default_rng(SEED)
    t = np.arange(21, dtype=float) - 10
    labels = ["transition" if i % 5 == 2 else "inference" for i in range(20)]
    y = np.cumsum(
        [0] + [(-1) ** (i // 5) * 3 if p == "transition" else 0.05 for i, p in enumerate(labels)]
    )
    h = np.column_stack([t, y, np.sin(t) * 0.12])
    base, u = decompose(h, pivots=labels)
    axes = [
        decompose(template + rng.normal(0, 0.25, h.shape))[1]
        for template in (h, h[:, [1, 0, 2]])
        for _ in range(8)
    ]
    pairs = [
        (i // 8 == j // 8, compare(axes[i], axes[j])["abs_cos"])
        for i, j in combinations(range(16), 2)
    ]
    means = {
        p: float(np.mean([s["ratio"] for s in base["local"]["steps"] if s["pivot"] == p]))
        for p in set(labels)
    }
    filler = np.insert(h, 10, [[0, 0, 40]], axis=0)
    wrong = h.copy()
    wrong[12:, 0] += 2
    sentences = [np.stack([row + [0, 0.1 * i, 0], row]) for i, row in enumerate(h)]
    pooled = views(sentences)["pooled"]
    import torch

    loss = speckl(torch.tensor(pooled), torch.tensor(h))
    return dict(
        seed=SEED,
        template={
            key: float(np.mean([c for same, c in pairs if same == flag]))
            for key, flag in (("within", True), ("between", False))
        },
        pivot_mean_ratio=means,
        trajectory=base,
        permutation=permutation(h),
        filler=compare(u, decompose(filler)[1]),
        arithmetic_error=compare(u, decompose(wrong)[1]),
        pooled_vs_final=compare(u, decompose(pooled)[1]),
        speckl={k: float(v) if torch.is_tensor(v) else v for k, v in loss.items()},
    )


def summarize(chains):
    """Equal chain weights. Keep two-point lines out of aggregate geometry."""
    counts = Counter()
    values = []
    for h in chains:
        m, _ = decompose(h)
        counts["short_chain" if m["short_chain"] else m["status"]] += 1
        if not m["short_chain"] and m["eligible"]:
            values.append(
                [m["rho_1"], m["gap_ratio"], m["k_star"], m["k_eff_res"], m["local"]["mean_ratio"]]
            )
    keys = ["rho_1", "gap_ratio", "k_star", "k_eff_res", "local_ratio"]
    return dict(
        counts=dict(counts),
        n=sum(counts.values()),
        means=dict(zip(keys, np.mean(values, axis=0).tolist())) if values else None,
    )


def run():
    colab = TMP / "colab_results"
    act = colab / "act_probe_deadend_screen"
    files = {}

    def read(path):
        with path.open("rb") as f:
            files[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
        return np.load(path, allow_pickle=False)

    arc = {}
    with read(TMP / "arc_1_0_pt_reference_rows.npz") as data:
        for i in range(12):
            h = data[f"fp32_{i}"]
            m, u = decompose(h)
            b, v = decompose(data[f"bf16_{i}"])
            arc[str(i)] = dict(fp32=m, bf16=b, agreement=compare(u, v))
    taps = [10, 19, 28, 37]
    with read(act / "phase2_qwen4_deadend.npz") as data:
        x, ids, turn = data["X_layers"], data["traj"], data["turn"]
        chains = []
        for i in np.unique(ids):
            ix = np.flatnonzero(ids == i)
            ix = ix[np.argsort(turn[ix])]
            if not np.array_equal(turn[ix], np.arange(1, len(ix) + 1)):
                raise ValueError("invalid turn order")
            chains.append(x[ix])
        turns = {str(layer): summarize(c[:, j] for c in chains) for j, layer in enumerate(taps)}
        example = chains[list(np.unique(ids)).index(1)][:, -1]
        m, u = decompose(example)
        low, v = decompose(example, dtype=np.float32)
        sample = dict(
            traj=1,
            layer=37,
            fp64=m,
            fp32=low,
            agreement=compare(u, v),
            permutation=permutation(example),
            drop_last=decompose(example, exclude_anchor=True)[0],
        )
    depth = {}
    for name, key in [
        ("phase1_qwen4_pregen", "X_layers"),
        ("phase3_second_translatent", "Xt_layers"),
    ]:
        with read(act / f"{name}.npz") as data:
            depth[name] = summarize(data[key])
    with read(colab / "platonic-recall-screen/attempt2/activations.npz") as data:
        for group in ("A_cal", "B_cal", "H_eval"):
            depth[group] = summarize(
                np.stack([data[f"{group}_L{i}"] for i in (20, 24, 28, 32, 36)], axis=1)
            )
    with read(colab / "latent_rotation_steer_phase0a/phase0a_vectors_L24.npz") as data:
        shapes = {k: list(data[k].shape) for k in data.files}
    inventory = dict(
        sha256=files,
        latent_steer_L24_contrasts=shapes,
        searched=[
            "scripts",
            "data",
            "/mnt/raid0/llm/epyc-orchestrator",
            str(TMP),
            "/mnt/raid0/llm/artifacts",
            "/mnt/raid0/llm/artifacts-df25",
            "/mnt/raid0/llm/data",
        ],
        gaps=[
            "No raw multi-sentence ESC or PreCogKV hidden chains located",
            "No paired sentence-pooled and final-token captures or answer-anchor labels",
            "No compute_kstar definition located. L24 contrast vectors lack ordered steps",
        ],
        exclusions=[
            "ESC-QSA-VERBATIM-SLICE-SCREEN-1.json: provenance blocked",
            "qsa_wave6_captures and aquakv_hybrid_probe_qwen4: attention projections/scores",
            "qwen4_dflash_tap_20261208 and torchspec_v2_df2_replay: logs/receipts",
            "artifacts-df25/dflash2_route_capture_20260828: responses and server logs",
        ],
    )
    result = dict(
        task=TASK,
        schema=1,
        trace_inventory=inventory,
        controls=controls(),
        real=dict(
            arc_message_end=arc,
            qwen4_final_token_by_turn=turns,
            turn_count=len(x),
            example=sample,
            depth_only=depth,
        ),
        speckl_beta=0.0,
        diagnostic_only=True,
    )
    payload = json.dumps(result, sort_keys=True, allow_nan=False, indent=1) + "\n"
    if len(payload.encode()) >= 500000:
        raise ValueError("receipt too large")
    OUT.mkdir(exist_ok=True)
    (OUT / f"{TASK}.json").write_text(payload)


if __name__ == "__main__":
    run()
