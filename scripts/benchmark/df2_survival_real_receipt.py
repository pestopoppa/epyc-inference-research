"""Generate the held-out aggregate survival replay and LiteTree receipt."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from scripts.benchmark.df2_survival_cutoff_replay import expected_tokens
from scripts.benchmark.solospec_litetree_fixture import HEAD_DIR, fixture, gate, sample_root

ROOT = Path(__file__).resolve().parents[2]
MT_LOG = Path("/mnt/raid0/llm/tmp/s2-ks-q38fn-mtp-depth-48t")
ABBA = ROOT / "data/s2-dec25-dspark-anchor-20261225/DSPARK-ANCHOR-STRIDED-VIEW-1-cpu-48t-abba.json"
TAP = ROOT / "data/dec8-intake/QWEN4-DFLASH-TAP-SOURCE-1-ZEN5-27094716a.json"
OUT = ROOT / "data/s2-dec25-df2-survival-litetree-20261225/DF2-SURVIVAL-LITETREE-REAL-RECEIPT"
DEPTHS = (1, 2, 3, 5)


def counts(rows):
    tokens = sum(r["tokens_predicted"] for r in rows)
    accepted = sum(r["draft_n_accepted"] for r in rows)
    return tokens, tokens - accepted, sum(r["predicted_ms"] for r in rows)


def fit(train):
    """Fit monotone survival to accepted-token moments, weighted by accounting cycles."""
    design = np.arange(1, max(DEPTHS) + 1) <= np.array(DEPTHS)[:, None]
    totals = [counts([r for r in train if r["depth"] == d]) for d in DEPTHS]
    tokens, cycles, ms = np.array(totals).T
    mean_accepted = tokens / cycles - 1
    weights = cycles / cycles.sum()

    def residual(survival):
        return design @ survival - mean_accepted

    result = minimize(
        lambda s: np.dot(weights, residual(s) ** 2),
        np.linspace(0.8, 0.1, max(DEPTHS)),
        jac=lambda s: 2 * design.T @ (weights * residual(s)),
        bounds=[(0, 1)] * max(DEPTHS),
        constraints=[{"type": "ineq", "fun": lambda s: -np.diff(s)}],
        method="SLSQP",
        options={"ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, dict(zip(DEPTHS, ms / cycles, strict=True))


def select(survival, verify_ms, sunk_ms, *, include_zero=False):
    """Rank supported depths using packed positive costs and the depth-zero override."""
    costs = {d: sunk_ms + ms for d, ms in verify_ms.items()}
    if include_zero:
        costs[0] = sunk_ms
    if not costs or any(not np.isfinite(c) or c <= 0 for c in costs.values()):
        raise ValueError("Supported depths require positive finite cycle costs")
    return max(sorted(costs), key=lambda d: expected_tokens([1, *survival], d) / costs[d])


def metric(rows):
    tokens, cycles, ms = counts(rows)
    return {"committed": tokens, "cycles": cycles, "elapsed_ms": ms, "tok_cycle": tokens / cycles,
            "tok_cycle_fraction": str(Fraction(tokens, cycles)), "tok_second": 1000 * tokens / ms}


def evaluate(rows):
    chosen = []
    folds = []
    for prompt in sorted({r["prompt"] for r in rows}):
        train = [r for r in rows if r["prompt"] != prompt]
        held = [r for r in rows if r["prompt"] == prompt]
        survival, cost = fit(train)
        # Reparameterizing the observed totals into sunk and verify terms
        # leaves all positive-depth scores invariant. Zero is unmeasured.
        depth = select(survival, cost, sunk_ms=0)
        chosen.extend(r for r in held if r["depth"] == depth)
        folds.append({
            "held_out": prompt, "trained_on": sorted({r["prompt"] for r in train}),
            "depth": depth, "survival": survival.tolist(), "train_total_ms_per_cycle": cost,
            "held_out_by_depth": {d: metric([r for r in held if r["depth"] == d]) for d in DEPTHS},
        })
    policy = metric(chosen)
    fixed = {d: metric([r for r in rows if r["depth"] == d]) for d in DEPTHS}
    policy_rate = Fraction(policy["tok_cycle_fraction"])
    delta = {}
    for d, v in fixed.items():
        diff = policy_rate - Fraction(v["tok_cycle_fraction"])
        delta[d] = {"fraction": str(diff), "decimal": float(diff)}
    return {"folds": folds, "policy": policy, "fixed": {**fixed, 7: None},
            "delta_tok_cycle": {**delta, 7: None}}


def round_values(value):
    if isinstance(value, dict):
        return {key: round_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [round_values(item) for item in value]
    return round(float(value), 6) if isinstance(value, (float, np.floating)) else value


def receipt(source):
    raw = json.loads(source.read_text())["runs"]
    rows = [
        dict(row, depth=run["depth"], arm=arm)
        for arm, run in raw.items() for row in run["rows"]
        if (arm, row["prompt"]) != ("d5_r1", "chat_arch")
    ]
    arms = json.loads(ABBA.read_text())["qwen4_dflash2_48t_abba"]["arms"]
    qwen4 = {p: metric([arm[p] for arm in arms.values()]) for p in arms["A1"]}
    tap = json.loads(TAP.read_text())["arms"]["old_dflash"]["prompts"]
    qwen4_d7 = {p: {"committed": row["n"], "accepted": row["accepted"],
                   "drafted": row["draft_n"], "logged_mean_len": row["mean_len"],
                   "tok_cycle_fraction": str(Fraction(row["n"], row["n"] - row["accepted"]))}
                for p, row in tap.items()}
    prob, ids, special, config, weights = fixture()
    end, im_end, pad = (special[name] for name in ("<|endoftext|>", "<|im_end|>", "<|fim_pad|>"))
    boundary = {str(t): list(gate([int(ids[0, 3]), t, 42], {end, im_end}, {pad}, 3))
                for t in (end, im_end, pad)}
    with (HEAD_DIR / "litetree_head.gguf").open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return round_values({
        "task": "DF2-SURVIVAL-CUTOFF-AND-REPLAY-1",
        "litetree": {
            "checkpoint": "nvidia/Qwen3.8-27B-SoloSpec", "gguf_sha256": digest,
            "config": config, "tensor_shapes": {name: list(w.shape) for name, w in weights.items()},
            "probe_seed": 4053, "probe_source": "Qwen3.8-27B-Q8_0 real embedding rows",
            "none_probability": [float(prob[j, s, -1]) for j, s in [(0, 20), (1, 0), (30, 20)]],
            "root_draws_seeds_0_to_11": [sample_root(prob, ids, s) for s in range(12)],
            "token_ids": special, "boundary_outputs": boundary,
        },
        "method": {
            "cycle": "Aggregate decode accounting uses committed minus accepted. It includes target-only cycles and the initial token.",
            "survival": "Monotone moment fit from nominal depth arms. Short proposals and terminal accounting are folded into the effective curve. The split between S(4) and S(5) is underdetermined.",
            "cost": "Positive-depth decode wall time per accounting cycle estimates total c[d] = T_sunk + T_v(d). d0_sunk = T_sunk is unmeasured.",
            "excluded": "Cold first d5 run for chat_arch. Depths 0 and 7 lack matched MTP arms.",
            "scope": "Prompt-level offline policy replay. Per-cycle prefixes, confidence and isolated stage costs are unavailable.",
        },
        "sources": {"mtp_raw": str(source), "qwen4": str(ABBA.relative_to(ROOT))},
        "mtp_rows": rows,
        "mtp_held_out": evaluate(rows),
        "qwen4_dflash2": {
            "nominal_n_max": 3, "arms": arms, "per_prompt": qwen4,
            "external_d7": {"source": str(TAP.relative_to(ROOT)), "threads": 18,
                            "per_prompt": qwen4_d7},
            "delta_tok_cycle": None,
            "reason": "ABBA toggles anchor implementation at one depth. The external d7 CPU arm used 18 threads, another kernel and different prompts. It supplies acceptance evidence without a paired depth delta.",
        },
    })


def markdown(result):
    mtp = result["mtp_held_out"]
    lines = [
        "# DF2 survival and LiteTree empirical receipt", "",
        "## Q38FN MTP leave-one-prompt-out replay", "",
        "The policy selected depths " + ", ".join(
            f"{f['depth']} for {f['held_out']}" for f in mtp["folds"]
        ) + ".", "",
        "| Arm | Committed | Accounting cycles | Committed tok/cycle | Policy minus fixed | Decode tok/s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm, row in [("Policy", mtp["policy"]), *mtp["fixed"].items()]:
        if row is None:
            lines.append(f"| {arm} | — | — | Unmeasured | — | — |")
        else:
            delta = mtp["delta_tok_cycle"].get(arm, {}).get("fraction", "—")
            lines.append(f"| {arm} | {row['committed']} | {row['cycles']} | "
                         f"{row['tok_cycle']:.6f} | {delta} | {row['tok_second']:.6f} |")
    lines.extend(["", *result["method"].values(), "", "## Qwen4 DFlash2 CPU ABBA", ""])
    for prompt, row in result["qwen4_dflash2"]["per_prompt"].items():
        lines.append(f"- {prompt} at nominal depth 3 yielded {row['tok_cycle_fraction']} committed tok/accounting cycle.")
    for prompt, row in result["qwen4_dflash2"]["external_d7"]["per_prompt"].items():
        lines.append(f"- {prompt} in the external depth-7 arm yielded {row['tok_cycle_fraction']} committed tok/accounting cycle.")
    lines.extend(["", result["qwen4_dflash2"]["reason"], "", "## SoloSpec LiteTree", "",
                  "The FP32 CPU probe uses all 17 converted checkpoint tensors and embedding rows "
                  "from the local Q8 target. It exercises the learned none class, seeded root draws, "
                  "and shared EOS and FIM-mask output gating.",
                  "", "None probabilities at row/slot (0,20), (1,0), and (30,20) were "
                  + ", ".join(f"{p:.6f}" for p in result["litetree"]["none_probability"]) + ".",
                  "", "This fixture uses embedding probes and a categorical test sampler. "
                  "Matched BF16 target hidden states, CUDA numerical parity, and end-to-end "
                  "autoregressive versus speculative seed parity remain unverified.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtp-summary", type=Path, default=MT_LOG / "q38fn_mtp_depth_48t_summary.json")
    args = parser.parse_args()
    result = receipt(args.mtp_summary)
    OUT.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    OUT.with_suffix(".md").write_text(markdown(result))
