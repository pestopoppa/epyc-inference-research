"""DF2-SURVIVAL-CUTOFF-AND-REPLAY-1 offline zero-GPU prep.

Four pure-Python modules (no GPU, no llama.cpp edits):
  1. SurvivalCalibrator   -- held-out (depth, concurrency) survival curves, KM + isotonic, leakage-rejecting split.
  2. SpecFit policies     -- sunk-cost-preserving rate argmax vs naive marginal-only stopping.
  3. rs_replay guard      -- chain-only enablement; hard reject on tree / AK-DTREE ubatches; qwen4exp PLE parity gate.
  4. LiteTree fixture     -- SoloSpec stop/control/seed parity validator.

Source anchors (llama.cpp @ b50185a545b9a21511a828424ae4be5f69121d56) are listed in CITATIONS and
are verified programmatically by the test suite via `git show`.
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

LLAMA_REV = "b50185a545b9a21511a828424ae4be5f69121d56"

# (path, line, substring that must appear on that exact line at LLAMA_REV)
CITATIONS: list[tuple[str, int, str]] = [
    ("common/speculative.cpp", 1738, "SpecFit O(K) (<1 us) lossless adaptive depth stopper"),
    ("common/speculative.cpp", 1757, "specfit_costs = { 1.00f, 1.38f"),
    ("common/speculative.cpp", 1759, "d=0 sunk DSpark draft latency"),
    ("common/speculative.cpp", 1765, "specfit_d0_sunk = llama_specfit_parse_d0_sunk"),
    ("common/speculative.cpp", 2776, "d_limit = llama_specfit_select_depth("),
    ("src/llama-sync-plan.h", 88, "static inline int32_t llama_specfit_select_depth("),
    ("src/llama-sync-plan.h", 111, "surv = cumulative_product ? (surv * p) : p;"),
    ("src/llama-sync-plan.h", 115, "(d == 0 ? (double) d0_sunk_draft_cost : 0.0)"),
    ("src/llama-memory-recurrent.cpp", 422, "rs_replay: r is the conv history"),
    ("src/llama-memory-recurrent.cpp", 428, "const uint32_t n_rows = mem_size * (this->rs_replay ? 1 : 1 + n_rs_seq);"),
    ("src/llama-memory-recurrent.cpp", 443, "[RS-REPLAY] F32 logs always"),
    ("src/llama-memory-recurrent.cpp", 459, "ple_conv_state()/n_win_p*(n_win_p + n_pend)"),
    ("src/llama-memory-recurrent.cpp", 1245, "if (ubatch.parent) {"),
    ("src/llama-memory-recurrent.cpp", 1248, "GGML_ASSERT(!rs_replay && \"[RS-REPLAY] tree ubatches need snapshot slots"),
    ("src/llama-memory-recurrent.cpp", 1259, "if (rs_replay) {"),
    ("src/llama-memory-recurrent.cpp", 1265, "cell.snap_valid = ubatch.parent ? 0"),
    ("src/models/qwen4exp.cpp", 1859, "if (cparams.rs_replay) {"),
    ("src/models/qwen4exp.cpp", 1860, "return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);"),
]


# ----------------------------------------------------------------------------------------------
# 1. Survival calibrator
# ----------------------------------------------------------------------------------------------
class LeakageError(ValueError):
    pass


@dataclass(frozen=True)
class Round:
    """One verification round: drafted `depth` tokens at `concurrency`, `accepted` of them survived."""
    group: str          # prompt-group key (split unit)
    concurrency: int
    depth: int          # drafted tokens (censoring horizon)
    accepted: int       # 0..depth

    def __post_init__(self):
        if not (0 <= self.accepted <= self.depth) or self.depth < 1 or self.concurrency < 1:
            raise ValueError(f"invalid round {self}")


def split_key(group: str, salt: str) -> float:
    h = hashlib.sha256(f"{salt}:{group}".encode()).hexdigest()
    return int(h[:15], 16) / float(16 ** 15)


def split_rounds(rounds: Sequence[Round], salt: str, heldout_frac: float = 0.3
                 ) -> tuple[list[Round], list[Round]]:
    if not 0.0 < heldout_frac < 1.0:
        raise ValueError("heldout_frac must be in (0,1)")
    tr, ho = [], []
    for r in rounds:
        (ho if split_key(r.group, salt) < heldout_frac else tr).append(r)
    assert_no_leakage(tr, ho)
    return tr, ho


def assert_no_leakage(train: Iterable[Round], heldout: Iterable[Round]) -> None:
    tg = {r.group for r in train}
    hg = {r.group for r in heldout}
    both = tg & hg
    if both:
        raise LeakageError(f"prompt groups in both train and held-out: {sorted(both)[:5]}")
    if not tg or not hg:
        raise LeakageError("train and held-out must both be non-empty")


def pava_nonincreasing(y: Sequence[float], w: Sequence[float]) -> list[float]:
    """Weighted isotonic regression enforcing a non-increasing sequence."""
    blocks: list[list[float]] = []  # [value, weight, count]
    for yi, wi in zip(y, w):
        blocks.append([yi, max(wi, 1e-12), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    out: list[float] = []
    for v, _, c in blocks:
        out.extend([v] * int(c))
    return out


def kaplan_meier(rounds: Sequence[Round], kmax: int) -> tuple[list[float], list[int]]:
    """S[d] = P(accepted >= d), d=0..kmax, right-censored at each round's drafted depth.

    Hazard at position d (1-based): among rounds that drafted >= d and accepted >= d-1 (at risk),
    fraction rejected at d (accepted == d-1).
    """
    surv = [1.0]
    at_risk_counts = [len(rounds)]
    s = 1.0
    for d in range(1, kmax + 1):
        at_risk = [r for r in rounds if r.depth >= d and r.accepted >= d - 1]
        n = len(at_risk)
        if n == 0:
            surv.append(s)  # carried forward; weight 0 in isotonic step
            at_risk_counts.append(0)
            continue
        fails = sum(1 for r in at_risk if r.accepted == d - 1)
        s *= 1.0 - fails / n
        surv.append(s)
        at_risk_counts.append(n)
    return surv, at_risk_counts


class SurvivalCalibrator:
    """Per-concurrency KM survival over depth, isotonically smoothed, fitted ONLY on train rounds."""

    def __init__(self, kmax: int):
        self.kmax = kmax
        self.curves: dict[int, list[float]] = {}
        self._train_groups: set = set()

    def fit(self, train: Sequence[Round]) -> SurvivalCalibrator:
        if not train:
            raise ValueError("empty train set")
        self._train_groups = {r.group for r in train}
        by_c: dict[int, list[Round]] = {}
        for r in train:
            by_c.setdefault(r.concurrency, []).append(r)
        for c, rs in by_c.items():
            s, n = kaplan_meier(rs, self.kmax)
            self.curves[c] = pava_nonincreasing(s, [float(max(x, 0)) for x in n])
        return self

    def survival(self, concurrency: int) -> list[float]:
        if not self.curves:
            raise RuntimeError("not fitted")
        if concurrency in self.curves:
            return list(self.curves[concurrency])
        # nearest fitted concurrency, ties -> higher (more conservative: survival assumed not better)
        c = min(self.curves, key=lambda k: (abs(k - concurrency), -k))
        return list(self.curves[c])

    def evaluate(self, heldout: Sequence[Round]) -> dict[int, float]:
        """Mean absolute error between fitted curve and held-out KM, per concurrency. Rejects leakage."""
        leaked = self._train_groups & {r.group for r in heldout}
        if leaked:
            raise LeakageError(f"held-out groups seen in fit: {sorted(leaked)[:5]}")
        by_c: dict[int, list[Round]] = {}
        for r in heldout:
            by_c.setdefault(r.concurrency, []).append(r)
        out = {}
        for c, rs in by_c.items():
            s_ho, n_ho = kaplan_meier(rs, self.kmax)
            s_fit = self.survival(c)
            pts = [(abs(a - b)) for a, b, n in zip(s_fit, s_ho, n_ho) if n > 0]
            out[c] = sum(pts) / len(pts)
        return out


# ----------------------------------------------------------------------------------------------
# 2. SpecFit stopping: sunk-cost-preserving vs naive marginal
# ----------------------------------------------------------------------------------------------
def expected_tokens(surv: Sequence[float], k: int) -> float:
    """E[tokens committed | verify k drafts] = 1 (bonus/target token) + sum_{d=1..k} S(d)."""
    return 1.0 + sum(surv[1:k + 1])


def throughput(surv: Sequence[float], k: int, t_sunk: float, t_verify: Sequence[float]) -> float:
    return expected_tokens(surv, k) / (t_sunk + t_verify[k])


def _check(surv, t_verify, t_sunk, kmax):
    if len(surv) < kmax + 1 or len(t_verify) < kmax + 1:
        raise ValueError("survival / verify tables must cover d=0..kmax")
    if not (math.isfinite(t_sunk) and t_sunk >= 0):
        raise ValueError("t_sunk must be finite and >= 0")
    for t in t_verify[:kmax + 1]:
        if not (math.isfinite(t) and t > 0):
            raise ValueError("verify costs must be finite and > 0 (fail-closed, mirrors llama_specfit_costs_valid)")
    for s in surv[:kmax + 1]:
        if not (0.0 <= s <= 1.0):
            raise ValueError("survival must lie in [0,1]")


def sunk_cost_stop(surv: Sequence[float], t_verify: Sequence[float], t_sunk: float,
                   kmax: int, n_min: int = 0) -> int:
    """Global argmax_k E[k]/(T_sunk + T_verify(k)); ties -> shallowest (matches strict '>' in C++).

    For DFlash2 the whole block is drafted in one forward before any confidence exists, so T_sunk
    is paid at EVERY depth (not only d=0 as in llama-sync-plan.h:115 for DSpark, whose d>=1 table
    entries already fold the draft in).
    """
    _check(surv, t_verify, t_sunk, kmax)
    lo = max(0, min(n_min, kmax))
    best_k, best_r = lo, -1.0
    for k in range(lo, kmax + 1):
        r = throughput(surv, k, t_sunk, t_verify)
        if r > best_r:
            best_r, best_k = r, k
    return best_k


def marginal_only_stop(surv: Sequence[float], t_verify: Sequence[float], kmax: int,
                       n_min: int = 0) -> int:
    """Naive rule: ignore sunk draft cost, extend while the next step's own marginal yield
    S(k+1)/(T_verify(k+1)-T_verify(k)) beats the current verify-only rate; stop at first failure."""
    _check(surv, t_verify, 0.0, kmax)
    k = max(0, min(n_min, kmax))
    while k < kmax:
        dt = t_verify[k + 1] - t_verify[k]
        cur = expected_tokens(surv, k) / t_verify[k]
        marg = surv[k + 1] / dt if dt > 0 else math.inf
        if marg <= cur:
            break
        k += 1
    return k


def reference_select_depth(probs: Sequence[float], n_min: int, step_costs: Sequence[float],
                           cumulative: bool = True, d0_sunk: float = 0.0) -> int:
    """Bit-faithful Python port of llama_specfit_select_depth (llama-sync-plan.h:88-124)."""
    K = len(probs)
    if len(step_costs) < K + 1 or not (math.isfinite(d0_sunk) and d0_sunk >= 0):
        return -1
    if any(not (math.isfinite(c) and c > 0) for c in step_costs[:K + 1]):
        return -1
    lo = max(0, min(n_min, K))
    best_rate, best_d, e, s = -1.0, lo, 1.0, 1.0
    for d in range(K + 1):
        if d > 0:
            pf = probs[d - 1]
            p = min(max(pf, 0.0), 1.0) if math.isfinite(pf) else 0.0
            s = s * p if cumulative else p
            e += s
        if d >= lo:
            rate = e / (step_costs[d] + (d0_sunk if d == 0 else 0.0))
            if rate > best_rate:
                best_rate, best_d = rate, d
    return best_d


def dflash2_costs_as_specfit_table(t_verify: Sequence[float], t_sunk: float) -> tuple[list[float], float]:
    """Map DFlash2 (sunk block draft at every depth) onto the existing SpecFit API.

    Existing kernel adds d0_sunk only at d=0, so the equivalent table is c[d] = T_sunk + T_verify(d) for
    d>=1 and c[0] = T_verify(0) with d0_sunk = T_sunk. Proves the extension needs no C++ formula change,
    only a correct table; a table built from verify-only latencies silently drops the sunk cost.
    """
    table = [t_verify[0]] + [t_sunk + t for t in t_verify[1:]]
    return table, t_sunk


def divergence_report(surv, t_verify, t_sunk, kmax) -> dict[str, float]:
    ks = sunk_cost_stop(surv, t_verify, t_sunk, kmax)
    km = marginal_only_stop(surv, t_verify, kmax)
    rs = throughput(surv, ks, t_sunk, t_verify)
    rm = throughput(surv, km, t_sunk, t_verify)
    return {"k_sunk": ks, "k_marginal": km, "rate_sunk": rs, "rate_marginal": rm,
            "loss_frac": (rs - rm) / rs if rs > 0 else 0.0}


# ----------------------------------------------------------------------------------------------
# 3. rs_replay chain-vs-tree guard
# ----------------------------------------------------------------------------------------------
RS_REPLAY_ARCH_ALLOWLIST = frozenset({"qwen35", "qwen35moe"})  # llama-context.cpp:135-170 per audit


class GuardReject(ValueError):
    pass


@dataclass(frozen=True)
class UbatchSeq:
    """Tokens of ONE sequence inside a ubatch. parent[i] is the in-ubatch index of i's parent, or -1
    for the root (continuation of committed state). parent=None models ubatch.parent == nullptr."""
    pos: tuple[int, ...]
    parent: tuple[int, ...] | None = None


def is_chain(u: UbatchSeq) -> bool:
    n = len(u.pos)
    if n == 0:
        return False
    if any(u.pos[i] != u.pos[0] + i for i in range(n)):
        return False
    if u.parent is None:
        return True
    if len(u.parent) != n:
        return False
    children = [0] * n
    for i, p in enumerate(u.parent):
        if p != i - 1:          # parent must be the previous position (root: -1)
            return False
        if p >= 0:
            children[p] += 1
    return all(c <= 1 for c in children)


def validate_rs_replay(arch: str, ubatches: Sequence[UbatchSeq], n_rs_seq: int,
                       ple_parity: PleParityEvidence | None = None,
                       allow_parent_ptr_chain: bool = False) -> None:
    """Raise GuardReject unless rs_replay is safe for every ubatch.

    - ANY non-chain ubatch (multiple children, parent != prev, non-contiguous pos) -> reject.
    - Any ubatch with a parent array at all -> reject by default, because b50185a54 asserts on
      `ubatch.parent` non-null regardless of shape (llama-memory-recurrent.cpp:1245-1248).
    - width > n_rs_seq+1 -> reject (pending row holds K = n_rs_seq+1 columns, :424).
    - arch outside allowlist -> reject; qwen4exp additionally needs passing PLE parity evidence.
    """
    if arch not in RS_REPLAY_ARCH_ALLOWLIST:
        if arch != "qwen4exp":
            raise GuardReject(f"arch {arch!r} not in rs_replay allowlist")
        if ple_parity is None or not ple_parity.passed():
            raise GuardReject("qwen4exp rs_replay requires passing PLE ON==OFF parity evidence")
    for j, u in enumerate(ubatches):
        if not is_chain(u):
            raise GuardReject(f"ubatch {j}: tree/AK-DTREE shape, rs_replay forbidden")
        if u.parent is not None and not allow_parent_ptr_chain:
            raise GuardReject(f"ubatch {j}: ubatch.parent set -> C++ asserts !rs_replay (:1248)")
        if len(u.pos) > n_rs_seq + 1:
            raise GuardReject(f"ubatch {j}: width {len(u.pos)} > n_rs_seq+1={n_rs_seq + 1}")


@dataclass(frozen=True)
class PleParityEvidence:
    """qwen4exp PLE replay layout + ON/OFF parity evidence."""
    n_embd_r: int
    ssm_d_conv: int
    ple_conv_state: int
    ple_conv_kernel: int
    ple_ngram_size: int
    n_rs_seq: int
    replay_row_r: int           # observed cache_r_l row width with replay on
    replay_row_p: int           # observed cache_ple_r_l row width with replay on
    logits_on_sha: str
    logits_off_sha: str

    def expected_rows(self) -> tuple[int, int]:
        n_pend = self.n_rs_seq + 1
        n_ch = self.n_embd_r // max(1, self.ssm_d_conv - 1)
        r = n_ch * (self.ssm_d_conv - 1 + n_pend)                     # :425-426
        w_p = (self.ple_conv_kernel - 1) * self.ple_ngram_size        # :458
        p = self.ple_conv_state // w_p * (w_p + n_pend)               # :459
        return r, p

    def passed(self) -> bool:
        r, p = self.expected_rows()
        return (r == self.replay_row_r and p == self.replay_row_p
                and bool(self.logits_on_sha) and self.logits_on_sha == self.logits_off_sha)


# ----------------------------------------------------------------------------------------------
# 4. SoloSpec LiteTree stop/control/seed parity fixture validator
# ----------------------------------------------------------------------------------------------
STOP_KEYS = ("max_tokens", "stop", "eos_ids", "ignore_eos")


def validate_litetree_fixture(fx: dict) -> list[str]:
    """Return a list of violations (empty == parity OK).

    Fixture: {"prompts": [ids], "arms": [{"name","role":"treatment"|"control","seed","sampling",
              "stop":{...}, "runs":[{prompt_id: [tokens]}, ...]}]}
    Requires: >=1 treatment and a control paired to each treatment (same seed, sampling, stop);
    every arm has >=2 runs that reproduce bit-identically (seed determinism); identical stop
    semantics across arms; greedy (temperature 0) treatment outputs equal control (lossless).
    """
    errs: list[str] = []
    prompts = fx.get("prompts") or []
    arms = fx.get("arms") or []
    if not prompts:
        errs.append("no prompts")
    treats = [a for a in arms if a.get("role") == "treatment"]
    ctrls = [a for a in arms if a.get("role") == "control"]
    if not treats:
        errs.append("no treatment arm")
    if not ctrls:
        errs.append("no control arm")
    stops = {tuple((k, repr(a.get("stop", {}).get(k))) for k in STOP_KEYS) for a in arms}
    if len(stops) > 1:
        errs.append("stop-condition semantics differ across arms")
    for a in arms:
        if any(k not in a.get("stop", {}) for k in STOP_KEYS):
            errs.append(f"{a.get('name')}: stop spec missing keys")
        if not isinstance(a.get("seed"), int):
            errs.append(f"{a.get('name')}: seed not an explicit int")
        runs = a.get("runs") or []
        if len(runs) < 2:
            errs.append(f"{a.get('name')}: needs >=2 runs for seed reproduction")
        for r in runs:
            if set(r) != set(prompts):
                errs.append(f"{a.get('name')}: run prompt set != fixture prompts")
                break
        if len(runs) >= 2 and any(r != runs[0] for r in runs[1:]):
            errs.append(f"{a.get('name')}: seed reproduction failed (runs differ)")
        mt = a.get("stop", {}).get("max_tokens")
        if isinstance(mt, int) and runs:
            for pid, toks in runs[0].items():
                if len(toks) > mt:
                    errs.append(f"{a.get('name')}/{pid}: exceeds max_tokens")
    for t in treats:
        paired = [c for c in ctrls if c.get("seed") == t.get("seed")
                  and c.get("sampling") == t.get("sampling") and c.get("stop") == t.get("stop")]
        if not paired:
            errs.append(f"{t.get('name')}: no paired control (seed/sampling/stop)")
            continue
        if (t.get("sampling") or {}).get("temperature", None) == 0 and t.get("runs") and paired[0].get("runs") \
                and t["runs"][0] != paired[0]["runs"][0]:
            errs.append(f"{t.get('name')}: greedy output != control (not lossless)")
    return errs
