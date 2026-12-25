"""SPEC-FUSESPEC-EMA-DRAFT-BUDGET-1 acceptance tests.

* Python reference controller == C++ common_spec_ema_ctrl (struct extracted verbatim from common/speculative.cpp,
  compiled standalone with g++ and driven by identical synthetic latency traces).
* hysteresis anti-thrashing, bounded exploration adapting to a synthetic 2K -> 64K latency shift.
* source audit: zero dynamic allocation on the hot path, default-OFF guard.
* MI210 receipt validation.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import statistics
import struct
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "2026-12-25" / "fusespec_ema_draft_budget"
RECEIPT = REPO / "data" / "2026-12-25" / "SPEC-FUSESPEC-EMA-DRAFT-BUDGET-1-MI210.json"
PATCH = OUT / "SPEC-FUSESPEC-EMA-DRAFT-BUDGET-1.patch"
WT = Path("/mnt/raid0/llm/tmp/s1_wt_mmid_adaptive")


def _patch_new_text() -> str:
    """Reconstruct post-patch context + added lines from unified diff."""
    lines = []
    for raw in PATCH.read_text().splitlines():
        if raw.startswith(("+++", "---", "diff --git", "index ", "@@")):
            continue
        if raw.startswith("-"):
            continue
        lines.append(raw[1:] if raw.startswith(("+", " ")) else raw)
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------- Python reference
def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


class RefEma:
    """Bit-faithful (float32) Python mirror of the V2 C++ common_spec_ema_ctrl (one slot)."""
    ROUND_MS_MAX = 5000.0
    MAX_BACKOFF = 3

    def __init__(self, cand, alpha=0.125, hyst=0.03, explore_every=16, warmup=2, dwell=3):
        self.cand = sorted(set(cand))
        self.alpha, self.hyst = f32(alpha), f32(hyst)
        self.explore_every, self.warmup, self.dwell = explore_every, warmup, dwell
        self.reset()

    def reset(self):
        n = len(self.cand)
        self.ema = [0.0] * n
        self.ema_ms = [0.0] * n
        self.ema_tok = [0.0] * n
        self.cnt = [0] * n
        self.inc = n - 1  # static n_max baseline
        self.dir = 1
        self.round = 0
        self.probe = -1
        self.probe_left = 0
        self.probe_hit = False
        self.backoff = 0
        self.primed = False
        self.n_switch = 0

    def select(self):
        n = len(self.cand)
        for i in range(n - 1, -1, -1):  # descending warmup sweep from n_max
            if self.cnt[i] < self.warmup:
                return i
        if self.probe_left > 0:
            self.probe_left -= 1
            return self.probe
        self.round += 1
        if self.explore_every > 0 and n > 1 and self.round >= (self.explore_every << self.backoff):
            self.round = 0
            if self.probe >= 0 and not self.probe_hit:
                self.backoff = min(self.backoff + 1, self.MAX_BACKOFF)
            self.probe_hit = False
            j = self.inc + self.dir
            if j < 0 or j >= n:
                self.dir = -self.dir
                j = self.inc + self.dir
            self.dir = -self.dir
            self.probe = j
            self.probe_left = self.dwell - 1
            return j
        return self.inc

    def observe(self, idx, round_ms, n_emitted, switched=False):
        if not self.primed:
            self.primed = True
            return False
        if (switched or idx < 0 or idx >= len(self.cand) or not round_ms > 0 or round_ms > self.ROUND_MS_MAX
                or n_emitted <= 0):
            return False
        ms, tok, a = f32(round_ms), f32(float(n_emitted)), self.alpha
        if self.cnt[idx] == 0:
            self.ema_ms[idx], self.ema_tok[idx] = ms, tok
        else:  # ratio of means: separate EMAs of round time and emitted tokens
            self.ema_ms[idx] = f32(self.ema_ms[idx] + f32(a * f32(ms - self.ema_ms[idx])))
            self.ema_tok[idx] = f32(self.ema_tok[idx] + f32(a * f32(tok - self.ema_tok[idx])))
        self.ema[idx] = f32(self.ema_ms[idx] / self.ema_tok[idx])
        self.cnt[idx] += 1
        best = -1
        for i in range(len(self.cand)):
            if self.cnt[i] > 0 and (best < 0 or self.ema[i] < self.ema[best]):
                best = i
        if best >= 0 and best != self.inc and (self.cnt[self.inc] == 0 or
                                               self.ema[best] < f32(self.ema[self.inc] * f32(1.0 - self.hyst))):
            self.inc = best
            self.n_switch += 1
            self.probe_hit = True
            self.backoff = 0
            self.probe_left = 0
        return True


SWITCH_TAX_MS = 60.0  # MI210 one-off HIP-graph / verify-shape switch on the first round at a new width


def latency_model(k: int, ctx: int, rng: random.Random, noise=0.0):
    """Synthetic round model: draft cost fixed, verify cost grows with k * ctx; acceptance decays with depth."""
    p = 0.8
    acc = 0
    for _ in range(k):
        if rng.random() < p:
            acc += 1
        else:
            break
    verify = 20.0 + k * (0.4 + ctx / 4096.0)
    ms = 8.0 + verify
    ms *= 1.0 + noise * (rng.random() - 0.5)
    return ms, acc


class Driver:
    """Mirrors the common_speculative_draft hook: switched = (k_prev != 0 && k != k_prev), first round pays a tax."""

    def __init__(self, ctrl: RefEma, tax=SWITCH_TAX_MS):
        self.c, self.k_prev, self.tax = ctrl, 0, tax
        self.n_width_changes = 0
        self.total_ms = 0.0
        self.total_tok = 0

    def step(self, ctx, rng, noise=0.0, outlier=False):
        idx = self.c.select()
        k = self.c.cand[idx]
        sw = self.k_prev != 0 and k != self.k_prev
        self.n_width_changes += int(sw)
        self.k_prev = k
        ms, acc = latency_model(k, ctx, rng, noise)
        if sw:
            ms += self.tax
        if outlier:
            ms = 9000.0
        ms = round(ms, 6)
        ok = self.c.observe(idx, ms, acc + 1, sw)
        self.total_ms += ms
        self.total_tok += acc + 1
        return idx, k, ms, acc, sw, ok


def drive(ctrl: RefEma, rounds: int, ctx_fn, seed=1, noise=0.0, drv: Driver | None = None):
    rng = random.Random(seed)
    drv = drv or Driver(ctrl)
    sel_trace = []
    for r in range(rounds):
        _, k, *_ = drv.step(ctx_fn(r), rng, noise)
        sel_trace.append(k)
    return sel_trace, ctrl.cand[ctrl.inc]


def true_lat(cand, ctx, n=4000):
    rng = random.Random(7)
    out = {}
    for k in cand:
        tot_ms = tot_tok = 0.0
        for _ in range(n):
            ms, acc = latency_model(k, ctx, rng)
            tot_ms += ms
            tot_tok += acc + 1
        out[k] = tot_ms / tot_tok
    return out


# ----------------------------------------------------------------------------------------------- C++ harness
def extract_struct() -> str:
    s = _patch_new_text()
    a = s.index("struct common_spec_ema_ctrl {")
    b = s.index("\nstruct common_speculative {", a)
    return s[a:b]


HARNESS = r"""
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
%STRUCT%
int main() {
    // stdin: "n_max is_mtp" then lines "S" (select), "O idx round_ms n_emitted switched" (observe) or "R" (reset)
    int n_max, is_mtp;
    if (scanf("%d %d", &n_max, &is_mtp) != 2) return 1;
    static common_spec_ema_ctrl c;
    c.init(is_mtp != 0, n_max);
    printf("C");
    for (int i = 0; i < c.n_cand; ++i) printf(" %d", c.cand[i]);
    printf("\nP %.6f %.6f %d %d %d\n", c.alpha, c.hysteresis, c.explore_every, c.warmup, c.dwell);
    auto & s = c.slots[0];
    char op[4];
    while (scanf("%3s", op) == 1) {
        if (op[0] == 'S') { printf("S %d\n", c.select(s)); }
        else if (op[0] == 'R') { c.reset(s); }
        else { int idx, n, sw; double ms; if (scanf("%d %lf %d %d", &idx, &ms, &n, &sw) != 4) return 2;
               int ok = c.observe(s, idx, ms, n, sw != 0);
               printf("O %d %d %.6f\n", ok, s.inc, idx >= 0 && idx < c.n_cand ? s.ema[idx] : -1.0f); }
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def cxx(tmp_path_factory):
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ not available")
    d = tmp_path_factory.mktemp("ema")
    src = d / "h.cpp"
    src.write_text(HARNESS.replace("%STRUCT%", extract_struct()))
    exe = d / "h"
    subprocess.run([gxx, "-std=c++17", "-O1", "-Wall", "-Werror", "-o", str(exe), str(src)], check=True)
    return exe


def run_cxx(exe, script: str, env: dict | None = None) -> list[str]:
    e = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_SPEC_EMA")}
    e.update(env or {})
    return subprocess.run([str(exe)], input=script, capture_output=True, text=True, env=e, check=True).stdout.splitlines()


def test_cxx_candidates_and_defaults(cxx):
    out = run_cxx(cxx, "16 0\n")
    assert out[0] == "C 4 8 12 16"
    assert out[1] == "P 0.125000 0.030000 16 2 3"
    # DFlash2 (Qwen4-35B-A3B BF16 and Qwen3.8-27B Q8_0) both have dflash.block_size=8 -> eff_n_max=7
    assert run_cxx(cxx, "7 0\n")[0] == "C 4 7"  # filtered to <= n_max, n_max always included
    assert run_cxx(cxx, "15 0\n")[0] == "C 4 8 12 15"  # a block-16 drafter would get 4,8,12,15
    # MTP candidate config (Qwen4-35B-A3B mtp sidecar GGUF, --spec-draft-n-max 3)
    assert run_cxx(cxx, "3 1\n")[0] == "C 1 2 3"
    assert run_cxx(cxx, "4 1\n")[0] == "C 1 2 3 4"
    assert run_cxx(cxx, "8 1\n")[0] == "C 1 2 3 4 8"
    out = run_cxx(cxx, "16 0\n", {"LLAMA_SPEC_EMA_CANDIDATES": "2,0,6,99,6,10", "LLAMA_SPEC_EMA_ALPHA": "0.5",
                                  "LLAMA_SPEC_EMA_HYSTERESIS": "0.1", "LLAMA_SPEC_EMA_EXPLORE_EVERY": "8",
                                  "LLAMA_SPEC_EMA_WARMUP": "3", "LLAMA_SPEC_EMA_DWELL": "5"})
    assert out[0] == "C 2 6 10 16"
    assert out[1] == "P 0.500000 0.100000 8 3 5"
    assert run_cxx(cxx, "16 0\n", {"LLAMA_SPEC_EMA_DWELL": "1"})[1].endswith(" 3")  # dwell < 2 rejected


@pytest.mark.parametrize("seed,shift,cand,n_max,mtp", [
    (1, False, [4, 8, 12, 16], 16, 0), (2, True, [4, 8, 12, 16], 16, 0), (3, True, [4, 8, 12, 16], 16, 0),
    (4, True, [4, 7], 7, 0), (5, True, [1, 2, 3], 3, 1)])
def test_python_reference_parity_with_cxx(cxx, seed, shift, cand, n_max, mtp):
    ref = RefEma(cand)
    drv = Driver(ref)
    rng = random.Random(seed)
    script = [f"{n_max} {mtp}"]
    expect = []
    for r in range(600):
        ctx = 2048 if (not shift or r < 300) else 65536
        idx, _, ms, acc, sw, ok = drv.step(ctx, rng, noise=0.3, outlier=(r % 97 == 50))
        script.append("S")
        expect.append(("S", idx))
        script.append(f"O {idx} {ms:.6f} {acc + 1} {int(sw)}")
        expect.append(("O", int(ok), ref.inc, ref.ema[idx]))
    assert drv.n_width_changes > 0
    out = run_cxx(cxx, "\n".join(script) + "\n")
    assert out[0] == "C " + " ".join(map(str, cand))
    out = out[2:]
    assert len(out) == len(expect)
    for line, e in zip(out, expect):
        f = line.split()
        assert f[0] == e[0]
        if e[0] == "S":
            assert int(f[1]) == e[1]
        else:
            assert int(f[1]) == e[1] and int(f[2]) == e[2]
            assert abs(float(f[3]) - e[3]) <= 1e-4 * max(1.0, abs(e[3]))


def test_reset_restores_baseline(cxx):
    out = run_cxx(cxx, "16 0\nS\nO 3 10 1 0\nS\nO 3 10 1 0\nR\nS\n")
    assert out[2] == "S 3"  # descending warmup sweep starts at static n_max
    assert out[-1] == "S 3"  # fresh sweep after begin()
    ref = RefEma([4, 8, 12, 16])
    assert ref.cand[ref.inc] == 16 and ref.select() == 3


def test_first_round_switched_and_outliers_rejected():
    c = RefEma([4, 8])
    assert c.observe(0, 120.0, 1) is False  # first (warmup/prefill tail) round dropped
    assert c.observe(0, 30.0, 3, switched=True) is False  # shape-switch round never scored
    assert c.observe(0, 0.0, 1) is False
    assert c.observe(0, 6000.0, 3) is False
    assert c.observe(0, 30.0, 3) is True
    assert c.cnt == [1, 0]


def test_ratio_of_means_not_mean_of_ratios():
    c = RefEma([4, 8], alpha=0.5)
    c.primed = True
    c.observe(1, 10.0, 1)
    c.observe(1, 30.0, 9)
    # ratio of means: (0.5*10 + 0.5*30) / (0.5*1 + 0.5*9) = 20/5 = 4.0  (mean of ratios would be 6.67)
    assert c.ema_ms[1] == 20.0 and c.ema_tok[1] == 5.0 and c.ema[1] == 4.0


def test_hysteresis_anti_thrashing():
    # two candidates whose true latencies are within 1%: noise must not cause repeated incumbent swaps
    def run(h):
        c = RefEma([8, 12], hyst=h, explore_every=4)
        rng = random.Random(11)
        k_prev = 0
        for _ in range(2000):
            idx = c.select()
            k = c.cand[idx]
            sw = k_prev != 0 and k != k_prev
            k_prev = k
            base = 10.0 if k == 8 else 10.08
            c.observe(idx, base * (1 + 0.04 * (rng.random() - 0.5)), 1, sw)
        return c.n_switch
    assert run(0.03) <= 3
    assert run(0.0) > run(0.03)  # hysteresis is what suppresses the thrash


def test_converges_to_min_latency_k_and_adapts_to_context_shift():
    """20 seeds, switch tax on: one controller runs 300 rounds at 2K then 600 rounds at 64K (context shift)."""
    cand = [4, 8, 12, 16]
    l2, l64 = true_lat(cand, 2048), true_lat(cand, 65536)
    k2, k64 = min(l2, key=l2.get), min(l64, key=l64.get)
    assert k2 != k64 and k64 < k2  # synthetic model: long context favours narrower verify
    r2, r64, ends, changes = [], [], [], []
    for seed in range(1, 21):
        c = RefEma(cand)
        drv = Driver(c)
        tr, _ = drive(c, 300, lambda r: 2048, seed=seed, drv=drv)
        r2.append(statistics.mean(l2[k] for k in tr[-200:]) / l2[k2])
        rng = random.Random(seed + 100)
        tr2 = [drv.step(65536, rng)[1] for _ in range(344)]
        sw0 = c.n_switch
        tail = [drv.step(65536, rng)[1] for _ in range(256)]
        ends.append(c.cand[c.inc])
        r64.append(statistics.mean(l64[k] for k in tail) / l64[k64])
        n_chg = sum(1 for i in range(1, len(tail)) if tail[i] != tail[i - 1])
        changes.append(n_chg - (c.n_switch - sw0))  # width changes not explained by an incumbent move
        assert tr2
    # 2K: near-flat optimum (k=8 vs 12 within 1%) -> on average within 5% and better than the static n_max
    assert statistics.mean(r2) <= 1.05 and statistics.mean(r2) < l2[16] / l2[k2]
    # 64K: exploration finds the new (narrow) optimum and stays near it; static n_max is ~2x worse here
    assert ends.count(k64) >= 15
    assert max(r64) <= 1.2 < l64[16] / l64[k64]
    # bounded switching: each probe = 2 width changes, at most one probe start per 16 rounds; the remaining
    # changes are incumbent moves (EMA noise / genuine wins), each of which costs one switch tax
    assert max(changes) <= 2 * (256 // 16 + 1)


def test_dwell_backoff_explore_schedule():
    c = RefEma([1, 2, 3, 4], warmup=1, explore_every=2, dwell=2)
    c.cnt = [1, 1, 1, 1]
    c.ema = [5.0, 4.0, 3.0, 6.0]
    c.inc = 2
    picks = [c.cand[c.select()] for _ in range(12)]
    # gap 2: probe +1 (dwell 2); unconfirmed probe -> backoff 1 -> gap 4: probe -1 (dwell 2); backoff 2 -> gap 8
    # gap 2: probe +1 (dwell 2); next probe start sees the unconfirmed probe -> backoff 1 (gap 4 from then on),
    # probe -1; then backoff 2 (gap 8), probe +1; then backoff 3 (cap)
    assert picks == [3, 4, 4, 3, 2, 2, 3, 3, 3, 4, 4, 3]
    assert c.backoff == 2
    for _ in range(8):
        c.select()
    assert c.backoff == 3
    for _ in range(40):
        c.select()
    assert c.backoff == RefEma.MAX_BACKOFF
    # a probe that wins resets the backoff and ends the dwell
    c.probe, c.probe_left = 1, 1
    c.ema_ms, c.ema_tok, c.primed = [5.0, 2.0, 3.0, 6.0], [1.0] * 4, True
    c.observe(1, 2.0, 1)
    assert c.cand[c.inc] == 2 and c.backoff == 0 and c.probe_left == 0 and c.probe_hit
    c.inc = 3  # edge: only one neighbour
    assert {c.cand[c.select()] for _ in range(40)} <= {4, 3}


# ----------------------------------------------------------------------------------------------- source audit
def _section(s: str, start: str, end: str) -> str:
    a = s.index(start)
    return s[a: s.index(end, a + len(start))]


def test_zero_dynamic_alloc_in_hot_path():
    s = _patch_new_text()
    st = extract_struct()
    hot = [
        _section(st, "    int select(slot_state & s) {", "\n    }\n"),
        _section(st, "    bool observe(slot_state & s,", "\n    }\n"),
        _section(st, "    void reset(slot_state & s) const {", "\n    }\n"),
        _section(s, "    if (spec->ema_on) {\n        // close each drafting", "\n    for (auto & impl : spec->impls)"),
        _section(s, "    if (spec->ema_on && seq_id >= 0) {\n        auto & es", "\n    }\n"),
    ]
    banned = re.compile(r"push_back|emplace_back|\.resize\(|\.reserve\(|\bnew\b|malloc|calloc|realloc|make_unique|"
                        r"make_shared|std::vector|std::string|std::map|ostringstream|\.insert\(")
    for h in hot:
        assert not banned.search(h), banned.search(h).group(0)
    # state is fixed-size inline storage
    assert "std::array<slot_state, MAX_SLOTS> slots" in st
    assert "std::array<float,    MAX_CAND> ema" in st
    assert re.search(r"static constexpr int MAX_SLOTS = 64;", st)
    assert "% common_spec_ema_ctrl::MAX_SLOTS" in s
    # the single allocation happens in common_speculative_init, only when enabled
    assert "if (common_spec_ema_ctrl::env_enabled()) {" in s
    assert s.count("std::make_unique<common_spec_ema_ctrl>()") == 1
    # the DFlash block forward is untouched: only dp.n_max / dp.n_max_cafe3 are lowered
    ema_draft = hot[3]
    assert "dp.n_max       = es.k;" in ema_draft and "dp.n_max_cafe3 = es.k;" in ema_draft
    assert "n_block" not in ema_draft and "batch" not in ema_draft


def test_default_off_guard():
    s = _patch_new_text()
    st = extract_struct()
    env = _section(st, "    static bool env_enabled() {", "\n    }\n")
    assert 'getenv("LLAMA_SPEC_EMA_BUDGET")' in env and 'strcmp(e, "0") != 0' in env
    assert "bool ema_on = false;" in s
    assert "/* .ema_on    = */ false," in s
    # every added runtime touch point is gated on ema_on (or null check on free)
    assert "if (spec->ema_on && seq_id >= 0) {" in s
    assert "if (spec->ema_on) {" in s
    assert "if (spec->ema && spec->ema->log_fp)" in s


def test_patch_touches_only_speculative_cpp():
    assert PATCH.exists()
    files = re.findall(r"^diff --git a/(\S+)", PATCH.read_text(), re.MULTILINE)
    assert files == ["common/speculative.cpp"]


# ----------------------------------------------------------------------------------------------- receipt
def test_receipt():
    assert RECEIPT.exists(), "run bench_fusespec_ema_mi210.py --sanity first"
    r = json.loads(RECEIPT.read_text())
    verdicts = {"GO_DEFAULT", "GO_OPT_IN", "OPT_IN_EXPERIMENTAL", "NO_KEEP"}
    assert r["task_id"] == "SPEC-FUSESPEC-EMA-DRAFT-BUDGET-1" and r["git_base"] == "3be46ad2a"
    assert r["schema"] and r["patch_sha256"] == hashlib.sha256(PATCH.read_bytes()).hexdigest()
    assert r["hardware"]["hip_visible_devices"] == "1"
    assert set(r["cells"]) >= {"qwen4_35b_a3b_dflash2", "qwen38_27b_dflash2", "qwen4_35b_a3b_mtp"}
    assert any(g["n_mtp_nextn_tensors"] > 0 for g in r["gguf_tensor_check"])  # MTP arm backed by real nextn tensors
    for name, cell in r["cells"].items():
        assert cell["order"] == "ABBA" and [t.rsplit("_", 1)[1] for t in cell["run_tags"]] == ["A0", "B0", "B1", "A1"]
        assert cell["ema_init"] and "candidates [" in cell["ema_init"]
        assert set(cell["bands"]) == {"2K", "16K", "64K"}, name
        for b, v in cell["bands"].items():
            assert set(v["abba_tps"]) == {"A0", "B0", "B1", "A1"}
            assert len(v["A_tps"]) == 2 and len(v["B_tps"]) == 2, (name, b)
            assert isinstance(v["greedy_parity_exact"], bool)
            if r["overall_verdict"] != "NO_KEEP":
                assert v["greedy_parity_exact"] is True, (name, b, v["first_divergence_idx"])
            assert v["n_tokens"] >= 200
            assert v["B_selected_k_hist"] and len(v["B_n_switches"]) == 2, (name, b)
            lo, hi = v["delta_ci95_pct"]
            assert lo <= v["delta_mean_pct"] <= hi
            for t in v["hbm_temp_c"].values():
                assert t["pre"] <= 62.0
            for t in v["sclk_mhz"].values():
                assert 1600 <= t["max"] <= 1700
                if r["overall_verdict"] != "NO_KEEP":
                    assert t["max"] == 1700
        assert cell["verdict"] in verdicts
    assert r["thermal"]["all_pre_le_gate"] is True
    for t in r["thermal"]["runs"]:
        assert t["hbm_pre_c"] <= 62.0
    ds = r["disabled_sanity"]
    if r["overall_verdict"] != "NO_KEEP":
        assert r["thermal"]["all_sclk_1700"] is True
        assert ds["token_parity"] is True and abs(ds["overhead_pct"]) < 3.0
    else:
        any_neg = any(
            v["delta_mean_pct"] < 0.0
            for c in r["cells"].values()
            for v in c["bands"].values()
        )
        any_div = any(
            not v["greedy_parity_exact"]
            for c in r["cells"].values()
            for v in c["bands"].values()
        )
        assert any_neg or any_div or not r["thermal"]["all_sclk_1700"]
    assert r["zero_alloc_audit"]["passed"] is True
    assert r["overall_verdict"] in verdicts and r["verdict"] == r["overall_verdict"]
