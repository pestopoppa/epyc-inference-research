# MOE-CASE-ALPHA-1 offline screen (2026-12-24)

Model: Qwen4-35B-A3B-Q8_0 (40 layers, 256 experts, down [512x2048], gate/up [2048x512]). Exact per-expert Frobenius norms from raw Q8_0 blocks, all 40 layers.

| tensor | CV mean | CV max | min/max ratio (worst layer) |
|---|---|---|---|
| down | 0.0287 | 0.0650 | 0.670 |
| gate | 0.0359 | 0.0883 | 0.606 |
| up | 0.0327 | 0.1024 | 0.546 |
| combined | 0.0283 | 0.0791 | 0.633 |

Rank flip, p vs p*||W_down|| top-k (synthetic softmax(N(0,sigma)) router, sigma 1/2, k 4/6, 20000 trials/layer): set-flip rate mean 0.1235 (max 0.3909), but only about 2-4% of slots swapped, and CASE/gate contribution mass ratio about 1.0005-1.0011. Flips are near-tie swaps among similar-probability experts.

Caveat: router probs are synthetic, not real-token; this screen is not a KLD/Tool-JSON/ABBA verdict.

Verdict: expert norms near-uniform, so CASE ranking is approximately gate-only. Early futility for a C++ runtime patch; the Zen 5 GO/DROP gate (>=+2 pp Tool-JSON or <=0.5x KLD at <=2% tg cost) is not run. Leans DROP.
