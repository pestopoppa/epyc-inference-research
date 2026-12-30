# Qwen4 E23 acceptance check

**Keep the frozen fusion for this calibration set.** On 24 held-out prompts the ridge merge dropped first-block acceptance from 67/168 to 15/168. Quantizing the unmodified draft from Q8_0 to Q4_K_M cost one accepted token across the same prompts.

The CPU verifier was Qwen4-35B-A3B Q4_K_M with the W5 pure E23 rank-32 seed44 LoRA at scale 1. CPU build 05e7969ab ran on cores 32–39 at nice 19 with HIP disabled. Each arm ran a fresh local server on port 19843, temperature 0, seed 5103, nine output tokens. We scored the first seven proposals per prompt to match anchors and avoid truncated or divergent later blocks. The receipt retains all rounds and output IDs. Successful runs took 89.60 s for RelaySpec and 47.38 s for FLASHLight, excluding setup probes and discarded captures.

## RelaySpec · intake 5101

We captured base and adapted attention-mixed inputs at layers 20, 24, 28, 32 and 36 on identical tokens. Four calibration texts supplied 363 rows per 2048-dimensional map. We chose inverse squared base-row norm weights and λ = 0.001. This underdetermined fit cannot span the full input space. The frozen BF16 fusion had κ₂ = 30.539432. The FP64 merged and explicit normalized outputs agreed within 7.11e-15 maximum absolute error.

| Map | Held-out context Frobenius error | Relative error |
|---|---:|---:|
| Unchanged | 90.966366 | 0.180500 |
| Ridge | 280.634037 | 0.556847 |
| SVD 64 | 680.927318 | 1.351127 |
| SVD 128 | 551.098063 | 1.093514 |
| SVD 256 | 321.528300 | 0.637991 |

Context errors cover 295 held-out prompt tokens after weighted RMSNorm. Live scoring used the frozen BF16 drafter with only the merged fc rounded back to BF16. Mean acceptance length including the verifier token fell from 91/24 to 39/24 and all-seven acceptance from 4/24 to 0/24. First verifier tokens matched throughout. Prompt 11 (planets) diverged at output token 7, after both first draft decisions. No claim of identical full trajectories follows.

## FLASHLight · intake 5103

Both drafts were quantized independently from the same unmodified BF16 source in memory. All 24 output sequences matched. Conditional Aₖ divides accepted prefixes by prefixes reaching position k. The receipt separately preserves the server's unconditional per_position_rates in CumulativeStats format.

| k | Q8_0 | Q4_K_M | Difference |
|---|---:|---:|---:|
| 1 | 16/24 | 15/24 | 1/24 |
| 2 | 13/16 | 13/15 | −13/240 |
| 3 | 12/13 | 12/13 | 0 |
| 4 | 11/12 | 11/12 | 0 |
| 5 | 7/11 | 7/11 | 0 |
| 6 | 4/7 | 4/7 | 0 |
| 7 | 4/4 | 4/4 | 0 |

Both accepted all seven on 4/24 prompts. The second-position difference comes from the denominator. No extra suffix decay appeared at positions 3–7, with just four survivors at the last position. Appendix H requires 90/91 > f_D / s_D + (1 − f_D). Draft cost share and speedup were unmeasured, so profitability remains unresolved.
