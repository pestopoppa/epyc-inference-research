# CPU latent geometry probe

**Geometry alone cannot establish correctness.** A seeded arithmetic error preserved the principal line almost exactly. One off-axis filler step rotated it nearly 90°. These are constructed counterexamples. No model or checkpoint was loaded.

## Cached observations

The [receipt](EVAL-LATENT-GEOM-PROBE-CPU-1.json) records paths, SHA-256 digests, exclusions, counts and example steps. The Qwen4 dead-end capture contains 1,983 final-token prefix vectors per tap across 544 trajectories. We sorted by turn within trajectory and weighted each of the 351 chains with 3–8 turns equally. The other 193 have two turns, which force rank one when distinct.

| Tap | Mean ρ₁ | Mean gap | Mean k* | Mean orthogonal ratio |
|---|---:|---:|---:|---:|
| 10 | .4605 | .1428 | 3.275 | .7094 |
| 19 | .4413 | .1215 | 3.370 | .7261 |
| 28 | .4587 | .1446 | 3.322 | .7394 |
| 37 | .4981 | .1928 | 3.152 | .7482 |

Shuffling trajectory 1 at tap 37 changed mean orthogonal distance from 15.065 to 13.593 and mean ratio from .913 to .818. Maximum eigenvalue change was below 4e-13. Dropping its last turn is a sensitivity check only. No answer anchors were labelled.

Six of twelve ARC fixtures had multiple message ends (indices 2, 5, 6, 9–11). FP32 and BF16 capture lines agreed at |cos| ≥ .9996. The other six were singletons. Separately, we evaluated depth across taps 10/19/28/37 for 1,600 pregen and 1,600 translatent prompts, and layers 20/24/28/32/36 for 200 examples each of Platonic A_cal, B_cal and H_eval. Depth and message boundaries have different meanings from reasoning sentences.

No paired sentence-pooled/final-token captures or raw ESC/PreCogKV sentence chains were located. The steering archive holds L24 contrasts. Standalone DFlash logs and receipts lacked hidden shards. The dead-end and prompt captures use DFlash tap extraction. Attention scores and KV projections were excluded.

## Seeded controls and conventions

Seed 5121 gives mean |cos| .9998 within and .0838 between two noisy templates (eight replicas each). Transition and inference edge ratios averaged .948 and .078. Shuffling changed mean orthogonal distance from .662 to 1.711 with unchanged spectrum to 1e-9. Inserting [0,0,40] gave |cos| .00115. Adding two to the running count from index 12 gave .999999. Synthetic pooled and final-token lines agreed at .9986.

The [paper](https://arxiv.org/pdf/2612.28819) motivates the centered compact SVD and teacher-projected loss. We retain singular values above max(T,D) × machine epsilon × s₁, capped at T−1. Relative leading singular gaps ≤ 1e-4 suppress line metrics. Rank one has zero residual effective rank. Normalized entropy is undefined below two residual dimensions. Edge ratios divide orthogonal length by step length, omitting zero steps. Deciles sort by decreasing orthogonal length.

SpecKL uses detached teacher mass and spreads the remainder uniformly over r−1 dimensions, taking the leading projected student eigenvalues divided by total student energy. Log inputs are floored at 1e-12. Beta defaults to zero. Raw synthetic KL was .1285. The receipt uses FP64 by default and includes an FP32 recomputation of the real example.
