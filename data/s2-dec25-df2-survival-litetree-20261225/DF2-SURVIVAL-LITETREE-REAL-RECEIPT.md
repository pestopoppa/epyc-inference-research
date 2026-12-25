# DF2 survival and LiteTree empirical receipt

## Q38FN MTP leave-one-prompt-out replay

The policy selected depths 3 for chat_arch, 3 for chat_plan, 3 for code_py, 3 for code_rust.

| Arm | Committed | Accounting cycles | Committed tok/cycle | Policy minus fixed | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| Policy | 2048 | 766 | 2.673629 | — | 35.224628 |
| 1 | 2048 | 1138 | 1.799649 | 190464/217927 | 32.487964 |
| 2 | 2048 | 878 | 2.332574 | 57344/168137 | 34.352491 |
| 3 | 2048 | 766 | 2.673629 | 0 | 35.224628 |
| 5 | 1792 | 544 | 3.294118 | -4040/6511 | 32.666252 |
| 7 | — | — | Unmeasured | — | — |

Aggregate decode accounting uses committed minus accepted. It includes target-only cycles and the initial token.
Monotone moment fit from nominal depth arms. Short proposals and terminal accounting are folded into the effective curve. The split between S(4) and S(5) is underdetermined.
Positive-depth decode wall time per accounting cycle estimates total c[d] = T_sunk + T_v(d). d0_sunk = T_sunk is unmeasured.
Cold first d5 run for chat_arch. Depths 0 and 7 lack matched MTP arms.
Prompt-level offline policy replay. Per-cycle prefixes, confidence and isolated stage costs are unavailable.

## Qwen4 DFlash2 CPU ABBA

- code_rbt at nominal depth 3 yielded 32/13 committed tok/accounting cycle.
- math_dp at nominal depth 3 yielded 32/11 committed tok/accounting cycle.
- code1 in the external depth-7 arm yielded 32/9 committed tok/accounting cycle.
- code2 in the external depth-7 arm yielded 29/6 committed tok/accounting cycle.
- prose1 in the external depth-7 arm yielded 16/9 committed tok/accounting cycle.
- prose2 in the external depth-7 arm yielded 64/35 committed tok/accounting cycle.

ABBA toggles anchor implementation at one depth. The external d7 CPU arm used 18 threads, another kernel and different prompts. It supplies acceptance evidence without a paired depth delta.

## SoloSpec LiteTree

The FP32 CPU probe uses all 17 converted checkpoint tensors and embedding rows from the local Q8 target. It exercises the learned none class, seeded root draws, and shared EOS and FIM-mask output gating.

None probabilities at row/slot (0,20), (1,0), and (30,20) were 0.070227, 0.141230, 0.050890.

This fixture uses embedding probes and a categorical test sampler. Matched BF16 target hidden states, CUDA numerical parity, and end-to-end autoregressive versus speculative seed parity remain unverified.
