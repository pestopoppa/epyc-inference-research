# Wave 7 Task 5 — COLAB-LOOP-ADAPTER-INCUMBENT-1 (`STOP_NO_TRANSFER`)

- **Hardware / Budget:** Colab Ultra `G4` (`NVIDIA RTX PRO 6000 Blackwell Server Edition`), `57.61 s` wall (`0.243 G4-h << 10.0 G4-h` cap), `1.70 CU` billed.
- **Backbone:** `Qwen/Qwen3-1.7B` frozen (`sha256_before == sha256_after = 4fe7c9bbdb0fdbf3b4656a45104399ccf4f860b5d74fae2a267f68b8ef5ffef3`, `backbone_verified: true`), attachment layer `13`, `4.85 MB` adapter (`<< 300 MB` cap).
- **Diagnostics:** `vq_collapse: false`, late `2 -> 4` growth at step `48/64` (`rho=0.25`, exponential depth weighting `gamma=1.5`), `gpu_loop_3_compute_ratio: 0.25` (`pass: true`), logit-lens KL to `K=8` dropped monotonically `1.7926 -> 0.2708 -> 0.1709 -> 0.0733 -> 0.0`, `base_wikitext2 ppl: 28.504` (`4,096` tokens).
- **Held-out 100-item GSM8K & R/2R/4R Invariance:** `K=0: 0.00`, `K=1: 0.03`, `K=2 (R): 0.05`, `K=4 (2R): 0.05`, `K=8 (4R): 0.04`; `agreement_r_2r: 0.83`, `agreement_2r_4r: 0.84`, `answer_invariance: 0.71`.
- **Verdict:** **`STOP_NO_TRANSFER`** — recurrence accuracy saturates at `K=2..4` (`5%`) and drops to `4%` at `K=8` without monotonic depth scaling; do NOT transfer to MI210 (`V141`).
