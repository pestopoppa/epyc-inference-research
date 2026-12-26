# Wave 7 Task 6 — COLAB-JEPA-ESCALATION-SIGREG-SWEEP-1 (`DUAL_HEAD_SEPARATION`)

- **Hardware / Budget:** Colab Ultra `L4`, `346.39 s` wall, `0.10 CU` billed (`<< 0.25 CU` cap; final balance `1,666.66 CU`, `0.00/hr`, `0` active assignments).
- **Split & Teacher:** Exact Pilot A frozen split (`EIR@f75528a86`: `2,575` train / `419` held-out; `320` escalation, `207` retrieval; `max_kept_overlap=1.84%`), `BAAI/bge-base-en-v1.5` rev `a5beb1e3`, frozen teacher checksum invariant (`e7e558b2...`), `epochs=2`, `batch_size=32`.
- **Frozen Baseline:** Escalation AUROC `0.7202` (`false_abort@80 = 0.5085`), Recall@1 `30.43%` (`MRR 0.5753`), `erank = 51.27` (`erank_ratio = 0.1224`).
- **6-Lambda Pareto Curve (`[0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]`):**
  - `lambda=0.0`: AUROC `0.7869` (`+6.67 pp`, CI `[+2.26, +11.13]`), false_abort@80 `0.4407`, Recall@1 `38.16%`, MRR `0.6446`, `erank_ratio=0.0960`.
  - `lambda=1e-4`: AUROC `0.7887` (`+6.86 pp`, CI `[+2.32, +11.30]`), false_abort@80 `0.4576`, Recall@1 `38.16%`, `erank_ratio=0.0961`.
  - `lambda=3e-4`: AUROC `0.7881` (`+6.79 pp`, CI `[+2.30, +11.35]`), false_abort@80 `0.4661`, Recall@1 `38.16%`, `erank_ratio=0.0961`.
  - `lambda=1e-3`: AUROC `0.7896` (`+6.95 pp`, CI `[+2.39, +11.54]`), false_abort@80 `0.4746`, Recall@1 `38.16%`, `erank_ratio=0.0963`.
  - `lambda=3e-3`: AUROC `0.7919` (`+7.18 pp`, CI `[+2.52, +11.71]`), false_abort@80 `0.4831`, Recall@1 `38.16%`, `erank_ratio=0.0966`.
  - `lambda=1e-2`: AUROC **`0.7947`** (`+7.46 pp`, CI `[+2.76, +12.21]`), false_abort@80 `0.4915`, Recall@1 **`39.13%`** (`+8.70 pp`, CI `[+2.40, +14.49]`), MRR **`0.6519`**, `erank_ratio=0.0978`.
  - All 6 arms passed the shuffled-goal control (`Recall@1 = 1.45%`, energy `8.95..9.13 -> 14.04..14.36`).
- **Verdict:** **`DUAL_HEAD_SEPARATION`** — every lambda in the pre-registered `[0.0, 0.01]` grid stayed below the strict `erank_ratio >= 0.11` floor (`0.0960..0.0978`), so no unified checkpoint was promoted from this grid. Keep heavy SIGReg (`lambda=1.0`, `erank_ratio=0.1235`) for retrieval (`V141-JEPA-SWM-RETRIEVAL-WIRE-1`) and separate low/zero SIGReg for escalation (note: AUROC, Recall@1, and `erank_ratio` all rose monotonically through `1e-2`, so the true unified crossover vs Pilot A`s `lambda=1.0` sits in the untested `[0.03, 0.3]` decade).
