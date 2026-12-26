# Wave 7B-1 — COLAB-JEPA-ESCALATION-SIGREG-DECADE-1 (`DUAL_HEAD_SEPARATION` Permanently Settled)

- **Hardware / Budget:** Colab Ultra `L4`, `301.29 s` wall (`0.146 CU` est compute; `0.26 CU` billed on v2 incl. transient tail reconnect, `0.10 CU` on v1; final balance `1,661.82 CU`, `0.00/hr`, `0` active assignments).
- **Split & Teacher:** Exact Pilot A frozen split (`EIR@f75528a86`: `2,575` train / `419` held-out; `320` escalation, `207` retrieval; `max_kept_overlap=1.84%`), `BAAI/bge-base-en-v1.5` rev `a5beb1e3`, frozen teacher SHA invariant (`e7e558b2...`), `epochs=2`, `batch_size=32`.
- **Frozen Baseline:** Escalation AUROC `0.7202` (`false_abort@80 = 0.5085`), Recall@1 `30.43%` (`MRR 0.5753`), `erank = 51.27` (`erank_ratio = 0.1224`).
- **5-Lambda Decade Curve (`[0.03, 0.06, 0.1, 0.2, 0.3]`, bridging `1e-2` to `1.0`):**
  - `lambda=0.03` (**AUROC peak**): AUROC **`0.7981`** (`+7.79 pp`, 95% CI `[+3.02, +12.82]`), false_abort@80 `0.4576`, Recall@1 `38.16%`, MRR `0.6480`, `erank_ratio=0.1005`.
  - `lambda=0.06`: AUROC `0.7827` (`+6.26 pp`, CI `[+1.64, +11.36]`), Recall@1 `38.16%`, `erank_ratio=0.0988`.
  - `lambda=0.10` (**Recall/MRR peak**): AUROC `0.7474` (`+2.72 pp`, CI `[-1.51, +7.47]`), Recall@1 **`40.10%`** (`+9.66 pp`, CI `[+3.37, +15.46]`), MRR **`0.6621`**, `erank_ratio=0.0965`.
  - `lambda=0.20`: AUROC `0.7032` (`-1.69 pp`, below baseline), Recall@1 `40.10%`, `erank_ratio=0.1021`.
  - `lambda=0.30`: AUROC `0.6741` (`-4.61 pp`, below baseline), Recall@1 `39.61%`, `erank_ratio=0.1080`.
  - All 5 arms passed shuffled-goal negative control (`Recall@1 = 0.97%..1.93%`).
- **Permanent Verdict:** **`DUAL_HEAD_SEPARATION`** — Escalation AUROC peaks sharply at `lambda=0.03` (`0.7981`, `erank_ratio=0.1005`) and drops below baseline by `lambda=0.20` BEFORE `erank_ratio` ever reaches `0.11` (`0.1080` at `lambda=0.30`, crossing `0.11` only in `(0.30, 1.0]`). No unified scalar SIGReg weight satisfies both gates simultaneously: keep heavy `SIGReg lambda=1.0` (`erank_ratio=0.1235`) for retrieval (`V141-JEPA-SWM-RETRIEVAL-WIRE-1`) and a separate `lambda=0.03` head if escalation routing is ever wired.
