# Wave 6 Priority-1 Pack 3 (Exact EG2@256 via GGUF llama-server on Colab A100-HM)

- Run: 2026-12-25, Colab A100-HM (~21 min, 3.64 CU; 1730.49 -> 1726.85 CU)
- Exact `EG2@256` served via `llama-server --embedding --pooling mean` from Beelzebub `embeddinggemma-2-BF16.gguf` (`eg2_source=gguf_llama_server`, `fake=false`) vs `BGE-large-en-v1.5` (`1024d`).
- **REPL-EMB-R1 (NO_GO / FAIL):** Nested 5x3 CV (`n=510`, full prompt, doc prefix `title: none | text: `). EG2 difficulty `0.3455` vs BGE `0.3512` (delta `-0.0057`, CI `[-0.0419, +0.0293]`); EG2 discrimination `0.1037` vs BGE `0.1530` (delta `-0.0493`, CI `[-0.0863, -0.0076]`).
- **REPL-EMB-R2 (NO_GO / FAIL):** Classifier (`n_test=102`) EG2 acc `89.22%` (acc@0.8 `100.0%` @ cov `70.59%`) vs BGE acc `92.16%` (acc@0.8 `96.30%` @ cov `79.41%`); all 5/5 escalation verifiers trail BGE in AUC (`-0.010` to `-0.042`) and acc@0.5.
- **TD-11 (STAGE-1 CAVEAT):** Offline counterfactual DR replay on `episodic.db.backup-20260415` (`sha256_16=12ca8b0bec364b63`, `n=6,000/162,167`): `logged=0.8562`, both BGE & EG2 `policy_value_dr=1.0000` (`+0.1438`, CI `[+0.1345, +0.1530]`). **Caveat:** exact `1.0` DR ceiling indicates action-support/propensity saturation in the 6k subsample — audit full 162k reward/propensity overlap before adopting.
- **TD-30c (EXACT EG2@256 COMPLETE):** `cjset-dcba6ff0990d.jsonl` (`cap=192`, `exact_eg2=true`): excerpted `n=10` embedding AUC `1.000` vs positional `1.000`; all `n=32` embedding AUC `0.5789` vs positional `0.5911` (`-0.0121`, no gain over positional head+tail).
