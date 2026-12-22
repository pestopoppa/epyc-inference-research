# QUANT-ALPHAQ-HTSR-PRIOR-1

**Verdict: DROP** as a sub-3-bit tiebreaker prior; screen complete [x].

Real Qwen3.6-35B-A3B-MTP Q8_0 GGUF: FARMS 256×256 SVD, layers 0, 20, 40; experts 0, 127, 255; down/gate/up (27 matrices). HT-SR PL_Alpha_Hill uses the Pareto density exponent on the top 20% of squared singular values.

S4-Colab Wave-6 CAP-C `imatrix_sumsq_v1` (128 × 512 calibration tokens): exact tensor and expert matches, per-expert mean of input-column sum_sq/ncall. Spearman against alpha: **rho = 0.29813808369084216, p = 0.22949846768783577, n_matched = 18**. The nine layer 40 samples have no matching CAP-C tensors. The positive, non-significant association does not support the proposed smaller-alpha importance ranking.

Activation energy is a proxy, not measured sub-3-bit quantization error or downstream quality; this screen cannot establish a causal or quality effect. Correlated matrices and the small, selected sample also limit inference. See the JSON receipt for paths, parameters, controls, fits and per-matrix records.
