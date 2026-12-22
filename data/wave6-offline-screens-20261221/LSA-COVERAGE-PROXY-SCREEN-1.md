# LSA-COVERAGE-PROXY-SCREEN-1

**Verdict: DROP.** The two compatible CAP-B captures independently pass the AUROC minimum of 0.85, but the measured 3.9865% overhead exceeds the 2% maximum. The screen is ready to close [x] with this verdict.

| CAP-B case | Samples | Bad samples | AUROC | False accept among bad at coverage ≥ 0.99 |
| --- | ---: | ---: | ---: | ---: |
| p0 | 98,304 | 72,457 | 0.972326 | 0.0207% |
| p1 | 98,304 | 40,892 | 0.975703 | 0.1052% |

Bad means relative L2 dense-versus-selected attention output error > 0.01 (the screen's default threshold; calibration remains necessary). CAP-B uses oracle top-3072 plus recent and uniform landmarks; this does not establish deployable scorer quality. At 0.99 coverage, bad fractions among accepted were 0.0809% and 0.0877%, respectively. The JSON includes the other thresholds and synthetic diagnostics.

Timing: median full score pass 178,852 ns; coverage from precomputed LSE 7,130 ns, 15 repeats. This NumPy CPU microbenchmark excludes computing the LSEs and production integration; it is not production overhead.

CAP-A QSA captures were inventoried, but none contained the aligned selected/all LSE and dense-versus-sparse error arrays required for the real-data gate. Thus this result evaluates CAP-B only, not QSA proxy quality. No loader or gate changes were made. See the JSON receipt for file inventory, metrics, and limitations.
