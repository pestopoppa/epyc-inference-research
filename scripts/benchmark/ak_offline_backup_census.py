#!/usr/bin/env python3
"""Offline census of retained AutoKernel / wave receipts for backup promotion.

Inputs are frozen: each manifest file is read from a pinned git commit (or from
disk when untracked) and checked against its SHA-256. Wave 33 and C26 verdicts
are read from JSON fields; other lever verdicts are hand transcriptions, each
tied to a text anchor that must exist in its frozen source. No counterfactual is
ever imputed: anything not measured is ``unseen_missing``.
"""
import hashlib
import json
import subprocess
from collections import Counter
from functools import lru_cache
from pathlib import Path

REPOS = {'E': (Path('/mnt/raid0/llm/epyc-inference-research'), 'f29d91339'),
         'R': (Path('/mnt/raid0/llm/views/epyc-root-main'), 'ac70206eb')}
OUTPUT = Path('data/c26-campaign-20261207/AK-OFFLINE-BACKUP-PROMOTION-CENSUS-1.json')
HOLDOUT_FROM = '2026-12-06T00:00:00Z'
THRESHOLD = 0.10
MODES = ('keep', 'compile_fail', 'numeric_kld_fail', 'perf_drop_or_flat',
         'crash_or_canary_fail', 'unseen_missing')
K, C, N, P, X, U = MODES

# repo, source, last-change timestamp (mtime if untracked), sha256, path
FROZEN = """
E git 2026-12-06T19:01:53Z a9240b85a6cd9e7ffe9ec1aaf0d9ebe84b9b697fab7af33b3c25ed5a164677a1 data/gpu-mi210/qwen4_stage4_incr_input_declined_20261206.json
E git 2026-12-06T19:29:26Z 4b1d9ab0113ad678df54c2a086b7c795b87f8dabc3f24a14cc46aace4cbe3b8f data/gpu-mi210/qwen4_stage5b_kld_bisect_20261206.json
E git 2026-12-06T19:55:11Z 232fcf6d141d5069f0f78e899aac9db38012c65a962fa92f15d5b31a727ea157 data/gpu-mi210/qwen4_stage6_abba_and_32y_20261206.json
E git 2026-12-06T20:24:37Z fa9b68f4c0db95df519b3c8b74b2f567b76a3e8460e35074aa79a19dcf5040c2 data/gpu-mi210/qwen4_stage7_prefill_supernova_20261206.json
E git 2026-12-05T16:21:44Z f9c6a74c0c007392c17f9d62b4cbc583bd4210fa9a8951f19a38672207437ef1 data/gpu-mi210/qwen4_wave31_superchampion_97163a1a5_20261205.json
E git 2026-12-06T20:39:05Z 0198fa5c8b7c89024973f0b2f06f2772f2e7ec1e7aa56193e41a61baa641f765 data/gpu-mi210/qwen4_wave32_superchampion_final_cert_20261206.json
E git 2026-12-07T07:26:11Z 91ab6ccb40a2ec77e30cf4ea2d754ce643bcd80df4a064983fece9c15d7186b6 data/gpu-mi210/wave33_phase1_kld_24levers_20261207.json
E git 2026-12-07T08:04:39Z 03c066261cff7176abd74e1c0b46c68ea8e1e5065afc115cad00b2ea8cfd3138 data/gpu-mi210/wave33_phase2_tier1_abba_20261207.json
E git 2026-12-07T08:31:10Z 231e6957eac67c0c4de68bc9899613542ef35d04437fa46897454419fbdd4721 data/gpu-mi210/wave33_phase2_tier2_abba_20261207.json
E git 2026-12-07T09:14:26Z e96494801b32ae428dcfc7bf601122bc4f5b550ae103fab6022341094dd135b6 data/gpu-mi210/wave33_phase2_tier3_abba_20261207.json
E git 2026-12-07T09:33:41Z 577322172e51ad3ebf76ff74a0568c97ed728dcfd8948f56a216c9d0149e222a data/gpu-mi210/wave33_phase2_27b_rerun_20261207.json
E git 2026-12-07T10:18:55Z 9926999d9cc2288cf77c2583c224dfd0e4706bf8f1d942185bbcc753b8bf6456 data/gpu-mi210/wave33_phase3_combined_stack_20261207.json
E git 2026-12-07T10:40:54Z 20c1abf8ad12be8a5275b0e96a8d71538ea47251b8fd508c41c9d7b0d67477f5 data/gpu-mi210/wave33_q27_np4_bisect_20261207.json
E git 2026-12-07T10:33:33Z 4f06cfcd8336e4ba48e2805b3481f765343cf598b57a62f95b80c891b72fdf3b data/gpu-mi210/wave33_stage2_33i_v2_abba_20261207.json
E git 2026-12-07T10:28:18Z abc8e7f679e356c83b26e6edcd2d94b624f66b2ec9a507c14182c817cf03ea25 data/gpu-mi210/wave33_stage2_v2_kld_20261207.json
E git 2026-12-07T10:24:29Z 2d94fe8033d2da1b1b64914b6a08e1f355042647e72b9e8ece3e167256e72663 data/gpu-mi210/wave33b_27b_mixed_slot_abba_20261207.json
E disk 2026-12-03T21:50:28Z 3a4c66cedb5de84a5a1d4c4813e6d81d277f6723935c55b99239c6bee82248b5 data/c26-campaign-20261130/AK-ASM-T1-SPILL-R3.json
E git 2026-12-01T20:35:22Z ebd0263d1a3f2d06097276c5041c782398bf6405fd1e18edae91a6763f0cc31e data/c26-campaign-20261130/AK-GATE-HELD-DECLS-1.json
E git 2026-12-01T01:11:50Z 57d2ee72f61dbbc4384096d2d1578f73fbcfa6a73f9e62f8c145243bbb4cd3c0 data/c26-campaign-20261130/AKX-WAVE64-REDUCE-CODEGEN.json
E git 2026-12-01T10:47:54Z fce9ae4daf2d45f9a371d035f46f593f25f4b97126fdcf56012d590d876499d0 data/c26-campaign-20261130/C24-HIP-DPP-REDUCE-SMOKE-MI210.json
E git 2026-12-01T10:19:37Z faf37b9e253490301ae8282db5f53ef139f3a8c1528eab7f9c57079ca3b80544 data/c26-campaign-20261130/C24-I8PC-DIRECT-F16-PREFILL-MI210.json
E git 2026-12-02T22:19:59Z 32b890d264787792629b551b5b19f1e655e8bb7e9f347dc4482793c93a03f4e9 data/c26-campaign-20261130/DF2-HIPGRAPH-VERIFY-1-MI210.json
E git 2026-12-03T20:58:48Z 9e4336a23752f70a4b1ccc8a4abd51d600b9089366a5ade0e1dad07f5febdc09 data/c26-campaign-20261130/DF2-LB1-BACKEND-SAMPLING-AB-MI210.json
E git 2026-12-01T09:38:22Z a06a0b32c818c4f832f2b4e35698a932142fc5e0692286f978000fd23e886447 data/c26-campaign-20261130/DRAFT-HEAD-SVD-WIRE-NODES23.json
E git 2026-12-01T01:09:19Z 2fa85c9dd8946b5fa517389362c02e37264141d6d576b5049ad0e099fe3b5fca data/c26-campaign-20261130/F32-ROUTER-SPLITK-CENSUS.json
E git 2026-12-01T03:09:09Z 9d12dca582603d714824513049d0864e014b8d8a36a41beb5576ab430e490218 data/c26-campaign-20261130/IQ4-PERM-PLACEMENT.json
E git 2026-12-01T11:17:42Z 6428478679cf3ca2b973982466627010bff594dbcea6b832f904791bb1f7036b data/c26-campaign-20261130/KVU-19A-P3-SMOKE-MI210.json
E git 2026-12-02T21:34:27Z 1abf4fe021e579bbbbdf89223cd199829bad420fad1dad742e464cd3f4cb74a0 data/c26-campaign-20261130/MMID-UB-CEIL-2-C21-VS-C27R17-MI210.json
E git 2026-12-01T06:19:43Z 0643dd2761975a9799536829824db0372fa6a6d09b462c8057ec3d75bda4d754 data/c26-campaign-20261130/NARIQ-IMX-1.json
E git 2026-12-02T18:02:43Z 013d2d1a9e2f3c71caba6250e2b3572a1caa6957ad4aa0da6bcdbd205c675b04 data/c26-campaign-20261130/POST1129-CPU-NONWEIGHT-LEVERS-PER-LEVER-NODES23.json
E git 2026-12-02T21:50:08Z 0ef7eebc3e5c0e43874f3241cb012a3803fdb14e3e5a74fd7dfdb726ebb121f3 data/c26-campaign-20261130/Q38P-2-IQ4XS-DRAFT-HEAD-48T-NODES23.json
E git 2026-12-03T14:06:24Z 0913d002404eef8dec0f457f723e8561320716a541ac13d58d2e2a52d1a104ca data/c26-campaign-20261130/RES-VMAB-1A-NOREPACK-Q38FN-48T.json
E git 2026-12-02T00:13:57Z 67d28d8374970c4bb774fde7e9b8b7ea3265e01c2d2bbc8a23c492b4e1d9093a data/c26-campaign-20261130/S1-WAVE10-GPU-BW-ABBA-MI210.json
E git 2026-12-02T01:11:48Z 5ba800072073824741553f30edb50ae328fab491300ac408efbf2a119368296a data/c26-campaign-20261130/S2-LSA-IQK-NATIVE-35B-D32K-24T-NODE1.json
E git 2026-12-02T01:11:48Z 061f8e26455caf5e47f210da10910761458152651c43489e022918e258615870 data/c26-campaign-20261130/S2-LSA-IQK-NATIVE-35B-D32K-48T-NODES23.json
E disk 2026-12-01T23:51:43Z dbaccb148d4f38c8c5631d68a68d2596377004afa4ea9a27a1c6ffa7c463fd08 data/c26-campaign-20261130/S2-LSA-IQK-NATIVE-PARITY-24T-NODE1.json
E disk 2026-12-02T03:52:53Z 9187857e22c428b244f3bcadede8c3d1978607768a40cf5947a581471a0593ad data/c26-campaign-20261130/S2-Q38FN-MTP-D5-D64K-48T-NODES23.json
E git 2026-12-02T01:11:48Z 679ad0949febe49f40f55776671646e04dd1bd1ffbff267c97bd62ad29ee07bc data/c26-campaign-20261130/S2-Q38FN-SPARSE-TOPK-D32K-48T-NODES23.json
E git 2026-12-02T22:33:20Z 0f29ed38b81deab3e67026f88f7123b7bfb74eae3b8331eaf3ee4dd9901017f1 data/c26-campaign-20261130/S2-WAVE24-Q38FN-48T-NODES23.json
E git 2026-12-03T03:59:44Z f0b1aba7855f12a5c81ca027f215949a98aaf642924df1fda163812d4abe8f10 data/c26-campaign-20261130/S2-WAVE28-Q38FN-48T-NODES23.json
E git 2026-12-04T11:16:22Z cabb22c2706d9823eadd449df1825287938d2929896139f0ce8d0815d31cd9b8 data/c26-campaign-20261130/V12-CAFE7-MXFP4-MI210.json
E git 2026-12-04T11:32:56Z e9594540ede5894b10fe6304f0ed224247b86168f360f9207676abad4a415963 data/c26-campaign-20261130/V12-DF2-CONV-SEL-FUSE-MI210.json
E git 2026-12-04T10:41:37Z 0266b796704141eb6573186d5f280551a7fb8c4cca433f186ae7a795c251f157 data/c26-campaign-20261130/V12-LI-MFMA-MI210.json
E git 2026-12-04T11:08:34Z c55424d38446284ce69146582a875b6b0f2231cab197f39033a2490c1b7d3628 data/c26-campaign-20261130/V12-MOE-MMQ-MI210.json
E git 2026-12-01T20:44:57Z d5aa8a94a71b7afc1166349c1e712c0e111219067608b9aaf0492b22f6c87292 data/c26-campaign-20261130/WAVE6-LSA-CPU-SPARSE-48T-NODES23.json
E git 2026-12-02T21:00:52Z 62b2a0dcc5e67bb1e107bb203c47b3b3e335fb7b68a1d8c8c911c0230f58d70d data/c26-campaign-20261130/WRAP8-STATIC-CHUNKS-W22-48T-NODES23.json
E git 2026-12-02T22:14:06Z 3b1b5bcc4e021d02b1bda08f38cd043daad11694a6328d3e08c19398afc411aa data/c26-campaign-20261130/XFER-4B-IQK-IQ4NL-PREFILL-AND-QUALITY-48T-NODES23.json
E git 2026-12-01T02:02:37Z c6b0d451312fef4af250fa2e72416feb01bddddb103d1bd8a05da63f1cba6908 data/c26-campaign-20261130/c26_gdn_arm1_sublayer_verdict.json
E git 2026-12-01T01:09:19Z 9c6a18868863845c029e22f7ec9727937a83ea21718988858a3e437882e46813 data/c26-campaign-20261130/c26_gdn_arm2_ozaki_drop_verdict.json
E git 2026-12-01T01:09:19Z f05809a25de677848b1fee68d6d84e32b7a2c8c9002e23b89b95858758936de4 data/c26-campaign-20261130/c26_rf7_multiseq_closure_ce91b69d2.json
E git 2026-12-01T03:16:48Z 5815756a792002096e269c553b9fe236b4611e0cd2e84de49145f58dfefb4258 data/c26-campaign-20261130/AK-CHAIN-ABT-FUTILITY.json
E git 2026-12-01T03:58:38Z 1d58cef767a9bef9ec9e61707b57850e4cbbdf5a52f939ad2214715b88bfe808 data/c26-campaign-20261130/AK-EVAL-FUT.json
R git 2026-12-05T14:56:42Z 9a2c252db6aa11a0e195edf63d863b0dcb15b5aa862165ae87c7cbc07d8ad644 progress/2026-12/2026-12-04-antigravity-s1-gpu.md
R git 2026-12-07T01:57:25Z bed6cf2cbd9f8bc91fe7d3d7be155b8eff46030cb53172f1703f61895d1563aa progress/2026-12/2026-12-06-s1.md
R git 2026-12-07T11:06:21Z a33280fbe4ac8caab87d88ad5dcf1cecd41a1ec19ab9ab7a338adfa57eafa1c2 progress/2026-12/2026-12-07-s1.md
"""

# C26 files: JSON path of each candidate verdict ('' is the file's top level).
C26 = {
    'AK-GATE-HELD-DECLS-1': ('/declarations/0/evidence', '/declarations/1/evidence'),
    'AKX-WAVE64-REDUCE-CODEGEN': tuple(f'/per_item_outcomes/{i}' for i in range(3)),
    'C24-HIP-DPP-REDUCE-SMOKE-MI210': ('',), 'C24-I8PC-DIRECT-F16-PREFILL-MI210': ('',),
    'DF2-HIPGRAPH-VERIFY-1-MI210': ('', '/wave28_bucket_pool_prior_result'),
    'DF2-LB1-BACKEND-SAMPLING-AB-MI210': ('/decision',), 'DRAFT-HEAD-SVD-WIRE-NODES23': ('',),
    'F32-ROUTER-SPLITK-CENSUS': ('',),
    'IQ4-PERM-PLACEMENT': tuple(f'/wave64_placement_pricing/alternative_placements/{i}'
                                for i in range(4)),
    'KVU-19A-P3-SMOKE-MI210': ('',), 'MMID-UB-CEIL-2-C21-VS-C27R17-MI210': ('',),
    'NARIQ-IMX-1': ('',),
    'POST1129-CPU-NONWEIGHT-LEVERS-PER-LEVER-NODES23': tuple(
        '/levers/' + x for x in ('LLAMA_KV_PREV_FAST', 'GGML_Q38FN_GDNPROJ_FUSE',
                                 'GGML_CONV_STATE_FWD', 'GGML_IQK_IQ4_NL',
                                 'GGML_IQK_IQ3S_REUSE', 'GGML_CPU_TOPK_SELECT')),
    'Q38P-2-IQ4XS-DRAFT-HEAD-48T-NODES23': ('',), 'RES-VMAB-1A-NOREPACK-Q38FN-48T': ('',),
    'S1-WAVE10-GPU-BW-ABBA-MI210': ('',), 'S2-LSA-IQK-NATIVE-35B-D32K-24T-NODE1': ('',),
    'S2-LSA-IQK-NATIVE-35B-D32K-48T-NODES23': ('',), 'S2-LSA-IQK-NATIVE-PARITY-24T-NODE1': ('',),
    'S2-Q38FN-MTP-D5-D64K-48T-NODES23': ('',), 'S2-Q38FN-SPARSE-TOPK-D32K-48T-NODES23': ('',),
    'S2-WAVE24-Q38FN-48T-NODES23': ('/summary/negative_ablation',),
    'S2-WAVE28-Q38FN-48T-NODES23': ('/wave27_causal_ablation_48t',),
    'V12-CAFE7-MXFP4-MI210': ('',), 'V12-DF2-CONV-SEL-FUSE-MI210': ('',),
    'V12-LI-MFMA-MI210': ('',), 'V12-MOE-MMQ-MI210': ('',),
    'WAVE6-LSA-CPU-SPARSE-48T-NODES23': ('',), 'WRAP8-STATIC-CHUNKS-W22-48T-NODES23': ('',),
    'XFER-4B-IQK-IQ4NL-PREFILL-AND-QUALITY-48T-NODES23': ('',),
    'c26_gdn_arm1_sublayer_verdict': ('',), 'c26_gdn_arm2_ozaki_drop_verdict': ('',),
    'c26_rf7_multiseq_closure_ce91b69d2': ('',),
}
VERDICTS = {
    **dict.fromkeys(('KEEP', 'KEEP_V12', 'KEEP_EXACT_BELOW_3PCT_GATE',
                     'PASS_KEEP_WAVE10_PRIZE1_AND_PRIZE2_ZERO_SPILLS_MI210'), K),
    **dict.fromkeys(('DROP', 'FAIL_PERF_REGRESS', 'CLOSE_FUTILITY', 'NO_KEEP', 'NEUTRAL',
                     'FUTILITY_STOP', 'DROP_FUTILITY', 'DROP_BELOW_2SE_FUTILITY',
                     'REJECT_STRICTLY_WORSE', 'REJECT_NO_SERVED_GAIN_AND_CLIFF_RISK',
                     'REJECT_OCCUPANCY_CLIFF', 'REJECT_NO_REPACK_PERF_COST',
                     'DROP (keep GGML_TINY_SOLO_MAX=4096)'), P),
    **dict.fromkeys(('CORRECTNESS-FAIL', 'FAIL_CORRECTNESS', 'FAIL_DRIFT',
                     'DROP_NONEXACT_D1K_REGRESS'), N),
    **dict.fromkeys(('PENDING', 'STOP_IMMATERIAL', 'FAIL_LSA_NOT_ENGAGED',
                     'DEFER_ONLY_J16_FB0_THEORETICAL_NOT_BOTTLENECK'), U),
    **dict.fromkeys(('FAIL_COMPILE_ROCM62_OCP_FP8', 'FAIL_COMPILE_ROCM62_SCAN_H_WAVEFRONTSIZE',
                     'FAIL_COMPILE_ROCM62_REDUCE_H_WAVEFRONTSIZE'), C),
}

NOTE4 = '2026-12-04-antigravity-s1-gpu'
NOTE7 = '2026-12-07-s1'
S4, S5B = 'qwen4_stage4_incr_input_declined_20261206', 'qwen4_stage5b_kld_bisect_20261206'
S6, S7 = 'qwen4_stage6_abba_and_32y_20261206', 'qwen4_stage7_prefill_supernova_20261206'
W31 = 'qwen4_wave31_superchampion_97163a1a5_20261205'
CERT = 'qwen4_wave32_superchampion_final_cert_20261206'
P1 = 'wave33_phase1_kld_24levers_20261207'
V2KLD = 'wave33_stage2_v2_kld_20261207'


def t(source, anchor, outcome, levers):
    """Transcribed verdicts sharing one source anchor."""
    return [(source, x, outcome, anchor) for x in levers.split(',')]


TRANSCRIBED = [
    *t(NOTE4, 'Wave 8B (`router+topksoftmax`):** **DECLINED**', P, '8B'),
    *t(NOTE4, 'Wave 8C (`gdn` CTAS=4): DECLINED', N, '8C'),
    *t(NOTE4, 'full R1+R3+R5+8A+8D stack', K, '8A,8D'),
    *t(NOTE4, 'Wave 9B (single-wave64 `topksoftmax_256x8`): DECLINED', N, '9B'),
    *t(NOTE4, 'Wave 10B DECLINED', P, '10B'),
    *t(NOTE4, '`12A` (MoE YT=2', P, '12A,11B-1'),
    *t(NOTE4, 'Wave 17E DECLINED & REVERTED', P, '17E'),
    *t(NOTE4, 'Wave 17G DECLINED pre-GPU', U, '17G'),
    *t(NOTE4, 'Wave 17F-Fix DECLINED & REVERTED', P, '17F-Fix'),
    *t(NOTE4, 'Wave 17I-B (F16 SET_ROWS fusion', N, '17I-B'),
    *t(NOTE4, 'Wave 17J-Inline', P, '17J-Inline'),
    *t(NOTE4, 'Wave 17H-b', P, '17H-b'),
    *t(NOTE4, 'Wave 18B-FA', P, '18B-FA'),
    *t(NOTE4, 'Wave 17B (SLC non-evicting', P, '17B'),
    *t(NOTE4, 'Waves 20A and 20B both DECLINED', P, '20A,20B'),
    *t(NOTE4, 'Wave 24B (fused router+topk) DECLINED', P, '24B'),
    *t(NOTE4, 'KEPT 10 verified zero-KLD winners', K,
       '28E+30C,29A-R2,29B,29D,29E,29G,29I-Fix-R2,30A,30B,30D'),
    *t(NOTE4, '**Cleanly DECLINED & REVERTED:** 29C, 29F, 29H', P, '29C,29F,29H'),
    *t(W31, '"wave": "W31D+W31F"', K, '31D,31F'),
    *t(W31, '"wave": "W31C"', K, '31C'),
    *t(W31, '"wave": "W31J"', K, '31J'),
    *t(W31, '"wave": "31B"', P, '31B,31G,31H'),
    *t(W31, '95.1% KLD', N, '31E'),
    *t(W31, '"audited_empty"', U, '31I,31A'),
    *t(S4, '"verdict": "DECLINED"', P, 'QSA_INCR_INPUT'),
    *t(S5B, '"sole_culprit": "Wave 32L', N, '32L'),
    *t(S6, '"per_feature_abba_decline_revert"', P, '32J,32M,32N-V1,32O_UP,32P,32U'),
    *t(S6, '"32R=2_MoE_emit"', K, '32R'),
    *t(S7, '32L-FIX eliminates', K, '32L-FIX'),
    *t(S7, 'Fix A (32N-V2) kept default-on', K, '32N-V2-FixA'),
    *t(S7, 'Fix B declined', P, '32N-V2-FixB'),
    *t(CERT, '"default_on_winners"', K,
       '32B-1,32B-2,32F-2,32G,32H,32I,32K,32O_CMIX,32Q,32S,32T,32V,32W,32X,32Y,32Z'),
    *t(CERT, '"default_off_or_declined"', P, '32R'),
    *t(P1, '"kld_reject_levers"', N, '33O,33Z'),
    *t(V2KLD, '33O-v2 halved KLD', N, '33O-v2'),
    *t('wave33b_27b_mixed_slot_abba_20261207', '"off_on": false', N, '33B-mixed-slot'),
    *t('wave33_phase2_27b_rerun_20261207', '(33S-v2)', U, '33S-v2'),
]
# Audited verdicts that supersede the harness KEEP in the tier-3 receipt.
OVERRIDES = {'33E': (P, '`33E`: plain decode regressed'),
             '33Y': (P, '`33Y`: `q4_pp2048` `+6.09%` was a cold-start'),
             '33D': (X, '`LLAMA_QSA_INCR_INPUT=1` aborts `test-mixed-slot-graph-reuse`')}
# Same mechanism under a different label. Revisions share a family.
FAMILY = {'33I-v2': '33I', '33O-v2': '33O', '32L-FIX': '32L', '32N-V1': '32N',
          '32N-V2-FixA': '32N', '32N-V2-FixB': '32N', '33D': 'QSA_INCR_INPUT',
          '33S-v2': '33S', '33B-mixed-slot': '33B'}
REVISED = {'33I-v2', '33O-v2', '32L-FIX', '32N-V2-FixA'}
# Evaluations spent after a rejection: revisions, plus recorded bisect arms.
FOLLOWUP_ROWS = {'33I-v2', '33O-v2', '32L-FIX', '32N-V2-FixA', '32N-V2-FixB'}
BISECT_ARMS = ((S5B, '11-arm', 11), ('wave33_q27_np4_bisect_20261207', '"both_33K_33N"', 3))
# name, source, anchor, status: rescued / not_rescued / unseen_missing (never split)
COMPOSITES = (
    ('wave8_stack', NOTE4, 'Dropping 8C restores', 'rescued'),
    ('wave29_30_mega_gate', NOTE4, 'Wave 29+30 ABBA isolation DONE', 'rescued'),
    ('wave32_stage5_b4_kld', S5B, '"zero_kld_verified_both_models"', 'rescued'),
    ('wave32nv2_both_fixes', S7, 'Fix B declined', 'rescued'),
    ('wave33_phase1_canary', P1, 'solely due to pre-existing', 'rescued'),
    ('wave33_phase3_stack', 'wave33_q27_np4_bisect_20261207', '"only_33K"', 'rescued'),
    ('v12_moe_mmq_two_prs', 'V12-MOE-MMQ-MI210', '"NEUTRAL"', 'unseen_missing'),
    ('33W_moe_red_plus_ssm', NOTE7, '`33W` (`moe-red+ssm` flat', 'unseen_missing'),
)


def manifest():
    entries = []
    for line in FROZEN.split('\n'):
        if not line:
            continue
        repo, source, stamp, digest, rel = line.split()
        entries.append({'path': str(REPOS[repo][0] / rel), 'sha256': digest,
                        'timestamp': stamp, 'read_from': source,
                        'git_commit': REPOS[repo][1] if source == 'git' else None,
                        'split': 'train' if stamp < HOLDOUT_FROM else 'holdout'})
    return entries


@lru_cache(maxsize=None)
def read(path, commit, digest):
    path = Path(path)
    if commit:
        repo = next(r for r, _ in REPOS.values() if path.is_relative_to(r))
        raw = subprocess.run(['git', '-C', str(repo), 'show',
                              f'{commit}:{path.relative_to(repo)}'],
                             check=True, capture_output=True).stdout
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'hash mismatch: {path}')
    return raw.decode()


def verdict(upper_bound, measured=None):
    """DROP if even the bound misses; GO needs measured savings at the threshold."""
    if upper_bound is None or upper_bound < THRESHOLD:
        return 'DROP'
    return 'GO' if measured is not None and measured >= THRESHOLD else 'DROP'


def collect(docs):
    """Return (source, candidate, outcome, evidence) for every recorded verdict."""
    def anchored(source, anchor):
        if anchor not in docs[source][1]:
            raise ValueError(f'missing anchor in {source}: {anchor}')

    found = []
    for source, pointers in C26.items():
        doc = json.loads(docs[source][1])
        for pointer in pointers:
            node = doc
            for part in pointer.split('/')[1:]:
                node = node[int(part) if isinstance(node, list) else part]
            raw = node['outcome' if source.startswith('AKX-WAVE64') else 'verdict']
            found.append((source, source + pointer, VERDICTS[raw], f'json:{raw}'))
    source = 'AK-ASM-T1-SPILL-R3'
    for kernel, row in json.loads(docs[source][1])['kernels'].items():
        found.append((source, f'{source}/{kernel}', VERDICTS[row['verdict']],
                      f"json:{row['verdict']}"))
    for tier in ('phase2_tier1_abba', 'phase2_tier2_abba', 'phase2_tier3_abba',
                 'phase2_27b_rerun'):
        source = f'wave33_{tier}_20261207'
        for lever, row in json.loads(docs[source][1])['levers'].items():
            raw = row['abba']['verdict']
            outcome = {'KEEP': K, 'DROP': P, 'INCOMPLETE': U}[raw]
            evidence = f'json:{raw}'
            if tier == 'phase2_tier3_abba' and lever in OVERRIDES:
                outcome, anchor = OVERRIDES[lever]
                anchored(NOTE7, anchor)
                evidence = f'json:{raw}; audit override: {anchor}'
            found.append((source, lever, outcome, evidence))
    source = 'wave33_stage2_33i_v2_abba_20261207'
    raw = json.loads(docs[source][1])['33I_v2']['abba']['verdict']
    found.append((source, '33I-v2', {'KEEP': K, 'DROP': P}[raw], f'json:{raw}'))
    source = 'wave33_q27_np4_bisect_20261207'
    bisect = json.loads(docs[source][1])
    for lever, outcome in (('33K', K), ('33N', P)):
        gain = bisect[f'only_{lever}']['gain']
        if (gain > -0.01) != (outcome == K):
            raise ValueError(f'bisect gain contradicts verdict: {lever}')
        found.append((source, lever, outcome, f'json:only_{lever}.gain={gain:.5f}'))
    for source, lever, outcome, anchor in TRANSCRIBED:
        anchored(source, anchor)
        found.append((source, lever, outcome, f'transcribed: {anchor}'))
    for source, anchor, _ in BISECT_ARMS:
        anchored(source, anchor)
    for _, source, anchor, _ in COMPOSITES:
        anchored(source, anchor)
    return found


def false_prunes(rows):
    """First rejection of a family against its later decided evaluations."""
    families = {}
    for row in sorted(rows, key=lambda r: r['timestamp']):
        if row['outcome'] != U:
            families.setdefault(row['family'], []).append(row)
    pairs = []
    for family, history in families.items():
        first = next((r for r in history if r['outcome'] != K), None)
        later = [r for r in history if first and r['timestamp'] > first['timestamp']]
        if later:
            flip = next((r for r in later if r['outcome'] == K), None)
            end = flip or later[-1]
            pairs.append({'family': family, 'rejected': first['candidate'],
                          'later': end['candidate'], 'flipped_to_keep': bool(flip),
                          'revised_implementation': end['candidate'] in REVISED})

    def ratio(subset):
        hits = sum(p['flipped_to_keep'] for p in subset)
        return {'numerator': hits, 'denominator': len(subset),
                'rate': hits / len(subset) if subset else None}

    return {**ratio(pairs),
            'same_implementation': ratio([p for p in pairs if not p['revised_implementation']]),
            'revised_implementation': ratio([p for p in pairs if p['revised_implementation']]),
            'pairs': pairs}


def census():
    entries = manifest()
    docs = {Path(e['path']).stem: (e, read(e['path'], e['git_commit'], e['sha256']))
            for e in entries}
    rows = []
    for source, candidate, outcome, evidence in collect(docs):
        entry = docs[source][0]
        rows.append({'source': entry['path'], 'timestamp': entry['timestamp'],
                     'split': entry['split'], 'candidate': candidate,
                     'family': FAMILY.get(candidate, candidate),
                     'outcome': outcome, 'evidence': evidence})

    def breakdown(subset):
        counts = Counter(r['outcome'] for r in subset)
        return {mode: counts[mode] for mode in MODES}

    status = Counter(c[3] for c in COMPOSITES)
    rescued, unsplit = status['rescued'], status['unseen_missing']
    total = len(COMPOSITES)
    evaluated = [r for r in rows if r['outcome'] != U]
    arms = sum(n for *_, n in BISECT_ARMS)
    # 33K/33N bisect rows are already counted by their three recorded arms.
    bisect_rows = sum(r['source'].endswith('q27_np4_bisect_20261207.json') for r in evaluated)
    followups = sum(r['candidate'] in FOLLOWUP_ROWS for r in evaluated) + arms
    # The 11 stage-5B arms have no row of their own; add them to the denominator.
    slots = len(evaluated) - bisect_rows + arms
    bound = followups / slots
    futility = json.loads(docs['AK-EVAL-FUT'][1])['replay_live_13_dbs']['gpu_bench_loop_memory']
    return {
        'scope': 'offline census of the frozen manifest; selected, not exhaustive',
        'coverage_gaps': [
            'Only files with a listed candidate verdict are parsed.',
            'CPU progress notes and 12-02/03 narrative-only verdicts are not transcribed.',
            'gpu-mi210 has no materialized JSON; those receipts are read from git.',
            'Transcribed verdicts are hand-classified; anchors check presence, not meaning.',
        ],
        'manifest': entries,
        'holdout_from': HOLDOUT_FROM,
        'outcomes': rows,
        'failure_breakdown': breakdown(rows),
        'failure_breakdown_by_split': {s: breakdown([r for r in rows if r['split'] == s])
                                       for s in ('train', 'holdout')},
        'false_prune': false_prunes(rows),
        'backup_rescue': {
            'composites': [{'name': n, 'status': s} for n, _, _, s in COMPOSITES],
            'observed_rescued': rescued, 'bisected': total - unsplit,
            'unseen_missing': unsplit,
            'lower_bound': rescued / total, 'upper_bound': (rescued + unsplit) / total,
        },
        'slot_savings': {
            'baseline': 'AK-CHAIN-ABT-FUTILITY', 'threshold': THRESHOLD,
            'followup_slots': followups, 'total_slots': slots, 'upper_bound': bound,
            'measured': None,
            'assumption': 'Generous: backup promotion removes every revision and bisect slot.',
            'futility_reference': {'saved_pairs': futility['saved'], 'pairs': futility['pairs'],
                                   'note': 'Different population; not a matched replay.'},
        },
        'verdict': verdict(bound),
        'verdict_basis': (
            'DROP: even the generous bound misses the threshold' if bound < THRESHOLD else
            'DROP: bound clears the threshold but no matched replay measures savings; '
            'inconclusive, not proof of no benefit'),
    }


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(census(), indent=2) + '\n')


if __name__ == '__main__':
    main()
