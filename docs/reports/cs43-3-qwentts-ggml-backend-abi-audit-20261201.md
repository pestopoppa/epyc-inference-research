# CS-43.3: `GGML_BACKEND` & `QT_ABI_VERSION` Launcher Audit for Upstream-Based `qwentts.cpp` Packaging

- **Task ID**: `CS-43.3` (`handoffs/active/speech-and-multimodal.md:298-300`)
- **Date (UTC)**: `2026-12-01`
- **Audit Scope**: Zero-compute, zero-GPU, read-only source & binary linkage audit (no launchers modified while `production-speech-v1` serves)
- **Prior Baseline Reference**: [`docs/reference/speech/cs43-3-ggml-backend-audit.md`](file:///workspace/docs/reference/speech/cs43-3-ggml-backend-audit.md) (2026-10-22)
- **Machine-Readable Receipt**: [`data/c26-campaign-20261130/CS-43-3-QWENTTS-ABI-AUDIT.json`](file:///workspace/repos/epyc-inference-research/data/c26-campaign-20261130/CS-43-3-QWENTTS-ABI-AUDIT.json)

---

## 1. Pinned Repository & Binary State

| Component | Path | Branch / Tag | Exact `HEAD` SHA / Digest | Clean? |
|---|---|---|---|---|
| `epyc-root` | `/workspace` | `main` (governance) | `e33d5ca1d008ff408043d38097334dac2d982573` | Read-only checked |
| `epyc-orchestrator` | `/workspace/repos/epyc-orchestrator` | — | `907040b27c9b98f34f907aba3131b8095d572278` | Untouched (read-only) |
| `epyc-inference-research` | `/workspace/repos/epyc-inference-research` | — | `ae2cb154a349fe597d1ccdfe9f675d383e8e3fa0` | Audit artifacts added here |
| `qwentts.cpp` (FROZEN) | `/mnt/raid0/llm/qwentts.cpp` | `production-speech-v1` | `2c1b5182e7e9f1acaa04405ff21747d8a7acf4d5` | Clean (`git status --porcelain` empty) |
| Frozen `tts-server` | `/mnt/raid0/llm/qwentts.cpp/build/tts-server` | `production-speech-v1` | SHA-256 `369fc2f1de88e41f4459e1f56c0e962035e20984acf0ea2d4678f602232ff654` | Matches freeze ratification |
| Frozen `qwen-tts` | `/mnt/raid0/llm/qwentts.cpp/build/qwen-tts` | `production-speech-v1` | SHA-256 `1781c49cef8d9c079ca7d50cb8c84704d698701f20cee9806fba3ecd3067c311` | Read-only checked |

---

## 2. Frozen vs Upstream `qwentts.cpp` Semantics

Verified directly on `/mnt/raid0/llm/qwentts.cpp` (`2c1b5182e7e9f1acaa04405ff21747d8a7acf4d5`):

1. **`GGML_BACKEND` reader in frozen `production-speech-v1`**:
   - `src/backend.h:105-115`: `const char * force_backend = std::getenv("GGML_BACKEND");` selects `ggml_backend_init_by_name(...)` when set, otherwise `ggml_backend_init_best()`.
   - Confirmed in compiled frozen binaries via `strings` (`2` occurrences of `GGML_BACKEND` in both `tts-server` and `qwen-tts`).
2. **Upstream `01b6127` delta**:
   - Upstream `01b6127` removed the `GGML_BACKEND` environment variable in favor of `--device <name>` (e.g., `--device CPU`) and `qt_init_params.device`, and bumped `QT_ABI_VERSION` (`5 -> 6`, `QT_ABI_MIN_VERSION 5`; frozen tree is at `QT_ABI_VERSION 4`, `QT_ABI_MIN_VERSION 4` at `src/qwen.h:62,68`, checked in `src/qwen.cpp:332-336,564` and `tests/abi-c.c:80,147,165`).
   - On an upstream-based binary without `--device`, device selection falls back to `ggml_backend_init_best()`, and any stale `GGML_BACKEND=CPU` environment variable is **silently ignored**.
   - **Rule**: No launcher is edited while `production-speech-v1` serves (`GGML_BACKEND=CPU` is required for the frozen binary). All replacements below apply **only** when packaging/promoting an upstream-based `qwentts.cpp` candidate.

---

## 3. Exhaustive `GGML_BACKEND` Hit Audit Table (Three Repos)

Exact-word `GGML_BACKEND` matches across `epyc-orchestrator`, `epyc-inference-research`, and `epyc-root` (excluding unrelated ggml symbols `GGML_BACKEND_DL`, `GGML_BACKEND_PATH`, `GGML_BACKEND_BUILD`, `GGML_BACKEND_SHARED`, `GGML_BACKEND_DEVICE_TYPE_*`, `GGML_BACKEND_BUFFER_USAGE_*`, `GGML_BACKEND_SPLIT_AXIS_*`, and `artifacts/ni05/**` captured copies).

| # | Repo | File & Exact Line(s) | Current Code / Env / Text | Classification | Action / `--device` Replacement for Upstream ABI >= 5 Candidate |
|---|---|---|---|---|---|
| 1 | `epyc-orchestrator` | [`orchestration/launch_manifest.yaml`](file:///workspace/repos/epyc-orchestrator/orchestration/launch_manifest.yaml#L938-L966) (`:938`, `:962`) | `:962` `env.GGML_BACKEND: "CPU"` on `:9002` `aux_services.tts` (`argv` at `:951-956`); `:938` comment `# Same frozen production-speech-v1 binary; GGML_BACKEND=CPU + HIP_VISIBLE_DEVICES=-1` | **Active production launcher** | **Replace on promotion**: add `"--device", "CPU"` to `argv` (`:951-956`), remove `GGML_BACKEND: "CPU"` from `env`, keep `HIP_VISIBLE_DEVICES: "-1"`, update `:938` comment. |
| 2 | `epyc-orchestrator` | [`tests/unit/test_aux_service_env.py`](file:///workspace/repos/epyc-orchestrator/tests/unit/test_aux_service_env.py#L314-L320) (`:316`) | `assert tts.env.get("GGML_BACKEND") == "CPU"` | **Active unit test** (guards #1) | **Update with #1**: assert `"--device"` and `"CPU"` in `tts.argv` (and `"GGML_BACKEND" not in tts.env`). |
| 3 | `epyc-orchestrator` | [`tests/unit/test_tts_thread_flag_launch.py`](file:///workspace/repos/epyc-orchestrator/tests/unit/test_tts_thread_flag_launch.py#L46-L48) (`:46`, `:48`) | `:46` `assert env['GGML_BACKEND'] == 'CPU' and env['HIP_VISIBLE_DEVICES'] == '-1'`; `:48` `no_shim = service._replace(env={'GGML_BACKEND': 'CPU', 'HIP_VISIBLE_DEVICES': '-1'})` *(new since 2026-10-22 audit)* | **Active unit test** (KVU-11c thread-flag prep) | **Update with #1**: update assertions/fixture once `launch_manifest.yaml` replaces `GGML_BACKEND` with `--device CPU` in `argv`. |
| 4 | `epyc-orchestrator` | [`tests/unit/test_env_attestation.py`](file:///workspace/repos/epyc-orchestrator/tests/unit/test_env_attestation.py#L87-L91) (`:88-89`, `:91`) | `svc = types.SimpleNamespace(env={"GGML_BACKEND": "CPU"})`; `fake_proc[14] = ("/x/tts-server", {"GGML_BACKEND": "GPU"})`; `assert r.verdict == "failed" and "GGML_BACKEND" in r.errors[0]` | **Unit test fixture only** | Generic env mismatch fixture; optionally switch fixture key to `HIP_VISIBLE_DEVICES` on promotion (no binary dependency). Note: env attestation alone will no longer prove device selection after `GGML_BACKEND` removal. |
| 5 | `epyc-orchestrator` | [`scripts/server/stack_env.py`](file:///workspace/repos/epyc-orchestrator/scripts/server/stack_env.py#L263-L265) (`:263-265`) | `# Ambient GGML_* must not reach a different kernel (whisper.cpp / qwentts.cpp run their own ggml generation).` + `strip_ambient_ggml(env, declared_env, keep_iqk=False)` | **Active launcher helper (safe)** | No literal `GGML_BACKEND`; no change needed (continues stripping ambient `GGML_*`). |
| 6 | `epyc-inference-research` | [`scripts/voice/turn_taking/tt_render_pipeline.py`](file:///workspace/repos/epyc-inference-research/scripts/voice/turn_taking/tt_render_pipeline.py#L107) (`:107`, spawn at `:194-196`) | `e.update({"HIP_VISIBLE_DEVICES": "-1", "GGML_BACKEND": "CPU", ...})`; spawns `qwen-tts` at `:194-195` without `--device` | **Active render pipeline** | **Replace on candidate runs**: add `"--device", "CPU"` to `argv` (`:194-195`) and remove `"GGML_BACKEND": "CPU"` from `tts_env()` (`:107`). |
| 7 | `epyc-inference-research` | [`scripts/speech/g1_cascade/g1_cascade_language.py`](file:///workspace/repos/epyc-inference-research/scripts/speech/g1_cascade/g1_cascade_language.py#L222-L252) (`:222`, `:248`, spawn at `:251-252`) | `:222` linkage env & `:248` `qwen-tts` env both set `"GGML_BACKEND": "CPU"`; spawns `qwen-tts` at `:251-252` *(new since 2026-10-22 audit)* | **Active G1 eval script** | **Replace on candidate runs**: add `"--device", "CPU"` to `argv` (`:251-252`) and drop `"GGML_BACKEND": "CPU"` from `:222, :248`. |
| 8 | `epyc-inference-research` | [`orchestration/model_registry.yaml`](file:///workspace/repos/epyc-inference-research/orchestration/model_registry.yaml#L2469) (`:2469`) | `# Same frozen production-speech-v1 binary with GGML_BACKEND=CPU + HIP_VISIBLE_DEVICES=-1, pinned` | **Comment only** | Reword comment upon candidate promotion (`--device CPU`). |
| 9 | `epyc-inference-research` | [`data/turn-taking-cs45-v1/pins.json`](file:///workspace/repos/epyc-inference-research/data/turn-taking-cs45-v1/pins.json#L81) (`:81`) | `"use": "READ-ONLY CLI on CPU (GGML_BACKEND=CPU, HIP_VISIBLE_DEVICES=-1, ...)"` | **Hash-pinned corpus evidence** | **Do not edit** (frozen v1 measurement provenance). |
| 10 | `epyc-inference-research` | [`artifacts/speech_cpu_realtime_20260924/speech_cpu_bench.py`](file:///workspace/repos/epyc-inference-research/artifacts/speech_cpu_realtime_20260924/speech_cpu_bench.py#L7) (`:7`, `:113`), `README.md:39,161,336`, `raw/pids_started.txt:11,13,15,17,20,24,30` | `env = {"HIP_VISIBLE_DEVICES": "-1", "GGML_BACKEND": "CPU", ...}` | **Historical / re-runnable bench** | Keep historical record intact; if `speech_cpu_bench.py` is re-run against an upstream candidate, pass `--device CPU` in argv and drop `GGML_BACKEND`. |
| 11 | `epyc-root` | [`artifacts/qwentts_threadpool_20261020/scripts/corr_qwentts.py`](file:///workspace/artifacts/qwentts_threadpool_20261020/scripts/corr_qwentts.py#L42) (`:42`), `timing.py:181`, `timing_tune.py:185`; [`artifacts/qwentts_threads_20261020/sweep.sh`](file:///workspace/artifacts/qwentts_threads_20261020/sweep.sh#L18) (`:18`), `sweep2.sh:42` | `GGML_BACKEND='CPU'` in `qwen-tts` / `tts-server` harness env | **Historical / re-runnable experiment drivers** | Pass `--device CPU` in argv and drop `GGML_BACKEND` whenever reused for CS-43.2 / SP2 runs against an upstream candidate. |
| 12 | `epyc-root` | [`artifacts/speech-queue-20261021/g1/g1_cascade_language.py`](file:///workspace/artifacts/speech-queue-20261021/g1/g1_cascade_language.py#L192-L218) (`:192`, `:218`) | Same pattern as #7 (`"GGML_BACKEND": "CPU"`) | **Historical / re-runnable artifact copy** | Pass `--device CPU` in argv if ever invoked against a candidate binary. |
| 13 | `epyc-root` | `artifacts/operator/stack-change-kvu-20260924/revision-3/{PACKAGE.md:24,expected-argv.txt:7,patches/*.patch}` | Signed operator stack-change package | **Signed archive record** | **Do not edit**. |
| 14 | `epyc-root` | `docs/reference/speech/cpu-speech-contention-20260924.md:31`, `docs/reports/kv-cache/kvu11c-startup-cleanup-control-20261105/pins.json:81`, `docs/reports/kv-cache/kvu11c-gpu-mechanics-r3-prep-20261105/packet/pins.json:81` | Documentation / captured pin descriptions of v1 CPU launch | **Docs / pin records** | Reword non-frozen docs upon promotion; leave historical KVU-11c pin snapshots untouched. |
| 15 | `epyc-root` | `docs/reference/speech/cs43-3-ggml-backend-audit.md`, `docs/reference/kernel-manifests/speech-v2-manifest.md:47`, `wiki/multimodal.md:501,509`, `wiki/source_manifest.json:23484`, `handoffs/active/speech-and-multimodal.md:298`, `handoffs/active/briefs/CS-43.3.md:12`, `research/intake_index.yaml:336746-336970`, `research/deep-dives/intake-digests/2026-10-21-ids-2341-2373.md:1233,1257` | Governance, wiki, handoff, and intake digest prose | **Governance / records** | Reference / audit trail only; no runtime effect. |

*(Non-`GGML_BACKEND` `qwentts`/`qwen-tts`/`tts-server` references in `epyc-orchestrator` [`src/voice/*`, `src/registry/kernel_paths.py:31`, `scripts/server/orchestrator_stack.py:3407`, `scripts/voice/check_speech_layout.py:28`, `scripts/voice/nprocs_shim.c`, `scripts/validate/kernel_freeze_scope.py:76`] and `epyc-inference-research` [`scripts/utils/verify_qwentts_pin_isolation.sh`, `scripts/utils/verify_ggml_linkage.sh`, `scripts/utils/verify_build_linkage.sh`, `scripts/voice/tts_server.py`, `scripts/voice/turn_taking/tt_build2.py`, `scripts/kernel_rnd/autokernel/adapters/qwentts_tts.py`] operate over HTTP, ELF linkage, or process/pin paths and require zero `--device` changes.)*

---

## 4. `QT_ABI_VERSION` & `libqwentts` Consumer Linkage Audit

1. **In-tree ABI definition (`/mnt/raid0/llm/qwentts.cpp`)**:
   - `CMakeLists.txt:130-145`: `qwen-core` is a `STATIC` library (`QWEN_STATIC`), and `option(QWEN_SHARED "Build the shared qwen library for ABI consumers" OFF)` defaults to `OFF`.
   - `CMakeLists.txt:167-179`: `qwen-codec`, `qwen-tts`, and `tts-server` link `qwen-core` statically (`readelf -d` on `/mnt/raid0/llm/qwentts.cpp/build/tts-server` and `qwen-tts` shows `NEEDED` only for `libggml*.so.0`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` — zero `libqwen*` / `libqwentts*` shared-library dependency).
   - `src/qwen.h:62,68`: Frozen `production-speech-v1` defines `QT_ABI_VERSION 4` and `QT_ABI_MIN_VERSION 4` (`tests/abi-c.c:80,147,165`).
2. **Cross-repo consumer grep**:
   - Exhaustive grep for `QT_ABI_VERSION`, `QT_ABI_MIN_VERSION`, `libqwentts`, `qt_init_params`, and `abi_version` across `epyc-orchestrator`, `epyc-inference-research`, and `epyc-root` confirms **zero** source, build, Python, YAML, or shell consumers link `libqwentts` / `libqwen` or pin `QT_ABI_VERSION < 5` (only documentation/governance/intake prose mentions `QT_ABI_VERSION`).

---

## 5. Verdict

- **Overall Verdict**: **PASS**
- **Summary**:
  - **2 active launchers** (`epyc-orchestrator/orchestration/launch_manifest.yaml:962`, `epyc-inference-research/scripts/voice/turn_taking/tt_render_pipeline.py:107`), **1 active G1 evaluation script** (`epyc-inference-research/scripts/speech/g1_cascade/g1_cascade_language.py:222,248`, newly flagged vs 2026-10-22), and **2 active unit tests** (`epyc-orchestrator/tests/unit/test_aux_service_env.py:316`, `tests/unit/test_tts_thread_flag_launch.py:46,48`, newly flagged vs 2026-10-22) set or assert `GGML_BACKEND=CPU` and must switch to `--device CPU` in `argv` **at candidate promotion time**.
  - **Zero** consumers in any repository link `libqwentts` or pin `QT_ABI_VERSION < 5`.
  - **Zero** files in `epyc-orchestrator`, `qwentts.cpp`, or `epyc-root` were modified; `production-speech-v1` continues running untouched.
