# DS41-W-51 (`DS41-T3a`): DeepSeek-V4.1 Prompt-Rendering Parity & Double-BOS Audit

- **Task ID**: `DS41-W-51` / `DS41-T3a` (`handoffs/active/deepseek-v41-flash-evaluation.md:593-601`)
- **Date (UTC)**: `2026-12-01`
- **Audit Scope**: Zero-GPU, zero-live-inference, zero-server offline parity audit against `C27-r3` (`dc7f6eb49`)
- **Pinned Commits**:
  - `epyc-root`: `e33d5ca1d008ff408043d38097334dac2d982573`
  - `epyc-inference-research`: `ae2cb154a349fe597d1ccdfe9f675d383e8e3fa0`
  - `llama.cpp-experimental` (`C27-r3`): `dc7f6eb49` (branch `c27-r3-ink2-300tps`, CPU build `/mnt/raid0/llm/kernels/builds/cpu-20261201-dc7f6eb49-c27r3/bin`)
- **Test Suite**: [`tests/test_ds41_t3a_prompt_rendering_parity.py`](file:///workspace/repos/epyc-inference-research/tests/test_ds41_t3a_prompt_rendering_parity.py) (`27 passed in 1.98s` on `taskset -c 1`; `ruff check`: `All checks passed!`)
- **Machine-Readable Receipt**: [`data/c26-campaign-20261130/DS41-W51-T3A-PROMPT-PARITY.json`](file:///workspace/repos/epyc-inference-research/data/c26-campaign-20261130/DS41-W51-T3A-PROMPT-PARITY.json)

---

## 1. Normative Spec Artifacts & Metadata

| Artifact | Path | Key Observations / SHA-256 |
|---|---|---|
| `tokenizer_config.json` | `/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash/tokenizer_config.json` | SHA-256 `6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547`. **No `chat_template` key**; `"add_bos_token": false`; `"add_eos_token": false`; `bos_token` = `<｜begin▁of▁sentence｜>`; `eos_token` = `<｜end▁of▁sentence｜>`. |
| `encoding.py` (Sept release) | `/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash/encoding/encoding.py` | SHA-256 `502bdaec8a3fd88ebc24c4721a7038fbe42f2063c664638127056107920035c1`. Ships with 5 checked-in goldens (`encoding/tests/test_input_{1..5}.json` / `test_output_{1..5}.txt`) and `encoding/test_encoding.py` (`50 passed in 0.09s` on `taskset -c 1`). |
| `encoding.py` (`enc1017` copy) | [`artifacts/f8-evidence-20261021/ds41/ds41-t33c-1017/enc1017/encoding.py`](file:///workspace/repos/epyc-inference-research/artifacts/f8-evidence-20261021/ds41/ds41-t33c-1017/enc1017/encoding.py) | SHA-256 `13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2`. Matches Sept on all 5 goldens; fixes 4 edge cases (list-valued tool `content_blocks`, list-valued user `content`, skipping tool-result-only user turns in `find_last_user_index`, sorting tool results before image extraction). |
| EPYC Jinja template | `/mnt/raid0/llm/models/chat-templates/deepseek-v41-flash-epyc-v1.jinja` | SHA-256 `4cab67bd5c8e33f4a06c0bd5f81d454fc9820ff2d288490ef990e609ee4bc7a8`. Targets `enc1017`; uses V4.1 space-prefixed DSML tags (`<｜DSML｜ calls>`, `<｜DSML｜ invoke`, `<｜DSML｜ parameter`). |
| MXFP4 trunk GGUF (shard 1/9) | `/mnt/raid0/llm/models/antirez/deepseek-v4.1-flash-gguf/DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf` | `general.architecture = "deepseek41"`, **no `tokenizer.chat_template`**, **`tokenizer.ggml.add_bos_token = True`** (diverges from `tokenizer_config.json`), `bos_token_id = 0`, `eos_token_id = 1`, `token_type` for `128799/128803/128804/128821/128822/128825/128828/128829` is `1` (`NORMAL`). |
| Official DSpark GGUF | `/mnt/raid0/llm/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-DSpark.gguf` | `general.architecture = "deepseek41-dspark"`, no `tokenizer.chat_template`, `tokenizer.ggml.add_bos_token = True`, same `token_type = 1` for `128799..128829`. |
| Unsloth DSpark GGUF | `/mnt/raid0/llm/models/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` | `general.architecture = "dflash"`, embeds `tokenizer.chat_template`, `tokenizer.ggml.add_bos_token = False`, sets `token_type = 3` (`CONTROL`) / `4` (`USER_DEFINED`) on `128799..128829`. |

---

## 2. `encoding.py` Golden Coverage vs Closed Path Gaps

The 5 checked-in goldens leave ~5–7 distinct control/rendering paths uncovered (4 of 5 end in `<｜end▁of▁sentence｜>`; only Golden 5 ends in an open generation header `<｜Assistant｜><think>`). All uncovered paths are now exercised in [`tests/test_ds41_t3a_prompt_rendering_parity.py`](file:///workspace/repos/epyc-inference-research/tests/test_ds41_t3a_prompt_rendering_parity.py):

1. **System + User open generation** in both `chat` (`<｜Assistant｜></think>`) and `thinking` (`<｜Assistant｜><think>`) modes.
2. **User-only prompt** (no `<｜System｜>` emitted in `chat` mode; `<｜System｜>Reasoning Effort: ...` synthesized in `thinking` mode).
3. **Mid-conversation `<｜System｜>`** triggering `<｜Assistant｜><think>` / `</think>` directly, plus **`response_format`** JSON schema attachment.
4. **`drop_thinking=True` vs `False`** across multi-turn conversations, and automatic `effective_drop_thinking=False` override whenever `tools` are present.
5. **`context` incremental rendering** (`len(context) > 0` omits leading `<｜begin▁of▁sentence｜>` and renders delta messages only).
6. **`add_default_bos_token=False`** (caller BOS suppression) and **`wo_eos=True`** (assistant continuation without trailing `<｜end▁of▁sentence｜>`).
7. **All 6 `task` tokens**: `action` (`<｜Assistant｜>(<think>|</think>)<｜action｜>`) vs `query`, `authority`, `domain`, `title`, `read_url` (appended directly without `<｜Assistant｜>`).
8. **V4.1 space-prefixed DSML tags** (`" calls"`, `" invoke"`, `" parameter"`), string vs JSON `string="true|false"` parameters, double-encoded JSON string arguments fallback, tool-result sorting by `tool_calls` ID order, `parse_message_from_completion_text` roundtrip, and rejection of V4 unspaced `<｜DSML｜tool_calls>`.
9. **Sept vs `enc1017` semantic delta**: verified that a trailing `tool` role under `drop_thinking=True` strips assistant `reasoning_content` in Sept (`502bdaec...`) but retains it in `enc1017` (`13231c59...`) because tool-result-only user turns do not advance `find_last_user_index`.

---

## 3. Empirical `C27-r3` (`dc7f6eb49`) Verification & Identified Parity Gaps

### 3.1 Double-BOS Behavior (Empirically Verified via `llama-tokenize`, `vocab_only=true`, single core)

Tested with `LD_LIBRARY_PATH=/mnt/raid0/llm/kernels/builds/cpu-20261201-dc7f6eb49-c27r3/bin taskset -c 1 .../llama-tokenize -m .../DeepSeek-V4.1-Flash-1017-MXFP4-experts-00001-of-00009.gguf` on `enc_1017.encode_messages([{"role": "user", "content": "Hello"}], thinking_mode="chat")`:

| Input Prompt / Flags | Leading Token IDs | Token Count | `check_double_bos_eos` Warning? | Verdict |
|---|---|---|---|---|
| `add_default_bos_token=True` (default), default flags | `[0, 0, 30, 28217, 6756, 28217, 32, 19923, 30, 28217, 88031, 28217, 7339, 37947, 32]` | `15` | **YES** (`Added a BOS token ... prompt also starts with a BOS token. So now the final prompt starts with 2 BOS tokens.`) | **DOUBLE BOS** |
| `add_default_bos_token=True`, `--no-bos` | `[0, 30, 28217, 6756, 28217, 32, 19923, 30, 28217, 88031, 28217, 7339, 37947, 32]` | `14` | No | **SINGLE BOS** |
| `add_default_bos_token=False`, default flags | `[0, 30, 28217, 6756, 28217, 32, 19923, 30, 28217, 88031, 28217, 7339, 37947, 32]` | `14` | No | **SINGLE BOS** |
| `add_default_bos_token=True`, `--override-kv tokenizer.ggml.add_bos_token=bool:false` | `[0, 0, 30, ...]` | `15` | **YES** (`tools/tokenize/tokenize.cpp` does not pass `kv_overrides` to `llama_model_params`) | **DOUBLE BOS** |

- **Server-side distinction in `C27-r3` (`dc7f6eb49`)**:
  - **`--jinja` `/v1/chat/completions`** (`common/chat.cpp:947-950`): `common_chat_template_direct_apply_impl` strips `tmpl.bos_token()` when `inputs.add_bos` is true, before `tokenize_chat_prompt` / `tokenize_input_prompts(..., add_special=true)` prepends one `BOS=0`.
  - **Raw `/completion` & `/v1/completions`** (`tools/server/server-context.cpp:6965`): calls `tokenize_input_prompts(..., add_special=true, parse_special=true)` with **no leading-BOS strip**, so passing `encoding.py` default output (`add_default_bos_token=True`) into raw completions on the MXFP4 trunk (`add_bos_token=True`) **produces double BOS `[0, 0, ...]`** unless the caller sets `add_default_bos_token=False` or the server launches with `--override-kv tokenizer.ggml.add_bos_token=bool:false`.

### 3.2 `C27-r3` `common/chat.cpp` & `src/llama-chat.cpp` V4.1 DSML Gap

- **`common/chat.cpp:1888-2075, 2768-2773`**: `common_chat_params_init_deepseek_v3_2` is only selected when `src.find("dsml_token") != npos && src.find("function_calls") != npos && src.find("DSML") != npos`, and hardcodes unspaced V3.2/V4 tags (`<｜DSML｜function_calls>`, `<｜DSML｜invoke`, `<｜DSML｜parameter`).
- Because DeepSeek-V4.1 (`encoding.py` and `deepseek-v41-flash-epyc-v1.jinja`) uses **space-prefixed** tags (`<｜DSML｜ calls>`, `<｜DSML｜ invoke`, `<｜DSML｜ parameter>`), `deepseek-v41-flash-epyc-v1.jinja` does not match `common_chat_params_init_deepseek_v3_2` in `C27-r3` (nor would `common_chat_params_init_deepseek_v3_2` parse or constrain V4.1 spaced DSML tool calls without a V4.1 fork/branch in `common/chat.cpp`).
- **`src/llama-chat.cpp:185, 551-563`**: Legacy `LLM_CHAT_TEMPLATE_DEEPSEEK_3` covers only `<｜User｜>` / `<｜Assistant｜>` / `<｜end▁of▁sentence｜>` and does not handle `<｜System｜>`, `<｜latest_reminder｜>`, `Reasoning Effort`, `<think>`/`</think>`, or DSML tool calls (and the MXFP4 trunk GGUF has no `tokenizer.chat_template`).

### 3.3 GGUF `token_type` Special-Token Fragmentation (Observed in MXFP4 Trunk & Official DSpark GGUF)

- In `tokenizer.json`, tokens `128799` (`<｜System｜>`), `128803` (`<｜User｜>`), `128804` (`<｜Assistant｜>`), `128821` (`<think>`), `128822` (`</think>`), `128825` (`｜DSML｜`), `128828` (`<｜latest_reminder｜>`), `128829` (`<｜action｜>`), and `129264` (`<｜deepseek_image｜>`) have `"special": false`.
- Antirez's MXFP4 trunk GGUF and the official DSpark GGUF store them with `tokenizer.ggml.token_type = 1` (`NORMAL`). Because `C27-r3` `llama_vocab::impl::tokenizer_st_partition` (`src/llama-vocab.cpp:2930, 3133`) only partitions on `CONTROL | USER_DEFINED | UNKNOWN` (`token_type` 3/4/2), `C27-r3` `llama-tokenize` splits `<｜User｜>` into 5 BPE tokens `[30, 28217, 6756, 28217, 32]` (`<`, `｜`, `User`, `｜`, `>`) instead of `128803`.

---

## 4. Verdicts

- **`encoding/encoding.py` & Offline Parity Suite (`tests/test_ds41_t3a_prompt_rendering_parity.py`)**: **PASS** (`27/27` pytest + `50/50` upstream `test_encoding.py` + `0` ruff errors).
- **`C27-r3` (`dc7f6eb49`) End-to-End Prompt-Rendering Parity**: **GAPS IDENTIFIED (`PARTIAL / CONDITIONAL`)**:
  1. **Double-BOS (`[0, 0]`) confirmed** when feeding default `encoding.py` output (`add_default_bos_token=True`) to `C27-r3` `llama-tokenize` or `/completion` against the MXFP4 trunk (`tokenizer.ggml.add_bos_token=True`); callers must pass `add_default_bos_token=False` (or `--no-bos` / `llama-server --override-kv tokenizer.ggml.add_bos_token=bool:false`).
  2. **`C27-r3` `common/chat.cpp` lacks V4.1 spaced-DSML support** (`" calls"` / `" invoke"` / `" parameter"`).
  3. **MXFP4 trunk GGUF fragments V4.1 role/tag added tokens** (`token_type=1` instead of `3`/`4`), diverging from HF `tokenizer.json` token counts unless re-typed in GGUF metadata.
