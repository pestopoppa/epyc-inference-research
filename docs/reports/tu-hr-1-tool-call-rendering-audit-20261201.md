# TU-HR-1: Source-Bound Tool-Call Rendering & Template Authority Audit

- **Task ID**: `TU-HR-1` (`handoffs/active/benchmark-suites.md:673-682`)
- **Date (UTC)**: `2026-12-01`
- **Audit Scope**: Read-only source & trace audit (zero GPU usage, zero live inference, zero servers launched)
- **Pinned Commits**:
  - `epyc-orchestrator`: `907040b27c9b98f34f907aba3131b8095d572278`
  - `epyc-inference-research`: `d83f48f59d4331e5b786956873d18edb5370659a`
- **Machine-Readable Receipt**: `data/c26-campaign-20261130/TU-HR-1-AUDIT.json`

---

## Executive Summary

Does each served model receive tool definitions and emit tool calls in **its own chat template's native convention**, or does the orchestrator impose a house format?

**Both happen depending on the ingress surface, role thinking state, and `x_tool_mode`:**

1. **Client-executed tool mode (`/v1/chat/completions` with `x_tool_mode="client"`)**:
   - `openai_compat.py:880-895`, `primitives.py:1099-1148`, and `llama_server.py:564-572, 970-996` forward `messages`, `tools`, and `tool_choice` **verbatim** to `llama-server`'s `/v1/chat/completions` endpoint (unless `ORCHESTRATOR_TOOL_SELECTOR` is enabled; `features.py:416, 1066`, default `False`).
   - Tool schemas are rendered server-side by `llama-server --jinja`, and tool calls are extracted by `llama-server`'s `chat.cpp` parser (`choices[0].message.tool_calls`, `llama_server.py:1116-1118`).
   - **Template authority is NOT uniform vendor-stock**:
     - `frontdoor` (`:8070/:8080/:8180`, Qwen3.6-35B-A3B-MTP-Q8_0) + 6 aliases (`worker`, `worker_general`, `worker_explore`, `worker_math`, `worker_summarize`, `toolrunner`) and `architect_critic` (`:8083`, Qwen3.8-27B-Q8_0) + 2 aliases (`coder_escalation`, `ingest_long_context`) pin an **overridden** `--chat-template-file` (`1443ea9ab4bb0a2663b1002a5d4baad970e9f0b2f42ca4ec12b4683838284551.jinja`, `provenance: epyc_built_terse_v1`, base `froggeric v22.3 minus inline-tag scan plus Sharp terseness`), NOT the vendor-stock template.
     - `architect_general` (`:8074`, Qwen3.8-Flash-Next-UD-IQ4_XS) launches with `--jinja` and NO `--chat-template-file`, running its **GGUF-embedded Unsloth-patched** template (`12827f24b742ea4e80cdc12dbcf9622227056b9f797252a3149263d4f9aaadce`, which differs from upstream `Qwen/Qwen3.8-Flash-Next` `c3cf9e34abf4...`, see `data/template_reviews/architect_general.diff:1-40`).
     - **`worker_vision` / `vision_escalation` (`:8086`, Qwen3-VL-30B-A3B-Instruct)**: `stack_priors.py:2587-2590` compiles `flags.jinja: false` for `mode == "vision"` and `orchestrator_stack.py:935-1050` launches `:8086` **WITHOUT `--jinja`** even though `model_registry.yaml:2858-2865` pins `served_template_sha256: 3636d0f0bd6b...` (vendor-identical GGUF template). `openai_compat.py:1627-1631` refuses `x_tool_mode="client"` with image inputs (`HTTP 400`), and `chat_vision.py:434, 609-710` bypasses `LlamaServerBackend` and flattens ReAct tools into prompt text. **Native OpenAI tool rendering for `worker_vision` is `UNVERIFIED` / disabled without `--jinja`.**

2. **Default `/v1/chat/completions` (`x_tool_mode != "client"`) and `/chat` (House Python-REPL / Text ReAct Formats)**:
   - On `/v1/chat/completions` without `x_tool_mode="client"`, `_format_native_tools_for_repl()` (`openai_compat.py:461-499`) **flattens** caller `tools` into a plain-text Python REPL bridge (`CALL("tool_name", arg=value)`), and `PromptBuilder.build_root_lm_prompt()` (`src/prompt_builders/builder.py:267-424`) imposes the orchestrator's house Python-REPL prompt (`DEFAULT_ROOT_LM_TOOLS` / `COMPACT_ROOT_LM_TOOLS` / `VERBOSE_ROOT_LM_TOOLS` or `codemode_prompt.V2_TOOLS`).
   - On `/chat`, `ChatRequest.tools` / `tool_choice` are explicitly ignored (`src/api/routes/chat.py:248-257`), and tool calls occur strictly inside the house Python REPL (`repl_executor.py`, `src/registry/tool_registry.py`).

3. **Critical Route Asymmetry on `:8083` (`architect_critic`, `coder_escalation`, `ingest_long_context`)**:
   - `src/chat_completions_roles.py:49-69, 119-144, 176-195` includes roles in `static_chat_completions_roles()` ONLY when `flags.jinja is True` AND `acceleration.enable_thinking is False`.
   - Because `:8083` (`Qwen3.8-27B-Q8_0`) has `enable_thinking: true`, its 3 roles are gated behind `features().thinking_roles_chat_lane` (`src/features.py:284, 951`, **default `False`**).
   - Consequently, with default flags:
     - `x_tool_mode="client"` forces `/v1/chat/completions` (`llama_server.py:566`) and uses `--chat-template-file 1443ea9ab4bb...jinja` + `chat_template_kwargs`.
     - `/chat` and non-client `/v1` REPL/direct calls route `:8083` through **`/completion`** (`llama_server.py:564-575`) with orchestrator-side hardcoded `_TEMPLATE_QWEN_CHATML` (`chat_utils.py:165, 275-308`, `openai_compat.py:1035-1056`, `chat.py:1395-1403`), **bypassing the pinned `.jinja` file and dropping `chat_template_kwargs` (`reasoning_effort: medium`)**.

4. **Parser Loss & Default-Off Guards**:
   - `native_tool_parse.detect_loss()` (`src/backends/native_tool_parse.py:14-47`) checks ONLY complete Hermes JSON `<tool_call>{...}</tool_call>` blocks plus truncated `<tool_call>` openers; XML/partial/mixed shapes (which `1443ea9ab4bb...jinja:157-159` and `12827f24b742` emit by default) are not structurally verified by `detect_loss`.
   - Server parse-error retry (`tool_call_parse_error_retry`) and parsed-argument markup leak guard (`tool_call_arg_leak_guard`) exist in `llama_server.py:833-926`, `tool_parse_retry.py`, `tool_arg_guard.py`, but both are **default `False`** (`src/features.py:363-364, 1061-1062`).

---

## Per-Served-Model & Role Matrix

Source authority: `epyc-orchestrator/orchestration/model_registry.yaml` (`server_mode`, `roles`), `epyc-orchestrator/orchestration/derived/stack_priors.yaml`, `epyc-orchestrator/scripts/server/orchestrator_stack.py`, `epyc-orchestrator/orchestration/launch_manifest.yaml`.

| Role (Host / Alias) | Model GGUF / ID | Launch Flags (`orchestrator_stack.py` + `stack_priors.yaml`) | Upstream Route (`/chat`, `/v1` REPL vs `/v1` `x_tool_mode=client`) | Tool Schema Handling | Parser / Extractor Authority | Template Authority & Pin Status |
|---|---|---|---|---|---|---|
| `frontdoor` (host `:8070` full, `:8080/:8180` halves) | `Qwen3.6-35B-A3B-MTP-Q8_0.gguf` (`qwen35moe`) | `--jinja`, `--reasoning off`, `--chat-template-file .../1443ea9ab4bb...jinja`, `-fa on`, `-ctk q8_0 -ctv q8_0`, `--spec-type draft-mtp --spec-draft-n-max 4 --draft-p-min 0.75` (`orchestrator_stack.py:1620-1762`; `stack_priors.yaml`) | **Both modes → `/v1/chat/completions`** (`static_chat_completions_roles`, `chat_completions_roles.py:49-69`). `chat_template_kwargs: {preserve_thinking: true, enable_thinking: false}` (`model_registry.yaml:2739-2741`). | `x_tool_mode="client"`: `tools` & `tool_choice` forwarded verbatim (`llama_server.py:990-996`). Default `/v1`: flattened via `_format_native_tools_for_repl` (`openai_compat.py:461-499`) into `CALL(...)` house prompt. `/chat`: ignores `tools` (`chat.py:248-257`). | Client mode: `llama-server` `chat.cpp` (`llama_server.py:1116-1118`) + `detect_loss` (Hermes JSON only). REPL: Python AST `REPLEnvironment` (`CALL`/`TOOL`). | **OVERRIDDEN (`epyc_built_terse_v1`)** — pinned `1443ea9ab4bb...jinja` (differs from upstream `Qwen/Qwen3.6-35B-A3B` `e84f32a23fdd...`; `model_registry.yaml:2742-2755`). Defaults to XML `<tool_call><function=...>` (`1443ea9ab4bb...jinja:157-159`). |
| `worker_general`, `worker_explore`, `worker_math`, `worker_summarize`, `toolrunner` (aliases of `frontdoor` on `:8070`) | `Qwen3.6-35B-A3B-MTP-Q8_0.gguf` (`shared_with` `frontdoor`) | Inherits `frontdoor` process (`:8070/:8080/:8180`); `stack_priors.yaml` marks `jinja: true`, `reasoning: off`, `chat_template_file: .../1443ea9ab4bb...jinja`. | **`/v1/chat/completions`** (`static_chat_completions_roles`). Note: `server_mode` only defines `frontdoor` + `worker`; `roles.<role>.model` sets `enable_thinking`/`disable_thinking: true`. | Same as `frontdoor` (verbatim on `x_tool_mode="client"`; flattened to Python `CALL(...)` on REPL). | Same as `frontdoor`. | **OVERRIDDEN (`epyc_built_terse_v1`)** via `frontdoor` host `--chat-template-file 1443ea9ab4bb...jinja`. |
| `worker` (alias of `frontdoor` on `:8070`) | `Qwen3.6-35B-A3B-MTP-Q8_0.gguf` (`alias_of: frontdoor`) | Routes to `frontdoor` `:8070` (`model_registry.yaml:2828-2854`). **Note**: in `stack_priors.yaml`, `worker` compiles `chat_template_file: None`, `served_template_sha256: None` (inherited only at runtime via `frontdoor` host). | **`/v1/chat/completions`** (`static_chat_completions_roles`). | Same as `frontdoor`. | Same as `frontdoor`. | **OVERRIDDEN (`epyc_built_terse_v1`)** on `:8070` host; compiled `stack_priors.yaml` pin for `worker` key itself is `None` (alias metadata gap). |
| `eval_batch_frontdoor` (launcher-only warm lane `:18070`) | `Qwen3.6-35B-A3B-MTP-Q8_0.gguf` (borrows `frontdoor` priors) | `--jinja`, `--reasoning off`, `--chat-template-file .../1443ea9ab4bb...jinja`, `-np 2`, `-c` from `LAUNCH_CONTEXT_TOKENS` (`orchestrator_stack.py:1293-1363`). | Same as `frontdoor` when targeted at `:18070`. | Same as `frontdoor`. | Same as `frontdoor`. | **OVERRIDDEN (`epyc_built_terse_v1`)** via `frontdoor` priors. |
| `architect_critic` (host `:8083`, MI210 `ROCm0`) | `Qwen3.8-27B-Q8_0.gguf` (`qwen35`) | `--jinja`, `--chat-template-file .../1443ea9ab4bb...jinja`, `--device ROCm0 -ngl all -fa on -b 512 -ub 512 -ctk q8_0 -ctv q8_0 --kv-unified --no-cache-idle-slots --ctx-checkpoints 32`, `--spec-type draft-dflash --spec-draft-n-max 7`. **No `--reasoning` flag** (`reasoning: None`). | **SPLIT BY MODE (flag `thinking_roles_chat_lane=False` default)**:<br>1. `x_tool_mode="client"` → **`/v1/chat/completions`** (`llama_server.py:566`) with `chat_template_kwargs: {preserve_thinking: true, enable_thinking: true, reasoning_effort: medium}`.<br>2. `/chat` & non-client `/v1` → **`/completion`** (`llama_server.py:564-575`) wrapped client-side by `_TEMPLATE_QWEN_CHATML` (`chat_utils.py:165, 275`). | `x_tool_mode="client"`: `tools` forwarded verbatim.<br>`/chat` & REPL: house Python `CALL(...)` prompt; `/completion` receives pre-wrapped `<\|im_start\|>user` text with no `tools` JSON. | Client mode: `llama-server` `chat.cpp`.<br>REPL: Python AST `REPLEnvironment`. | **OVERRIDDEN (`epyc_built_terse_v1`)** in `x_tool_mode="client"` (`1443ea9ab4bb...jinja` vs upstream `Qwen/Qwen3.8-27B` `c3cf9e34abf4`, `model_registry.yaml:2917-2931`); **ORCHESTRATOR_CHATML_FALLBACK** on `/completion` when `thinking_roles_chat_lane=False`. |
| `coder_escalation`, `ingest_long_context` (aliases of `architect_critic` on `:8083`) | `Qwen3.8-27B-Q8_0.gguf` (`alias_of: architect_critic`) | Inherits `:8083` process (`orchestrator_stack.py` + `stack_priors.yaml`: `jinja: true`, `enable_thinking: true`, `chat_template_file: .../1443ea9ab4bb...jinja`). | Same split as `architect_critic` (`thinking_roles_chat_lane=False` default → `/completion` for `/chat` & REPL; `/v1/chat/completions` for `x_tool_mode="client"`). | Same as `architect_critic`. | Same as `architect_critic`. | Same as `architect_critic`. |
| `architect_general` (host `:8074`, CPU full) | `Qwen3.8-Flash-Next-UD-IQ4_XS` 3-shard (`qwen4exp`) | `--jinja`, `--reasoning off`, **NO `--chat-template-file`** (`chat_template_file: None`), `-fa on --mlock --no-mmap --ctx-checkpoints 32 --spec-type draft-mtp --spec-draft-n-max 4 --draft-p-min 0.5`. | **`/v1/chat/completions`** (`static_chat_completions_roles`). `chat_template_kwargs: {preserve_thinking: true, enable_thinking: false}` (`model_registry.yaml:2983-2985`). | `x_tool_mode="client"`: `tools` forwarded verbatim.<br>REPL / `/chat`: flattened to Python `CALL(...)` user message. | Client mode: `llama-server` `chat.cpp`.<br>REPL: Python AST `REPLEnvironment`. | **GGUF_EMBEDDED_UNSLOTH_PATCHED** (`12827f24b742...`, differs from upstream `Qwen/Qwen3.8-Flash-Next` `c3cf9e34abf4...`; `model_registry.yaml:2987-2994`, `data/template_reviews/architect_general.diff`). Emits XML `<tool_call><function=...>`. |
| `worker_vision` (host `:8086`) + `vision_escalation` (alias `:8086`) | `Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf` + `mmproj-...F16.gguf` (`qwen3vlmoe`) | `--mmproj ... -np 1 -c 16384 -t ... -fa on -ctk q8_0 -ctv q8_0 --image-min-tokens 1024 --cache-ram 0`. **NO `--jinja`** (`stack_priors.py:2587` compiles `jinja: false`; `orchestrator_stack.py:935-1050` never emits `--jinja`). | `chat_vision.py:434, 701` POSTs directly to `:8086/v1/chat/completions` via `httpx` (bypasses `LlamaServerBackend`). `openai_compat.py:1627-1631` rejects `x_tool_mode="client"` with images (`HTTP 400`). | **Never forwards OpenAI `tools`**. ReAct mode (`chat_vision.py:645-687`) flattens `VISION_TOOL_DESCRIPTIONS` into text `Action: tool_name(arg1="value1")`. | Orchestrator regex `r"(\w+)\((.*)\)$"` (`chat_vision.py:553`) + `re.search` arg parsing (`:586-589`). | **`UNVERIFIED` / `WITHOUT_JINJA`** — registry pins `3636d0f0bd6b...` (vendor-identical, `worker_vision.diff`), **but server launches without `--jinja`**, so GGUF Jinja tool templating and `chat.cpp` tool parsing are inactive. |
| `dev` (dev-only launcher mode) | `Qwen2.5-Coder-0.5B-Instruct-Q8_0.gguf` (`launch_manifest.yaml:360`) | `-np 4 -c 4096 -t 16 --flash-attn on` (**NO `--jinja`**, **NO `--chat-template-file`**, `orchestrator_stack.py:1272-1290`). | `/completion` with `_TEMPLATE_QWEN_CHATML` (`chat_utils.py:220`). | No native `tools` support without `--jinja`. | House REPL / raw completion only. | **`UNVERIFIED`** (dev-only, no `--jinja`, no template pin). |
| `embedder`, `embedder_1..5`, `embedder_bge_m3`, `embedder_granite_97m_r2`, `embedder_multilingual_e5_base` | BGE / Granite / E5 embedding GGUFs | `--embeddings --pooling cls` (`orchestrator_stack.py:1053-1098`). | `/embeddings` only. | Not applicable (no chat/tool generation). | Not applicable. | Not applicable (`embedding_only`). |

---

## Unserved / Retired / Research-Only Model Families

Checked against `epyc-orchestrator/orchestration/model_registry.yaml` and `epyc-inference-research/orchestration/model_registry.yaml`:

| Model Family | Active Production Serving Role? | Status & Evidence | Tool-Call Template / Rendering Authority |
|---|---|---|---|
| **Gemma-4 (`gemma-4-26B-A4B-it`)** | **NO (Retired / Deleted)** | Retired 2026-09-22, deleted 2026-09-23 (`epyc-orchestrator/orchestration/model_registry.yaml:551-558, 2845, 3525`); `worker_general` moved onto `frontdoor` (`Qwen3.6-35B-A3B`). Legacy `_build_worker_general_command` (`orchestrator_stack.py:1124`) and `_TEMPLATE_GEMMA4 = _TEMPLATE_GEMMA3` (`chat_utils.py:188`) remain in code as uncalled/historical fallback. | **`UNVERIFIED` (not served)** — historically required `/v1/chat/completions` + `--jinja` because `/completion` timed out on `<\|turn>`/`<\|channel>` (`chat_utils.py:173-188`). |
| **Qwen2.5 (`7B`, `Coder-7B`, `Coder-32B`, `VL-7B`, `1.5B`)** | **NO (except `0.5B` draft & `dev`)** | `worker_pool.enabled: false` (`model_registry.yaml:285-367`), `Qwen2.5-Coder-32B` deleted 2026-11-02 (`:3152`), `Qwen2.5-VL-7B` replaced 2026-07-31 (`:3680`). Only `draft_qwen25` (`0.5B` draft, `:3957`) and `dev` mode (`Qwen2.5-Coder-0.5B-Instruct-Q8_0`, `launch_manifest.yaml:360`) remain. | **`UNVERIFIED` for tool calls** (`dev` launches without `--jinja`). |
| **GLM-5.2 (`glm_52_ud_iq2m`) / GLM-4.7** | **NO (Research-only)** | Absent from `epyc-orchestrator/orchestration/model_registry.yaml` `server_mode`; present only in `epyc-inference-research/orchestration/model_registry.yaml` as research entries. | **`UNVERIFIED`** (no orchestrator `server_mode` wiring, no tool-call template pin). |
| **DeepSeek (`deepseek_v4_flash`, `R1-Distill-*`)** | **NO (Research-only / Deleted / Draft)** | `deepseek_v4_flash_local_q4kexperts` marked `deleted` (`model_registry.yaml:773-777`); `R1-Distill-Qwen-1.5B` is draft-only; absent from active orchestrator `server_mode`. | **`UNVERIFIED`** (research runners use `--reasoning-format deepseek` without orchestrator OpenAI `tools` pipeline). |
| **Inkling** | **NO (Research-only)** | Absent from `epyc-orchestrator/orchestration/model_registry.yaml`; appears in `epyc-inference-research/data/c26-campaign-20261130/INK2-PORT-2D.json:116` (custom `<\|message_system\|>tool_declare<\|content_xml\|>` Jinja template). | **`UNVERIFIED`** (not wired in `epyc-orchestrator` `server_mode` or `stack_priors.yaml`). |

---

## Research-Repo Tool-Use Harnesses (`epyc-inference-research`)

1. **`scripts/benchmark/thesis_ufh13/transports.py:1-150`**:
   - `V1Transport` POSTs to orchestrator `/v1/chat/completions` with `x_tool_mode="client"` and omits `tools` (single-turn QA).
   - `OpenCodeTransport` invokes `opencode run` targeting orchestrator `/v1` with `staticKeys` (`x_show_routing: true`, arm keys).
2. **`scripts/benchmark/opencode_fake_upstream_probe.py:18-140` & `scripts/benchmark/isolated_endpoint_broker.py:63-235`**:
   - Pins exact OpenAI `tools` schemas via SHA-256 (`tool_schema_pins`) and enforces `x_tool_mode="client"`, refusing any streamed or non-streamed tool call outside the pinned schema names.
3. **`scripts/benchmark/agentic_swe_harness.py:112-150, 408-485`**:
   - `ModelClient` POSTs directly to `llama-server` `/v1/chat/completions` **WITHOUT `tools`** (`payload` sends `messages`, `enable_thinking`, sampling).
   - Uses a house text grammar (`ACTION: bash|edit|done`) parsed by `ACTION_RE` (`:408-409`).
   - **Explicit schema-shift translation shim (`_translate_native_tool_calls`, `:417-450`)**: because Qwen3.x models emit native `<tool_call><function=...><parameter=...>` XML even when no OpenAI `tools` are sent, the harness translates `bash`/`command`/`run`/`shell`, `read`/`read_file`/`cat`/`view`, `grep`/`search`/`find`, `edit`/`write`/`patch`/`replace`, and `submit`/`finish`/`done`/`exit` into `ACTION:` lines.

---

## Bounded Log & Trace Scan for Schema-Shift / Tool-Parse Signatures

Bounded scans were run across existing logs in `epyc-orchestrator/logs/` and `epyc-inference-research/{logs,artifacts,benchmarks/results}/`:

| Source Path | Records Scanned | Signature Matches Found | Attribution / Notes |
|---|---|---|---|
| `epyc-orchestrator/logs/dispatch/dispatch.jsonl` | 739 records | **`NativeToolParseLoss`: 60** | All 60 are `role="frontdoor"`, `method="direct"`, `instance.backend_url="http://test:8080"`, `n_tokens_budget=64` (2026-12-01T07:07Z..07:22Z) — **unit-test fixture runs**, not live inference traces. |
| `epyc-orchestrator/logs/tool_call_audit.jsonl` | 526 records | **0 errors** (`status` absent / `None`; tools: `run_python_code` 380, `run_shell` 117, `fetch_docs` 25, `web_fetch` 4) | Internal REPL tool audit only; no unknown-tool or schema-shift error fields logged here. |
| `epyc-orchestrator/logs/seeding_diagnostics.jsonl` | 3,187 records | `repl_no_tools`: 690, `format_violation`: 104, `tool_discovery_missing`: 81, `function_repr_leak`: 5, `malformed_delegation`: 2, `delegation_format_error`: 1, `think_tag_leak`: 1; **0** `GoTo(...)` / `GoToLocation(...)` / `goto_dresser()` / `unknown tool` hits | Seeding diagnostics from 2026-02-27 (`frontdoor`, `architect_general`, etc.). |
| `epyc-inference-research/logs/` & `artifacts/` & `benchmarks/results/` | Bounded `rg` | **0 live schema-shift hits** (`GoTo(`, `GoToLocation`, `goto_dresser` exist only as prose examples in `handoffs/` and `research/intake_index.yaml`; `agentic` benchmark results contain the prompt `"get_user"` / `"search_users"`). | `no_live_schema_shift_traces_found` in local research trace corpora. |

---

## Key Gaps & Recommendations Identified by Audit

1. **`worker_vision` (`:8086`) lacks `--jinja` (`orchestrator_stack.py:935-1050`, `stack_priors.py:2587`)**: if native OpenAI tool calling is ever enabled for VL, `--jinja` must be passed and `chat_vision.py` / `openai_compat.py` updated.
2. **`:8083` (`architect_critic`, `coder_escalation`, `ingest_long_context`) route split (`thinking_roles_chat_lane=False`)**: non-client `/v1` and `/chat` calls fall back to `/completion` + `_TEMPLATE_QWEN_CHATML`, bypassing `--chat-template-file 1443ea9ab4bb...jinja` and dropping `chat_template_kwargs`.
3. **Default-off native tool-call safety guards (`features.py:363-364`)**: `tool_call_parse_error_retry` and `tool_call_arg_leak_guard` are off by default, and `native_tool_parse.detect_loss()` (`native_tool_parse.py:20-23`) skips XML `<tool_call><function=...>` calls (the default format emitted by `1443ea9ab4bb...jinja:157-159` and `12827f24b742`).
4. **Template override drift risk**: `frontdoor` and `architect_critic` run custom `epyc_built_terse_v1` (`1443ea9ab4bb...jinja`) and `architect_general` runs Unsloth-patched `12827f24b742`, rather than vendor-stock templates; `worker` alias in `stack_priors.yaml` has `chat_template_file: None` / `served_template_sha256: None` despite routing to `:8070`.
