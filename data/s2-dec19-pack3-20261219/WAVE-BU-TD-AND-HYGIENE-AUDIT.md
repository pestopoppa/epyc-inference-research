# Wave BU — Typed-Decision Remainder & Source Hygiene Audit (`471e56df`)

Read-only audit via `git show`/`git ls-tree`. Regenerate with `scripts/analysis/wave_bu_hygiene_and_td_audit.py`.

## 1. Unconverted LLM call sites

| Site | file:line | function | cardinality | disposition |
|---|---|---|---|---|
| teachers_distill | `orchestration/repl_memory/distillation/teachers.py:178` | `distill` (L169-195) | structured-JSON (fence-stripped string) | **CONVERT_JSON_SCHEMA** |
| openai_compat_direct_stream | `src/api/routes/openai_compat.py:2696` | `_direct_stream_call` (L2694-2706) | free-text | **KEEP_FREEFORM_WITH_REASON** |
| openai_compat_direct_nonstream | `src/api/routes/openai_compat.py:3089` | `_run_v1_non_streaming` (L3011-3284) | free-text | **KEEP_FREEFORM_WITH_REASON** |
| scout_stage_turn | `src/api/routes/chat_pipeline/scout_stage.py:709` | `run_scout` (L678-763) | structured-protocol (marker lines) / free-text summary | **CONVERT_NATIVE_GBNF** |
| edit_stage_llm_call | `src/api/routes/chat_pipeline/edit_stage.py:63` | `_execute_edit` (L21-194) | structured edit ops (currently free-text diff) | **CONVERT_JSON_SCHEMA** |

### teachers_distill — CONVERT_JSON_SCHEMA
- Prompt: Caller-built single user message posted raw to /v1/chat/completions (temperature=0.3, enable_thinking=False).
- Parse: Strips <think> blocks and a ```json fence via regex, returns str; callers json.loads it.
- Fallback: None at site: raise_for_status() propagates HTTP errors; malformed JSON surfaces in caller.
- Budget: max_tokens=4096 default; offline distillation batch (not request hot path).
- [ ] Add `schema: dict | None = None` param to distill(); when set, send `response_format={'type':'json_schema','json_schema':{'name':'distill','schema':schema,'strict':True}}`.
- [ ] Keep regex fence-strip only as legacy path when schema is None; drop it once callers pass schemas.
- [ ] Validate with jsonschema in-site and emit a parse_event (site='distillation.teacher', status parsed/failed).
- [ ] Test: fake httpx transport asserting response_format present + invalid JSON -> status=failed event.

### openai_compat_direct_stream — KEEP_FREEFORM_WITH_REASON
- Prompt: _direct_call_prompt(combined_context, role, registry) -> chat-templated user turn; disable_repl streaming branch.
- Parse: None: streamed text passthrough to the OpenAI-compatible client (reasoning split via _last_call_reasoning).
- Fallback: Exceptions from stream_call re-raised; client sees SSE error frame.
- Budget: n_tokens=request.max_tokens (client-controlled); TTFT-critical streaming hot path.
- Keep reason: User-facing OpenAI-compat passthrough: output contract is the client's free text. Typing only applies when the client sends response_format/json_schema, which must be forwarded verbatim.
- [ ] No conversion. Wave BU action: forward request.response_format -> llm_call(json_schema=...) when present (pass-through, no orchestrator-invented schema).
- [ ] Add `# TD-EXEMPT: openai-compat freeform passthrough` marker so the TD lint stops flagging the site.

### openai_compat_direct_nonstream — KEEP_FREEFORM_WITH_REASON
- Prompt: Same _direct_call_prompt; non-streaming disable_repl branch via asyncio.to_thread.
- Parse: _raise_admission_denied_text, inband_error_text -> _V1InbandBackendError, _split_leading_reasoning; text otherwise passthrough.
- Fallback: In-band backend errors raised as _V1InbandBackendError; reasoning falls back to last-call reasoning.
- Budget: n_tokens=request.max_tokens; single blocking call on request path.
- Keep reason: Same passthrough contract as the streaming twin; free-text is the API product.
- [ ] No conversion. Mirror the response_format forward from the streaming branch (one shared helper).
- [ ] Add the same TD-EXEMPT marker; test both branches forward json_schema identically.

### scout_stage_turn — CONVERT_NATIVE_GBNF
- Prompt: _SYSTEM prompt (root, ncmd, nread, ngrep, turns, words) + neutralised seed evidence; multi-turn command loop.
- Parse: parse_reply(reply.text) -> (summary | None, commands) from marker lines (SUMMARY / commands).
- Fallback: Final turn without SUMMARY keeps stripped free text and sets error='final reply had no SUMMARY marker'; no-command turns get a nudge.
- Budget: max_tokens=summary_tokens+256 per turn; max_turns=8; PER_CALL_TIMEOUT_S=180 capped by overall deadline.
- [ ] Define GBNF: reply := (cmd-line){0,COMMANDS_PER_REPLY} | 'SUMMARY:' free-text; cmd-line := ('read'|'grep'|'ls') ' ' arg '\n'.
- [ ] Pass grammar via transport.complete(..., grammar=SCOUT_GBNF) behind features().scout_gbnf (default off).
- [ ] Keep parse_reply unchanged (grammar guarantees it parses); keep final-turn free-text fallback for grammar-less backends.
- [ ] Test: fake transport emitting grammar-valid replies; assert no 'no SUMMARY marker' errors.

### edit_stage_llm_call — CONVERT_JSON_SCHEMA
- Prompt: edit_prompt from the edit-transaction engine; chat-templated orchestrator-side unless role is a /v1/chat/completions role; routed through execute_direct_fn.
- Parse: Returns resp.answer; the edit transaction parses unified diff / edit blocks downstream.
- Fallback: Empty string on missing answer; downstream transaction rejects unparsable edits (412 pre-gates upstream).
- Budget: Inherits request max_tokens via request.model_copy; one direct call per edit attempt.
- [ ] Introduce EDIT_OPS_SCHEMA {edits:[{path,old,new}], rationale} and set request json_schema via model_copy(update={'json_schema': EDIT_OPS_SCHEMA}) behind features().edit_stage_json_schema.
- [ ] Map schema output -> existing edit-transaction ops; keep diff-text parser as fallback when flag off.
- [ ] Test: schema-valid fake answer applies; invalid answer -> transaction rejects with typed reason.

## 2. Schema-retry loops

### routing_repl_delegate — `src/repl_environment/routing.py:779` (`_delegate_single`)
- Trigger: schema is not None and _validate_final_answer(result, schema) fails after optional parse-repair (require_evidence=True).
- Budget: `retry_budget = max(0, min(max_retries, _MAX_SCHEMA_RETRIES))` (_MAX_SCHEMA_RETRIES=2, default max_retries=[1], default total calls=2)
- Fallback: Loop exits with ok=False; raw result returned; delegation_record schema_valid=False, schema_attempts, schema_retry_count recorded.
- Empirical: total=0 no parse_events rows for this site in the e23 runtime log; loop emits only delegation_record/_exploration_log counters, not parse_events
- [ ] Emit parse_event(site='repl_delegate', status, repair_calls, retry_count) on loop exit so schema-retry rates become observable; keep budget=min(max_retries,2).

### combined_ops_batch — `src/repl_environment/combined_ops.py:436` (`_batch_llm_query`)
- Trigger: Per-prompt schema validation failure in batched llm_query after parse-repair.
- Budget: `retry_budget = max(0, min(max_retries, _MAX_SCHEMA_RETRIES))` (_MAX_SCHEMA_RETRIES=2, default max_retries=[1], default total calls=2)
- Fallback: Entry recorded with valid=False, response=raw, error=err; validation_failures += 1.
- Empirical: total=0 no parse_events rows for this site in the e23 runtime log; loop emits only delegation_record/_exploration_log counters, not parse_events
- [ ] Emit parse_event(site='batch_llm_query', status, repair_calls, retry_count) on loop exit so schema-retry rates become observable; keep budget=min(max_retries,2).

Parse-events log: 2416 events.

| site | total | repaired | failed |
|---|---|---|---|
| autopilot.controller_io.extract_action | 219 | 0.845 | 0.155 |
| chat_delegation.architect_decision | 484 | 0.446 | 0.554 |
| chat_pipeline.proactive_stage.plan_steps | 117 | 0.897 | 0.103 |
| review_grammar | 272 | 0.000 | 0.500 |
| review_service.review | 1324 | 0.001 | 0.003 |

## 3. decision_gates shadow-KnowLine feasibility

### `_should_escalate` — `src/graph/decision_gates.py:118-207`
- cond: `if _regeneration_cap_reached(ctx):`
- cond: `if _get_features().harness_failure_ratio_guard and _harness_failure_ratio_tripped(state):`
- cond: `if error_category in cfg.no_escalate_categories:`
- cond: `if error_category == ErrorCategory.SCHEMA:`
- cond: `if next_tier is None:`
- cond: `if state.escalation_count >= cfg.max_escalations:`
- cond: `if state.consecutive_failures < cfg.max_retries:`
- cond: `if any(p in lower for p in parser_patterns):`
- cond: `if not any(p in lower for p in capability_patterns):`
- cond: `return _check_ev_depth_escalation_gate(ctx, next_tier)`
- cond: `if next_tier is None:`
- cond: `if state.escalation_count >= cfg.max_escalations:`
- cond: `if _detect_role_cycle_impl(state.role_history):`
- cond: `if state.consecutive_failures < cfg.max_retries:`
- cond: `return _check_ev_depth_escalation_gate(ctx, next_tier)`
- Failure modes: SCHEMA branch relies on substring match of last_error ('enum' matches unrelated text; parser vs capability split is lexical).; Escalation purely count-based (consecutive_failures >= max_retries) ignores answer quality/progress.; Mutates state.artifacts['harness_suspect'] inside a predicate (side effect).; Cycle detection only over role_history[-6:] pattern.
- Feasible: True — Yes if fire-and-forget: submit to a bounded background executor after the heuristic returns; heuristic result is always authoritative; never await.
- State dict: error_category, next_tier, turns, consecutive_failures, escalation_count, total_repl_failures, harness_failure_ratio, last_error[:512] (scrubbed), role_history[-6:], current_role, heuristic_decision
- Question schema: `{"name": "should_escalate_v1", "properties": {"confidence": {"maximum": 1, "minimum": 0, "type": "number"}, "decision": {"enum": ["ESCALATE", "RETRY_SAME", "FAIL"]}}, "required": ["decision", "confidence"], "type": "object"}`
- [ ] features().knowline_shadow_gates (default OFF) + env kill-switch
- [ ] bounded queue (drop-on-full, counter), per-call timeout <= 2s, circuit breaker on :8198 errors
- [ ] pure predicate preserved: shadow call built from a frozen state snapshot, no state mutation
- [ ] log agreement record {heuristic, knowline, confidence} to parse_events-style JSONL
- [ ] promotion gate: >= 500 shadow pairs and disagreement audit before any authoritative use

### `_should_retry` — `src/graph/decision_gates.py:208-220`
- cond: `if error_category == ErrorCategory.TIMEOUT:`
- cond: `if _regeneration_cap_reached(ctx):`
- cond: `return ctx.state.consecutive_failures < cfg.max_retries`
- Failure modes: TIMEOUT never retried even when transient (hard-coded fail-fast).; Pure counter; no signal on whether the next attempt differs from the last.
- Feasible: True — Yes if fire-and-forget: submit to a bounded background executor after the heuristic returns; heuristic result is always authoritative; never await.
- State dict: error_category, next_tier, turns, consecutive_failures, escalation_count, total_repl_failures, harness_failure_ratio, last_error[:512] (scrubbed), role_history[-6:], current_role, heuristic_decision
- Question schema: `{"name": "should_retry_v1", "properties": {"confidence": {"maximum": 1, "minimum": 0, "type": "number"}, "decision": {"enum": ["RETRY", "NO_RETRY"]}}, "required": ["decision", "confidence"], "type": "object"}`
- [ ] features().knowline_shadow_gates (default OFF) + env kill-switch
- [ ] bounded queue (drop-on-full, counter), per-call timeout <= 2s, circuit breaker on :8198 errors
- [ ] pure predicate preserved: shadow call built from a frozen state snapshot, no state mutation
- [ ] log agreement record {heuristic, knowline, confidence} to parse_events-style JSONL
- [ ] promotion gate: >= 500 shadow pairs and disagreement audit before any authoritative use

## 4. Source hygiene scan

Files scanned: 869; matches: 77; legit: 67; leaks: 10.

### Leaks to remove in Wave BU

| file:line | terms | snippet | patch |
|---|---|---|---|
| `orchestration/prompts/planning_agent.md:21` | gsm8k, humaneval, mmlu | `1. [BENCHMARK] What are the published quality metrics (MMLU, GSM8K, MATH, HumanEval) for e` | Replace '(MMLU, GSM8K, MATH, HumanEval)' with 'standard published quality metrics'. |
| `src/api/routes/chat_delegation.py:1096` | usaco | `"usaco",` | Remove 'usaco' from _is_coding_task / _delegation_compute_task signals; rely on generic 'sample input'/'input format'/'stdin' cues. |
| `src/api/routes/chat_delegation.py:1695` | usaco | `r"\b(?:code\|coding\|python\|program\|function\|implement\|algorithm\|math\|calculate\|com` | Remove 'usaco' from _is_coding_task / _delegation_compute_task signals; rely on generic 'sample input'/'input format'/'stdin' cues. |
| `src/api/routes/chat_delegation_config.py:293` | usaco | `"usaco",` | Remove 'usaco' from coding-signal tuple. |
| `src/api/routes/chat_delegation_decision.py:1344` | usaco | `"USACO",` | Remove 'USACO' from _code_signals_in_q tuples; keep INPUT/OUTPUT FORMAT cues. |
| `src/api/routes/chat_delegation_decision.py:1392` | usaco | `"USACO",` | Remove 'USACO' from _code_signals_in_q tuples; keep INPUT/OUTPUT FORMAT cues. |
| `src/classifiers/xmas_routing.py:52` | aime | `"aime",` | Delete suite tokens from _DOMAIN_KEYWORDS (keep generic 'olympiad', 'multiple choice', 'mcq'); re-run xmas routing parity tests. |
| `src/classifiers/xmas_routing.py:53` | gsm8k | `"gsm8k",` | Delete suite tokens from _DOMAIN_KEYWORDS (keep generic 'olympiad', 'multiple choice', 'mcq'); re-run xmas routing parity tests. |
| `src/classifiers/xmas_routing.py:138` | gpqa | `"gpqa",` | Delete suite tokens from _DOMAIN_KEYWORDS (keep generic 'olympiad', 'multiple choice', 'mcq'); re-run xmas routing parity tests. |
| `src/prompt_builders/constants.py:263` | usaco | `## EXAMPLES: Competitive Programming (stdin/stdout: USACO, Codeforces, etc.)` | Rename example header to 'Competitive Programming (stdin/stdout)'; drop suite name. |

### Legitimate matches

- `src/api/routes/chat_delegation.py:1186` (usaco) — comment/docstring (non-executable)
- `src/autopilot_core/known_null_corpus.py:59` (simpleqa) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/known_null_corpus.py:61` (gpqa) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/known_null_corpus.py:62` (mmlu) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/known_null_corpus.py:65` (livecodebench) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/known_null_corpus.py:69` (usaco) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/multitier_decision.py:299` (lcb) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/mutation_guards.py:1024` (aime) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/mutation_guards.py:1025` (humaneval, mbpp) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/mutation_guards.py:1028` (gpqa) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/mutation_guards.py:1029` (gsm8k) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/mutation_guards.py:1031` (lcb, livecodebench) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/mutation_guards.py:1035` (usaco) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/mutation_guards.py:2414` (gpqa, usaco) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/question_identity.py:22` (gsm8k) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/autopilot_core/tier_specs.py:4` (gpqa) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/classifiers/factual_risk.py:322` (omniscience) — comment/docstring (non-executable)
- `src/harness_loop/pilots/first_feature.py:97` (livecodebench, mmlu, simpleqa) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/harness_loop/pilots/first_feature.py:247` (livecodebench) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/prompt_builders/code_utils.py:404` (usaco) — comment/docstring (non-executable)
- `src/registry/model_descriptors.py:376` (mmlu) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/registry/model_descriptors.py:578` (gpqa, mmlu) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/routing/lrc1_routing_policy.py:135` (humaneval) — suite-alias normalization table entry
- `src/routing/lrc1_routing_policy.py:136` (mbpp) — suite-alias normalization table entry
- `src/routing/lrc1_routing_policy.py:137` (livecodebench) — suite-alias normalization table entry
- `src/security/gaia_egress_guard.py:1` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:3` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:4` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:5` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:11` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:32` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:33` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:49` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:61` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:64` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:74` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:86` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:87` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:93` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:235` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:241` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:246` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:255` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:258` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:260` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:270` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:273` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:285` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:288` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:301` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:304` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:317` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:320` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:332` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:335` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:347` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:361` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:374` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:385` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:391` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:403` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:422` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:424` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/security/gaia_egress_guard.py:426` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/trace/l2/calibrate.py:230` (gaia, swe_bench) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/trace/l2/calibrate.py:248` (gaia, swe_bench) — eval/guard/suite-bookkeeping module (off request hot path)
- `src/trace/l2/loaders.py:290` (gaia) — eval/guard/suite-bookkeeping module (off request hot path)
