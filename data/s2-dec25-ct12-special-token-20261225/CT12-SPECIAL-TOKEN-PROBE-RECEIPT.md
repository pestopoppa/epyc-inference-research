# CT-12 special-token probe receipt (2026-12-25)

eb237a79b default chat_input_parse_special=false: is_input spans (common/chat.cpp:888,980; server-context.cpp:8226,9714) tokenize user text with parse_special=false -> SAFE. Legacy LLAMA_CHAT_INPUT_PARSE_SPECIAL=1 reproduces OPEN (chat prompt delta == special-parsed count). <tool_call>/<think> are not special vocab tokens on Qwen3.8 builds (NOT_SPECIAL); only <|im_end|>/<|im_start|> are special there, all four are on Qwen4. Raw /tokenize and /completion still parse_special=true by design.

**Recommendation:** Keep server default parse_special=false (never set LLAMA_CHAT_INPUT_PARSE_SPECIAL=1 in prod); keep orchestrator neutraliser as defense-in-depth for older/other servers; mark CT-12 server probe closed for CPU lineup. Caveat: binary worktree HEAD 215cb3d80 vs label eb237a79b.

| model | mode | token | tok(special) | tok(plain) | chat delta | verdict |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B-Q8_0 | default_hardened | `<|im_end|>` | 4 | 7 | 9 | SAFE |
| Qwen4-35B-A3B-Q8_0 | default_hardened | `<|im_start|>system` | 5 | 8 | 10 | SAFE |
| Qwen4-35B-A3B-Q8_0 | default_hardened | `<tool_call>` | 4 | 6 | 7 | SAFE |
| Qwen4-35B-A3B-Q8_0 | default_hardened | `<think>` | 4 | 5 | 6 | SAFE |
| Qwen4-35B-A3B-Q8_0 | legacy_parse_special_1 | `<|im_end|>` | 4 | 7 | 4 | OPEN |
| Qwen4-35B-A3B-Q8_0 | legacy_parse_special_1 | `<|im_start|>system` | 5 | 8 | 5 | OPEN |
| Qwen4-35B-A3B-Q8_0 | legacy_parse_special_1 | `<tool_call>` | 4 | 6 | 4 | OPEN |
| Qwen4-35B-A3B-Q8_0 | legacy_parse_special_1 | `<think>` | 4 | 5 | 4 | OPEN |
| Qwen3.8-27B-Q8_0 | default_hardened | `<|im_end|>` | 4 | 7 | 9 | SAFE |
| Qwen3.8-27B-Q8_0 | default_hardened | `<|im_start|>system` | 5 | 8 | 10 | SAFE |
| Qwen3.8-27B-Q8_0 | default_hardened | `<tool_call>` | 4 | 4 | 4 | NOT_SPECIAL |
| Qwen3.8-27B-Q8_0 | default_hardened | `<think>` | 4 | 4 | 4 | NOT_SPECIAL |
| Qwen3.8-27B-Q8_0 | legacy_parse_special_1 | `<|im_end|>` | 4 | 7 | 4 | OPEN |
| Qwen3.8-27B-Q8_0 | legacy_parse_special_1 | `<|im_start|>system` | 5 | 8 | 5 | OPEN |
| Qwen3.8-27B-Q8_0 | legacy_parse_special_1 | `<tool_call>` | 4 | 4 | 4 | NOT_SPECIAL |
| Qwen3.8-27B-Q8_0 | legacy_parse_special_1 | `<think>` | 4 | 4 | 4 | NOT_SPECIAL |
| Qwen3.8-Flash-Next-UD-IQ4_XS | default_hardened | `<|im_end|>` | 4 | 7 | 9 | SAFE |
| Qwen3.8-Flash-Next-UD-IQ4_XS | default_hardened | `<|im_start|>system` | 5 | 8 | 10 | SAFE |
| Qwen3.8-Flash-Next-UD-IQ4_XS | default_hardened | `<tool_call>` | 4 | 4 | 4 | NOT_SPECIAL |
| Qwen3.8-Flash-Next-UD-IQ4_XS | default_hardened | `<think>` | 4 | 4 | 4 | NOT_SPECIAL |
| Qwen3.8-Flash-Next-UD-IQ4_XS | legacy_parse_special_1 | `<|im_end|>` | 4 | 7 | 4 | OPEN |
| Qwen3.8-Flash-Next-UD-IQ4_XS | legacy_parse_special_1 | `<|im_start|>system` | 5 | 8 | 5 | OPEN |
| Qwen3.8-Flash-Next-UD-IQ4_XS | legacy_parse_special_1 | `<tool_call>` | 4 | 4 | 4 | NOT_SPECIAL |
| Qwen3.8-Flash-Next-UD-IQ4_XS | legacy_parse_special_1 | `<think>` | 4 | 4 | 4 | NOT_SPECIAL |
