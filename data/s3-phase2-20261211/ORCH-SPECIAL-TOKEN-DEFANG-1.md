# special token defang

```json
{
  "kind": "special token defang",
  "arm": "on",
  "props": {
    "default_generation_settings": {
      "params": {
        "seed": 4294967295,
        "temperature": 1.0,
        "dynatemp_range": 0.0,
        "dynatemp_exponent": 1.0,
        "top_k": 20,
        "top_p": 0.949999988079071,
        "min_p": 0.05000000074505806,
        "top_n_sigma": -1.0,
        "xtc_probability": 0.0,
        "xtc_threshold": 0.10000000149011612,
        "typical_p": 1.0,
        "repeat_last_n": 64,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "dry_multiplier": 0.0,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dry_penalty_last_n": -1,
        "mirostat": 0,
        "mirostat_tau": 5.0,
        "mirostat_eta": 0.10000000149011612,
        "max_tokens": -1,
        "n_predict": -1,
        "n_keep": 0,
        "n_discard": 0,
        "kv_streaming_sink": 0,
        "kv_streaming_window": 0,
        "ignore_eos": false,
        "stream": false,
        "n_probs": 0,
        "min_keep": 0,
        "chat_format": "Content-only",
        "reasoning_format": "none",
        "reasoning_in_content": false,
        "generation_prompt": "",
        "samplers": [
          "penalties",
          "dry",
          "top_n_sigma",
          "top_k",
          "typ_p",
          "top_p",
          "min_p",
          "xtc",
          "temperature"
        ],
        "speculative.types": "none",
        "speculative.n_max": 3,
        "timings_per_token": false,
        "post_sampling_probs": false,
        "pit_probs": false,
        "backend_sampling": false,
        "rng_poskey": false,
        "lora": []
      },
      "n_ctx": 65536
    },
    "total_slots": 4,
    "model_alias": "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
    "model_ftype": "Q8_0",
    "model_path": "/mnt/raid0/llm/models/ggml-org/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf",
    "modalities": {
      "vision": false,
      "video": false,
      "audio": false
    },
    "media_marker": "<__media_tYcNGlr7mS11woYPoHNvpH132pCfawGh__>",
    "endpoint_slots": true,
    "endpoint_props": false,
    "endpoint_metrics": false,
    "ui": true,
    "ui_settings": {},
    "chat_template": "{#- Qwen4 Jinja chat template for compatibility only. Deliberate omissions:\n    - tool-result ordering is limited to text-only runs with explicit tool_call_id.\n      Media runs keep input order: HF collects media before rendering this template.\n      Missing/null tool_call_id never falls back to id: newer HF versions strip null\n      fields before rendering, so these cases cannot be distinguished here.\n      For full Python ordering semantics, reorder messages before media collection.\n    - tool_calls[].function.arguments is only read as a dict; other types cause exceptions.\n    - no anti-injection: the encoder tokenizes data with allow_special=false, so message\n      text can never become a control token. A flat string cannot express that, and\n      re-tokenizing it does not reproduce the encoder's token ids -- use the Qwen4\n      tokenizer's apply_chat_template(tokenize=True) for exact ids.\n    - the generation blocks (return_assistant_tokens_mask) cover a whole assistant\n      body; the encoder additionally masks out media placeholders inside it.\n-#}\n{%- macro render_content(content) -%}\n    {%- if content is string -%}\n        {{- content -}}\n    {%- elif content is iterable and content is not mapping -%}\n        {%- for item in content -%}\n            {%- if item is string -%}\n                {{- item -}}\n            {%- elif item.get('type') == 'text' -%}\n                {{- item.get('text', '') | default('', true) -}}\n            {%- elif item.get('type') in ('image', 'image_url') -%}\n                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}\n            {%- elif item.get('type') in ('video', 'video_url') -%}\n                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}\n            {%- elif item.get('type') in ('audio', 'audio_url') -%}\n                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}\n            {%- else -%}\n                {{- raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.') -}}\n            {%- endif -%}\n        {%- endfor -%}\n    {%- elif content is not none -%}\n        {{- content | tojson -}}\n    {%- endif -%}\n{%- endmacro -%}\n{%- macro render_reasoning(reasoning) -%}\n    {%- if reasoning is string -%}\n        {{- reasoning -}}\n    {%- elif reasoning is iterable and reasoning is not mapping -%}\n        {%- for item in reasoning -%}\n            {%- if item is string -%}\n                {{- item -}}\n            {%- elif item.get('type') in (none, 'text') -%}\n                {{- item.get('text', '') | default('', true) -}}\n            {%- else -%}\n                {{- item | tojson -}}\n            {%- endif -%}\n        {%- endfor -%}\n    {%- elif reasoning is not none -%}\n        {{- reasoning | tojson -}}\n    {%- endif -%}\n{%- endmacro -%}\n{%- macro render_tools(tools) -%}\n    {{- '# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\\n' -}}\n    {%- for tool in tools -%}\n        {%- if tool is not mapping -%}\n            {{- raise_exception('Unexpected tool spec ' ~ tool ~ '. Expected a function schema dict.') -}}\n        {%- elif tool.get('type') == 'function' and 'function' in tool -%}\n            {{- tool | tojson -}}\n        {%- elif 'function' in tool -%}\n            {{- ({'type': 'function', 'function': tool['function']}) | tojson -}}\n        {%- else -%}\n            {{- ({'type': 'function', 'function': tool}) | tojson -}}\n        {%- endif -%}\n        {{- '\\n' -}}\n    {%- endfor -%}\n    {{- '</tools>\\n\\nIf you choose to call a function, use exactly this format:\\n' -}}\n    {{- '<tool_call>\\n<function={function-name}>\\n<parameter={parameter-name}>\\n{parameter-value}\\n</parameter>\\n</function>\\n</tool_call>' -}}\n{%- endmacro -%}\n{%- macro render_tool_calls(tool_calls) -%}\n    {%- for tool_call in tool_calls -%}\n        {%- if tool_call.function is mapping -%}\n            {%- set name = tool_call.function.get('name', '') -%}\n            {%- set arguments = tool_call.function.get('arguments') -%}\n        {%- else -%}\n            {%- set name = tool_call.get('name', '') -%}\n            {%- set arguments = tool_call.get('arguments') -%}\n        {%- endif -%}\n        {{- '<tool_call>\\n<function=' ~ name ~ '>\\n' -}}\n        {%- if arguments is mapping -%}\n            {%- for arg_name, arg_value in arguments | items -%}\n                {{- '<parameter=' ~ (arg_name if arg_name is string else arg_name | tojson) ~ '>\\n' -}}\n                {{- arg_value if arg_value is string else arg_value | tojson -}}\n                {{- '\\n</parameter>\\n' -}}\n            {%- endfor -%}\n        {%- elif arguments is not none and (arguments is not string or (arguments | trim) != '')  -%}\n            {{- raise_exception('Unexpected argument types. Expected dict.') -}}\n        {%- endif -%}\n        {{- '</function>\\n</tool_call>' -}}\n    {%- endfor -%}\n{%- endmacro -%}\n{%- set enable_thinking = enable_thinking | default(none) -%}\n{%- if enable_thinking is not none and enable_thinking is not boolean -%}\n    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}\n{%- endif -%}\n{%- set reasoning_effort = reasoning_effort | default(none) -%}\n{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\n    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}\n{%- endif -%}\n{%- if enable_thinking is none -%}\n    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n{%- elif enable_thinking -%}\n    {%- if reasoning_effort == 'off' -%}\n        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}\n    {%- endif -%}\n    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\n{%- else -%}\n    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}\n        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}\n    {%- endif -%}\n    {%- set effort = 'off' -%}\n{%- endif -%}\n{%- set preserve_thinking = preserve_thinking | default(true) -%}\n{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}\n    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}\n{%- endif -%}\n{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}\n{{- '<|im_start|>system\\n' + 'Reasoning effort is set to ' + effort + '.' -}}\n{%- if tools -%}\n    {{- '\\n\\n' -}}\n    {{- render_tools(tools) -}}\n{%- endif -%}\n{{- '<|im_end|>\\n' -}}\n{#- Sort text-only tool-result runs only when every explicit tool_call_id resolves. -#}\n{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}\n{%- for message in messages + [none] -%}\n    {%- if message is none or message.get('role') != 'tool' -%}\n        {%- if not order.unresolved -%}\n            {%- set order.pending = order.pending | sort(attribute='position') -%}\n        {%- endif -%}\n        {%- for item in order.pending -%}\n            {%- set order.messages = order.messages + [item.message] -%}\n        {%- endfor -%}\n        {%- set order.pending = [] -%}\n        {%- set order.unresolved = false -%}\n        {%- if message is not none -%}\n            {%- if message.get('role') == 'assistant' -%}\n                {%- set order.call_ids = [] -%}\n                {%- for call in message.get('tool_calls') or [] -%}\n                    {%- if call is mapping and call.get('id') is not none -%}\n                        {%- set order.call_ids = order.call_ids + [call.id | string] -%}\n                    {%- endif -%}\n                {%- endfor -%}\n            {%- endif -%}\n            {%- set order.messages = order.messages + [message] -%}\n        {%- endif -%}\n    {%- else -%}\n        {#- Do not reorder media independently of the processor's already-collected inputs. -#}\n        {%- set content = message.get('content') -%}\n        {%- if content is iterable and content is not string and content is not mapping -%}\n            {%- for part in content -%}\n                {%- if part is not string and (part is not mapping or part.get('type') != 'text') -%}\n                    {%- set order.unresolved = true -%}\n                {%- endif -%}\n            {%- endfor -%}\n        {%- elif content is not none and content is not string -%}\n            {%- set order.unresolved = true -%}\n        {%- endif -%}\n        {%- set cid = message.get('tool_call_id') -%}\n        {%- set match = namespace(position=none) -%}\n        {%- for call_id in order.call_ids -%}\n            {%- if cid is not none and call_id == (cid | string) and match.position is none -%}\n                {%- set match.position = loop.index0 -%}\n            {%- endif -%}\n        {%- endfor -%}\n        {%- if match.position is none -%}\n            {%- set order.unresolved = true -%}\n        {%- endif -%}\n        {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}\n    {%- endif -%}\n{%- endfor -%}\n{%- set messages = order.messages -%}\n{#- with preserve_thinking=false, reasoning survives only on and after the last user turn -#}\n{%- set ns = namespace(last_user=-1) -%}\n{%- if not preserve_thinking -%}\n    {%- for message in messages -%}\n        {%- if message.get('role') == 'user' -%}\n            {%- set ns.last_user = loop.index0 -%}\n        {%- endif -%}\n    {%- endfor -%}\n{%- endif -%}\n{%- for message in messages -%}\n    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}\n    {%- if role in ('system', 'user') -%}\n        {{- '<|im_start|>' + role + '\\n' + render_content(message.get('content')) + '<|im_end|>\\n' -}}\n    {%- elif role == 'assistant' -%}\n        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}\n            {%- set reasoning = '' -%}\n        {%- elif 'reasoning_content' in message -%}\n            {%- set reasoning = render_reasoning(message['reasoning_content']) | trim -%}\n        {%- elif 'reasoning' in message -%}\n            {%- set reasoning = render_reasoning(message['reasoning']) | trim -%}\n        {%- else -%}\n            {%- set reasoning = '' -%}\n        {%- endif -%}\n        {%- set content = render_content(message.get('content')) | trim -%}\n        {{- '<|im_start|>assistant\\n<think>' -}}\n        {#- Keep prefilled tags outside the assistant loss mask. -#}\n        {%- if effort == 'off' and not reasoning -%}\n            {{- '</think>' -}}\n            {%- set think_completion = '' -%}\n        {%- else -%}\n            {%- set think_completion = reasoning + '</think>' -%}\n        {%- endif -%}\n        {%- generation -%}\n        {{- think_completion + content -}}\n        {%- if message.get('tool_calls') -%}\n            {{- render_tool_calls(message['tool_calls']) -}}\n        {%- endif -%}\n        {{- '<|im_end|>' -}}\n        {%- endgeneration -%}\n        {{- '\\n' -}}\n    {%- elif role == 'tool' -%}\n        {{- '<|im_start|>tool\\n' + render_content(message.get('content')) + '\\n<|im_end|>\\n' -}}\n    {%- else -%}\n        {{- raise_exception('Unexpected message role ' ~ message.get('role') ~ '. Supported roles are system, developer, user, assistant and tool.') -}}\n    {%- endif -%}\n{%- endfor -%}\n{%- if add_generation_prompt -%}\n    {{- '<|im_start|>assistant\\n' -}}\n    {{- '<think>' -}}\n    {%- if effort == 'off' -%}\n        {{- '</think>' -}}\n    {%- endif -%}\n{%- endif -%}",
    "chat_template_caps": {
      "supports_object_arguments": true,
      "supports_parallel_tool_calls": true,
      "supports_preserve_reasoning": true,
      "supports_string_content": true,
      "supports_system_role": true,
      "supports_tool_calls": true,
      "supports_tools": true,
      "supports_typed_content": false
    },
    "bos_token": ",",
    "eos_token": "<|im_end|>",
    "build_info": "b11498-fdfabc802",
    "is_sleeping": false,
    "cors_proxy_enabled": false
  },
  "probe_verdicts": {
    "<|vision_start|>": true,
    "<|image_pad|>": true,
    "<|vision_end|>": true,
    "<|video_pad|>": true,
    "<|audio_start|>": true,
    "<|audio_pad|>": true,
    "<|audio_end|>": true,
    "<tools>": false,
    "</tools>": false,
    "<function={function-name}>": false,
    "<parameter={parameter-name}>": false,
    "</parameter>": false,
    "</function>": false,
    "</tool_call>": true,
    "<think>": true,
    "</think>": true,
    ",": true,
    "<|im_end|>": true,
    "<|im_start|>": true,
    "<tool_call>": true,
    "<|endoftext|>": true
  },
  "probe_error": null,
  "spans": {
    "<|im_end|>": {
      "ids": [
        248046
      ],
      "single_token": true
    },
    "<|im_start|>": {
      "ids": [
        248045
      ],
      "single_token": true
    },
    "<tool_call>": {
      "ids": [
        248058
      ],
      "single_token": true
    },
    "<|endoftext|>": {
      "ids": [
        248044
      ],
      "single_token": true
    }
  },
  "defanged": "\\x3c|im_end\\x7c> \\x3c|im_start\\x7c> \\x3ctool_call> \\x3c|endoftext\\x7c>",
  "defanged_ids": [
    3351,
    18,
    66,
    91,
    316,
    6018,
    3351,
    22,
    66,
    29,
    1088,
    87,
    18,
    66,
    91,
    316,
    4747,
    3351,
    22,
    66,
    29,
    1088,
    87,
    18,
    301,
    1687,
    13042,
    29,
    1088,
    87,
    18,
    66,
    91,
    8426,
    703,
    419,
    3351,
    22,
    66,
    29
  ],
  "control_ids_emitted": [],
  "pass": true,
  "chat": {
    "response": {
      "id": "chatcmpl-8cbaf14f",
      "object": "chat.completion",
      "created": 1796950538,
      "model": "frontdoor",
      "choices": [
        {
          "index": 0,
          "message": {
            "role": "assistant",
            "content": "This appears to be a malformed or corrupted tool call response. It contains special tokens that are used internally by language models (such as <|im_end|>, <|im_start|>, <tool_call>, and <|endoftext|>) but lacks any actual content or valid structure. A proper tool call would include a tool name and parameters, while these tokens suggest either a generation error or an attempt to inject/escape the model's formatting.",
            "tool_calls": null,
            "tool_call_id": null,
            "name": null
          },
          "delta": null,
          "finish_reason": "stop"
        }
      ],
      "usage": {
        "prompt_tokens": 2808,
        "completion_tokens": 91,
        "total_tokens": 2899,
        "usage_status": "reported",
        "usage_provenance": [
          "server_reported"
        ],
        "prompt_tokens_details": {
          "cached_tokens": 720
        }
      },
      "x_orchestrator_metadata": null
    },
    "wall_s": 1.6179707240007701
  }
}
```
