# MOBIUS-1 Flash llama.cpp loop contract

MOBIUS-FLASH-LLAMACPP-LOOP-CONTRACT-1 defines a versioned GGUF decision header
and a CPU conformance oracle for the Flash text path. The oracle executes
synthetic scalar operations for both the gfx90a and Zen 5 target descriptors.
Real conversion, model parity, and C++ kernel work follow the
MOBIUS-FLASH-ROCM62-AND-V5-PAIRED-1 GO gate.

## Source and scope

Flash uses 32 weight layers in groups of three causal Gated DeltaNet layers and
one full-attention layer. The middle three groups repeat with shared weights
and a half step after each pass. The decision path reads a closed set of answer
codes at the final token of each question. The shared input state and question
branches have bidirectional full attention within their respective boundaries.
[Intake-5020, semantic-router #10366](https://github.com/vllm-project/semantic-router/issues/10366)

The Flash issue specifies 44 logical cache slots, FP32 interpolation after each
pass, the `mobius-qwen/1` layout, and a 64-question limit. Intake-5021's retained
artifact is the semantic-router README. Its supplemental recovery of #10372
supplies the Flash issue evidence, corroborated by the pinned network code.
[Intake-5021, semantic-router #10372](https://github.com/vllm-project/semantic-router/issues/10372)
[Pinned Flash network](https://huggingface.co/vllm-sr/mobius-1-flash-INT4/blob/b80dd0a0c4114d877f6028a2162efae7212431e5/mobius_network.py)

The Snapdragon port independently observes 44 executions and 11 full-attention
operations, including three repeat executions of full-attention weight layers.
Its device timings describe that port.
[Intake-4984, Snapdragon Flash runner](https://github.com/JLuethe/snapdragon-x2-mobius-1-flash)

## GGUF decision header v1

The field names below are this draft's wire contract. Every field is required,
including the adapter mode when no adapter is used.

| GGUF key | GGUF type | Accepted value |
|---|---|---|
| `general.architecture` | STRING | `mobius-flash` |
| `mobius_flash.version` | UINT32 | `1` |
| `mobius_flash.decision_format` | STRING | `d4-code-readout-v1` |
| `mobius_flash.prompt_layout` | STRING | `mobius-qwen/1` |
| `mobius_flash.attention_mask` | STRING | `prefix_bidir` |
| `mobius_flash.readout` | STRING | `cls_out_fp32` |
| `mobius_flash.max_answer_codes` | UINT32 | `255` |
| `mobius_flash.max_questions` | UINT32 | `64` |
| `mobius_flash.weight_layer_count` | UINT32 | `32` |
| `mobius_flash.recurrence.block_count` | UINT32 | `3` |
| `mobius_flash.recurrence.block_bounds` | ARRAY of UINT32 | `[4, 8, 8, 12, 12, 16]` |
| `mobius_flash.recurrence.pass_count` | UINT32 | `2` per block |
| `mobius_flash.recurrence.steps` | ARRAY of FLOAT32 | `[0.5, 0.5]` per block |
| `mobius_flash.lora_mode` | STRING | `none` or `branch_local` |

Bounds are zero-based, half-open pairs in execution order. Count, exact array
length, type, and values are validated independently. There are no defaults,
aliases, or version downgrades. The dedicated architecture must dispatch
explicitly to the Flash graph or fail. A Qwen3.5 architecture tag on converted
output is a format error even with otherwise valid decision fields.

The Python validator consumes the complete decoded **decision header** and
rejects any unknown key in that mapping, including misspellings and alternate
recurrence namespaces. A future GGUF reader validates wire types, rejects
duplicate keys before decoding into a mapping, and separates only explicitly
recognized container, tokenizer, and tensor metadata from this header. It must
reject leftover keys rather than silently discard them. Python tests check
decoded scalar types and list elements, including rejection of Boolean or
floating-point substitutes for integers.

## Converter and loader

1. Require the upstream decision configuration with the checkpoint and parse
   its decision, prompt, recurrence, readout, and supported adapter declarations.
   Reject unknown or incomplete semantics before any tensor export. Normalize
   to the field names in the table with the `mobius_flash.` prefix removed and
   with `architecture=qwen35` from the base configuration. The executable
   converter starts at this normalized manifest boundary, with no inference
   from the tensor names or base architecture. Preserve the package answer-code
   mappings, applicable question types, and their temperature tables.
2. Inventory the 32 weight layers, their layer kinds, tensor shapes and dtypes,
   and the FP32 `cls_out` rows, whose input width must match the final hidden
   state. Keep shared weight tensors single-copy. A real converter must reject
   incompatible inventories and unsupported source encodings before publishing
   a file. Use BF16 or Q8_0 as the first parity controls. The Flash INT4
   group-32 packing path needs separate exact reconstruction evidence.
3. Validate the target and normalized manifest, then emit the dedicated
   architecture and complete header. Runtimes validate that header again
   before accepting a graph. They must provide the exact ordered 44-slot
   plan, pass-indexed state, branch masks, FP32 readout, and the declared
   adapter policy. A 32-layer linear plan, a single middle span, or a backend
   without the declared semantics fails before inference.

The mock allows only `gfx90a` or `zen5`. Both descriptors accept base-only and
branch-local modes on the CPU oracle. `none` disallows attachment.
`branch_local` allows an optional compatible, immutable attachment and a Boolean
toggle for each question. Enabling without an attachment fails. Unknown
targets, merged adapters, and prefix/state-reread adapter modes are outside v1
and must fail where requested. Real extensions that reread state under an
adapter (Extract and Span) require a separate contract and state lineage.
Verify, Relation, Box, and Track require their own package-specific extensions
to the branch-local scope.
[Adapter scope in semantic-router #10366](https://github.com/vllm-project/semantic-router/issues/10366)

## Graph execution and readout

For each request, execute layers 0–3 once. Execute each of `[4,8)`, `[8,12)`,
and `[12,16)` twice consecutively in increasing block order, then execute
layers 16–31 once. Each repeated pass saves its input `x`, applies the full
block to compute `y`, and computes `0.5*x + 0.5*y` in FP32 before casting back
to the activation dtype. The first blended result is the second pass's input.
Interpolation is on the block boundary. Each layer within the block uses its
normal update.

Assign an independent slot to each `(weight_layer_index, lap)`, where lap is
zero outside the repeated blocks. Keep both attention K/V and causal gated-delta
and convolution state under the logical slot. Prefill the state once per
request and publish immutable per-slot snapshots. Each question forks from the
snapshot for the same slot and updates only its own state. The second lap
receives the prior lap's blended activations, while sourcing its state from its
own logical slot. Sibling branches can share immutable prefix storage. All
mutable branch state has request, question, layer, and lap ownership.

| Full-attention query | Permitted keys |
|---|---|
| State token | Every state token, including later state positions |
| Token in question Q | Every state token and every token in Q, including later tokens in Q |

Gated DeltaNet and convolution updates remain causal. Every question restarts
its positions at the state length. Pass repetition preserves these positions.
Keep caller text literal when constructing the package prompt. An enabled
branch-local LoRA applies its scaled `B(A(x))` delta at the target projection
only on the selected question's rows. Disabled execution takes the base
arithmetic path, preserving its bits even when an adapter is attached.

Apply the FP32 `cls_out` projection to the final input token of each question,
restrict scores to its ordered answer codes, and use the package temperature
for its question type and option count. Softmax returns the complete candidate
distribution, with the first listed code winning a tie in this oracle.
The graph returns one decision per question in request order after prefill,
with zero autoregressive decode steps or generated tokens.

The executable oracle models the layer kinds with key-weighted scalar
aggregation and scalar causal state updates. Its boundary blend and readout
logits use binary32 rounding, and its softmax uses host floating-point
arithmetic. Tests verify the plan, boundary blend, slot ownership, future
visibility, sibling isolation, adapter arithmetic, and final-position readout
for both target descriptors. Real backend conformance requires comparisons
against the same reference package for hidden states and calibrated answer
distributions, with declared tolerances for each dtype.
