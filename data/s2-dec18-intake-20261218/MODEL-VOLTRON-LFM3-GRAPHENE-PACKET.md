# MODEL-VOLTRON-LFM3-GRAPHENE-PACKET (Packet A, PRIMARY)

graphene-root LFM3-1.7B upgrade carryover. Offline plan only; nothing was loaded or run.

## Candidates
- incumbent: actual graphene-root phone incumbent
- lfm3_1p7b_official: official LFM3-1.7B
- voltron_1p4_mini_bf16: Voltron-1.4-mini standalone GGUF (3.99 GB)
- voltron_1p4_mini_q8_0: Voltron-1.4-mini standalone GGUF (2.12 GB)
- voltron_1p4_mini_q6_k: Voltron-1.4-mini standalone GGUF (1.64 GB)
- voltron_1p4_mini_q4_k_m: Voltron-1.4-mini standalone GGUF (1.25 GB)
- voltron_1p4_mini_q2_k: Voltron-1.4-mini standalone GGUF (0.836 GB)

## Architecture
24L: 13 conv, 5 SWA, 6 full-attn; d=2048; 16Q/4KV; 128k vocab.

## Frozen protocol
Frozen tokenizers/templates, equal output and wall budgets, untouched later private tasks.
Flags: 262k spec vs 32k eval ctx; 24k max output eval vs 8192 quick-start default.

## Gates
- DO NOT inherit BF16+M8.5 headline scores onto standalone GGUF.
- DO NOT claim phone fit from 1.25 GB Q4_K_M weight size. Phone peak RAM = weights + hybrid conv/SWA/full-attn state + KV cache + runtime scratch + ABI/thermal throttling budget.

## llama.cpp gap
Local archs: lfm2, lfm2moe; lfm3 present: False. Needs >= b12128 or 2-5 eng-day forward-port.

## Stage-3 advance rule
Paired quality diff 95% LB > -2.0 pp, median time-to-valid-answer >= 10% faster at equal output and wall budgets, and phone peak RAM/ABI/thermal met.
