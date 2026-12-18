# VOLTRON-M85-ABLATION-PACKET (Packet B, SEPARATE OPTIONAL)

Full M8.5 table (2.43 GB) ablation; separate from Packet A.

## Score provenance ledger (fail-closed if inherited to standalone GGUF)
- HumanEval: 97.0% (164x1) [BF16+M8.5+long-think only]
- MATH-500: 472/500 [BF16+M8.5+long-think only]
- GPQA: 63.6% (198x1) [BF16+M8.5+long-think only]
- AIME26: 61.7% (30x4) [BF16+M8.5+long-think only]
- LCB test6: 47.7% [BF16+M8.5+long-think only]
- IFEval: 93.8% [BF16+M8.5+long-think only]

## License and decontamination
- LFM Open License v1.0 ($10M annual-revenue threshold); no standalone LICENSE file in Voltron listing.
- 13-gram check is insufficient for teacher/trace decontamination.

## Memory accounting
voltron-plugin.py copies `np.array(np.memmap(...))` to `self.device` (lines [232, 235, 238, 241, 244, 255]); this refutes the zero-VRAM claim.

## Rollback / slot-reuse checklist
- accept/reject equality vs M8.5 target distribution
- draft rollback resets zone/h_cnt/last_pos
- slot reuse clears state
- batch reorder invariance

## Port budget
3-7 (ROCm gfx90a, logits hook) only after CPU reference parity. CPU reference: `m85_cpu_reference` (6 views, INT8+FP16 dequant, rank-8, zone router, bounded KL).
