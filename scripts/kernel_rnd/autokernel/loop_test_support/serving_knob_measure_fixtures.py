"""Shared serving knob measure fixtures."""

from __future__ import annotations

GIB = 1 << 30


def burst_unit(agg=30.0, accepted=280, ms_per_tok=40.0, *, valid=True, why="ok", vram=50 * GIB, invalid_why=()):
    reqs = [{"predicted_n": 384, "predicted_ms": 384 * ms_per_tok * (1 + 0.05 * k), "draft_n": 700,
             "draft_n_accepted": accepted, "prompt_n": 3824} for k in range(4)]
    return {"uid": "launch-1-a0", "arm": "A", "why": why, "reaped": True, "valid": valid, "invalid_why": list(invalid_why),
            "rec": {"aggregate_tok_s": agg, "requests": reqs, "prompt_n": [3824] * 4, "predicted_n": [384] * 4},
            "res": {"resident": True, "own_vram_b": vram}, "res_post": {"resident": True, "own_vram_b": vram}}


def cell(agg, tps=3.0, itl=0.4):
    return {"K": 4, "valid": True, "invalid_why": [], "aggregate_tok_s": agg, "per_request_decode_tok_s_p50": agg / 4,
            "tokens_per_verify_step": tps, "ttft_p95_s": 20.0, "itl_p95_s": itl, "n_completed": 30}


def arm_run(label, k1, k4, *, tps=3.0, valid=True, probe=None, ready=True, alive=True, oom=None, vram=50 * GIB):
    return {"kind": "arm_run", "label": label, "arm": label, "valid": valid, "invalid_why": [] if valid else ["x"],
            "cells": {"1": cell(k1, tps), "2": cell((k1 + k4) / 2, tps), "4": cell(k4, tps)}, "probe": {"garbage": probe},
            "info": {"ready": ready, "alive": alive, "oom_line": oom, "residency": {"resident": True, "own_vram_b": vram}}}


def runs(*a, n=3, **kw):
    """n valid units of one label (min_steady_units defaults to 3)."""
    return [arm_run(*a, **kw) for _ in range(n)]


MODEL = "/m/target.gguf"


REGISTRY = {
    "server_mode": {"srv": {
        "slots": 4, "cache_ram": 65536, "ctx_checkpoints": 32, "model_role": "big", "shared_with": ["coder"],
        "serving_shape": {"n_ctx": 393216, "batch": 512, "ubatch": 512, "kv_unified": True,
                          "kv_quant": {"k": "q8_0", "v": "q8_0"}},
        "acceleration": {"draft_max": 7, "drafter_selection": {"drafter": "dflash2"}}, "model": MODEL}},
    "roles": {
        "big": {"generation_defaults": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                "drafters": {"dflash2": {"spec_type": "draft-dflash", "draft_model": "/m/dflash.gguf", "draft_max": 7, "ngld": 99},
                             "mtp": {"spec_type": "draft-mtp", "draft_model": MODEL, "draft_max": 4},
                             "dspark": {"spec_type": "draft-dspark", "draft_model": "/m/dspark.gguf", "draft_max": 4}}},
        "coder": {"generation_defaults": {"temperature": 0.3}}}}
