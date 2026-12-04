"""Shared crash-avoidance policy for Super-155+ llama-server / llama-bench harnesses.

DeepSeek-V4.1-Flash (ds41f) aborts with GGML_ASSERT(q->ne[3] % mask->ne[3] == 0) in
common_fit_params -> build_compressed_attention -> ggml_flash_attn_ext unless the server
runs a single slot with a unified KV buffer and fitting disabled. llama-bench has no
--kv-unified flag, so ds41f llama-bench runs at depth > 0 are skipped (d=0 still runs).
"""

# Verified against build-w13-exp llama-server --help: -np/--parallel, -kvu/--kv-unified, -fit/--fit [on|off].
SERVER_SAFE_ARGS = ('-np', '1', '--kv-unified', '--fit', 'off')
BENCH_DEPTH_UNSAFE_MODELS = frozenset({'ds41f'})
_VALUED = {'-np', '--parallel', '-fit', '--fit'}
_BARE = {'-kvu', '--kv-unified', '-no-kvu', '--no-kv-unified'}


def harden_server_cmd(cmd):
    """Return cmd with any slot/KV/fit options replaced by SERVER_SAFE_ARGS."""
    out, it = [], iter(cmd)
    for tok in it:
        if tok in _VALUED:
            next(it, None)
        elif tok not in _BARE:
            out.append(tok)
    return [*out, *SERVER_SAFE_ARGS]


def bench_skip_reason(model_name, depth):
    if model_name in BENCH_DEPTH_UNSAFE_MODELS and depth > 0:
        return {'reason': 'llama-bench lacks --kv-unified; ds41f -d>0 aborts with '
                          'GGML_ASSERT(q->ne[3] % mask->ne[3] == 0)', 'depth': depth}
    return None
