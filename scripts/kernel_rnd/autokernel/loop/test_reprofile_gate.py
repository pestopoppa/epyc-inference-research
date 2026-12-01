"""AK-EVAL-KEEPTIME: conditional per-keep reprofile. Synthetic diffs; no profiler runs."""
from contextlib import nullcontext
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest import mock

from . import cpu_profile, cpu_screen, hotspots as hotspots_mod, keep_timing, loop, reprofile_gate, run

HOTSPOTS = [{"dso": "libggml-cpu.so", "symbol": "ggml_vec_dot_q4_K_q8_K", "period": 9},
            {"dso": "libggml-cpu.so", "symbol": "ggml_compute_forward_mul_mat", "period": 3}]
CPP_HOTSPOTS = [
    {"dso": "libgomp.so.1", "symbol": "[unknown]", "period": 100},
    {"dso": "libggml-cpu.so",
     "symbol": "void (anonymous namespace)::tinyBLAS_Q0_AVX<block_q8_0, block_q8_0, float>::gemm4xN<3>(long, long, long, long)",
     "period": 90},
]
DISJOINT = """diff --git a/ggml/src/ggml-cpu/ops.cpp b/ggml/src/ggml-cpu/ops.cpp
@@ -10,3 +10,3 @@ static void ggml_compute_forward_rope_f32(
-    const int n_dims = 4;
+    const int n_dims = 8;
"""
OVERLAP = DISJOINT.replace("ggml_compute_forward_rope_f32", "ggml_vec_dot_q4_K_q8_K")
HEADER_DIFF = """diff --git a/ggml/src/ggml-cpu/ggml-cpu-impl.h b/ggml/src/ggml-cpu/ggml-cpu-impl.h
@@ -42,3 +42,3 @@ static inline void helper_scale_pack(
-    const int lanes = 4;
+    const int lanes = 8;
"""
TINYBLAS_DIFF = """diff --git a/ggml/src/ggml-cpu/llamafile/sgemm.cpp b/ggml/src/ggml-cpu/llamafile/sgemm.cpp
@@ -1534,3 +1534,3 @@ class tinyBLAS_Q0_AVX {
-    for (int64_t l = 0; l < k; ++l) {
+    for (int64_t l = 0; l + 1 < k; l += 2) {
"""
GPU_HOTSPOTS = [
    hotspots_mod.Hotspot(
        signature="void mul_mat_q<(ggml_type)12, 64, 1>(void const*, void const*, float*)",
        total_duration_ns=900, calls=10, share_of_device_time=0.9),
]
GPU_DISJOINT = """diff --git a/ggml/src/ggml-cuda/rope.cu b/ggml/src/ggml-cuda/rope.cu
@@ -20,3 +20,3 @@ static __global__ void rope_neox_f32(
-    const int step = 2;
+    const int step = 4;
"""
GPU_OVERLAP = GPU_DISJOINT.replace("rope_neox_f32", "mul_mat_q")
GPU_HEADER = """diff --git a/ggml/src/ggml-cuda/common.cuh b/ggml/src/ggml-cuda/common.cuh
@@ -12,3 +12,3 @@ static __device__ inline float warp_reduce_sum(
-    int width = 32;
+    int width = 64;
"""


def test_skip_reason_is_conservative():
    assert reprofile_gate.skip_reason(DISJOINT, HOTSPOTS) is not None
    assert reprofile_gate.skip_reason(OVERLAP, HOTSPOTS) is None
    assert reprofile_gate.skip_reason("", HOTSPOTS) is None
    assert reprofile_gate.skip_reason(DISJOINT, []) is None
    assert reprofile_gate.skip_reason(HEADER_DIFF, HOTSPOTS) is None
    assert reprofile_gate.skip_reason("+unparseable_diff", HOTSPOTS) is None
    assert reprofile_gate.hotspot_name("libggml-cpu.so:ns::foo<int>(float)") == "foo"
    assert reprofile_gate.hotspot_name({"symbol": "ggml_vec_dot_q8_0_q8_0.cold"}) == "ggml_vec_dot_q8_0_q8_0"


def _reprofile(diff, observation, timer, *, head="abc123", git_side_effect=None,
               node_calls=None, longctx_calls=None):
    profiled = []

    def profile_loop(*_a, **_k):
        profiled.append(1)
        return {"hotspots": HOTSPOTS, "record": "r"}
    args = SimpleNamespace(worktree=Path("/wt"), store=Path("/store"), cpu_profiler=None)
    git_patch = (mock.patch.object(run, "_git", side_effect=git_side_effect)
                 if git_side_effect is not None
                 else mock.patch.object(run, "_git", return_value=diff))
    with git_patch, \
            mock.patch.object(run, "_cpu_arm", return_value=SimpleNamespace(execution_digest="d")), \
            mock.patch.object(cpu_profile, "profile_loop", side_effect=profile_loop):
        run._reprofile(cpu_launch=lambda: True, cpu_profile_observation=observation,
            direct_launch=lambda: None, anchor_build=[Path("/a")], resumed=None, args=args,
            current_anchor_commit=[head], manifest=lambda: None, screen_state=None,
            node_reprofile=lambda _arm: node_calls.append(1) if node_calls is not None else None,
            longctx_reprofile=lambda: longctx_calls.append(1) if longctx_calls is not None else None,
            publish=lambda *a, **k: None, latest=None, cpu_measurement_window=nullcontext,
            selected_identity=None, resolved_campaign=None, gpu_profile_observation={},
            frozen_requests=None, gpu_long_context_hook=[None], hotspot_rows=[], pp=0, tg=0,
            keep_timer=[timer])
    return profiled


def test_disjoint_keep_skips_with_reason_and_overlapping_keep_reprofiles():
    timer = keep_timing.KeepTimer(head="abc123")
    observation = {"status": "observed", "anchor_commit": "prev000", "hotspots": HOTSPOTS}
    node_calls, longctx_calls = [], []
    assert _reprofile(DISJOINT, observation, timer, node_calls=node_calls, longctx_calls=longctx_calls) == []
    assert node_calls == [] and longctx_calls == []
    skipped = timer.to_dict()["stages"]
    assert skipped[0]["stage"] == "reprofile_cpu" and skipped[0]["skipped"] is True
    assert skipped[0]["reprofile_skipped"] is True and skipped[0]["reason_code"] == "disjoint_hotspot"
    assert "hotspot" in skipped[0]["reason"] and observation["status"] == "observed"
    assert observation["reprofile_skipped"]["reason"] == "disjoint_hotspot"
    timer = keep_timing.KeepTimer(head="abc123")
    assert _reprofile(OVERLAP, {"status": "observed", "anchor_commit": "prev000", "hotspots": HOTSPOTS}, timer) == [1]
    assert timer.to_dict()["stages"] == []


def test_cpp_demangled_hotspot_overlap_runs_reprofile():
    timer = keep_timing.KeepTimer(head="abc123")
    obs = {"status": "observed", "anchor_commit": "prev000", "hotspots": CPP_HOTSPOTS}
    assert _reprofile(TINYBLAS_DIFF, obs, timer) == [1]
    assert timer.to_dict()["stages"] == []


def test_fail_open_controls_always_execute_reprofile():
    # 1. Empty hotspot inventory
    timer = keep_timing.KeepTimer(head="abc123")
    assert _reprofile(DISJOINT, {"status": "observed", "hotspots": []}, timer) == [1]
    assert timer.to_dict()["stages"] == []
    # 2. Unparseable diff
    timer = keep_timing.KeepTimer(head="abc123")
    assert _reprofile("+not_a_unified_diff\n", {"status": "observed", "hotspots": HOTSPOTS}, timer) == [1]
    assert timer.to_dict()["stages"] == []
    # 3. Header / shared-include change
    timer = keep_timing.KeepTimer(head="abc123")
    assert _reprofile(HEADER_DIFF, {"status": "observed", "hotspots": HOTSPOTS}, timer) == [1]
    assert timer.to_dict()["stages"] == []
    # 4. Same-commit runtime-recipe keep (anchor_commit == head)
    timer = keep_timing.KeepTimer(head="abc123")
    assert _reprofile(DISJOINT, {"status": "observed", "anchor_commit": "abc123", "hotspots": HOTSPOTS},
                      timer, head="abc123") == [1]
    assert timer.to_dict()["stages"] == []
    # 5. git diff error fails open cleanly
    timer = keep_timing.KeepTimer(head="abc123")
    assert _reprofile("", {"status": "observed", "hotspots": HOTSPOTS}, timer,
                      git_side_effect=subprocess.CalledProcessError(128, ["git"])) == [1]
    assert timer.to_dict()["stages"] == []
    # 6. Prior observation not observed
    timer = keep_timing.KeepTimer(head="abc123")
    assert _reprofile(DISJOINT, {"status": "unavailable", "hotspots": HOTSPOTS}, timer) == [1]
    assert timer.to_dict()["stages"] == []


def test_gpu_serving_and_bench_reprofile_gate():
    args = SimpleNamespace(worktree=Path("/wt"), store=Path("/store"), model=Path("/m.gguf"))
    # GPU serving disjoint -> skip
    timer = keep_timing.KeepTimer(head="gpu111")
    gpu_obs = {"status": "observed", "anchor_commit": "gpu000", "record": "r0", "primary_window": "short_decode"}
    rows = list(GPU_HOTSPOTS)
    served = []
    with mock.patch.object(run, "_git", return_value=GPU_DISJOINT), \
            mock.patch.object(run.hotspots, "serving_profile", side_effect=lambda *a, **k: served.append(1)):
        run._reprofile(cpu_launch=lambda: None, cpu_profile_observation={},
            direct_launch=lambda: object(), anchor_build=[Path("/a")], resumed=None, args=args,
            current_anchor_commit=["gpu111"], manifest=lambda: None, screen_state=None,
            node_reprofile=lambda _arm: None, longctx_reprofile=lambda: None,
            publish=lambda *a, **k: None, latest=None, cpu_measurement_window=nullcontext,
            selected_identity=None, resolved_campaign=None, gpu_profile_observation=gpu_obs,
            frozen_requests=[], gpu_long_context_hook=[None], hotspot_rows=rows, pp=0, tg=0,
            keep_timer=[timer])
    assert served == [] and rows == GPU_HOTSPOTS
    assert gpu_obs["reprofile_skipped"]["reason"] == "disjoint_hotspot"
    stages = timer.to_dict()["stages"]
    assert stages[0]["stage"] == "reprofile_gpu" and stages[0]["reason_code"] == "disjoint_hotspot"

    # GPU serving overlapping or .cuh header -> runs serving_profile
    for diff in (GPU_OVERLAP, GPU_HEADER):
        timer = keep_timing.KeepTimer(head="gpu222")
        gpu_obs2 = {"status": "observed", "anchor_commit": "gpu111"}
        rows2 = list(GPU_HOTSPOTS)
        served2 = []

        def fake_serving(*_a, **_k):
            served2.append(1)
            return ({"status": "observed", "primary_window": "short_decode", "record": "r1"}, GPU_HOTSPOTS)

        with mock.patch.object(run, "_git", return_value=diff), \
                mock.patch.object(run, "_cpu_arm", return_value=SimpleNamespace(execution_digest="d")), \
                mock.patch.object(run.hotspots, "serving_profile", side_effect=fake_serving):
            run._reprofile(cpu_launch=lambda: None, cpu_profile_observation={},
                direct_launch=lambda: object(), anchor_build=[Path("/a")], resumed=None, args=args,
                current_anchor_commit=["gpu222"], manifest=lambda: None, screen_state=None,
                node_reprofile=lambda _arm: None, longctx_reprofile=lambda: None,
                publish=lambda *a, **k: None, latest=None, cpu_measurement_window=nullcontext,
                selected_identity=None, resolved_campaign=None, gpu_profile_observation=gpu_obs2,
                frozen_requests=[], gpu_long_context_hook=[None], hotspot_rows=rows2, pp=0, tg=0,
                keep_timer=[timer])
        assert served2 == [1] and timer.to_dict()["stages"] == []
        assert gpu_obs2["anchor_commit"] == "gpu222"

    # Legacy llama-bench path: disjoint skips with reprofile_bench, overlap runs hotspots.profile
    timer = keep_timing.KeepTimer(head="bench1")
    rows_b = list(GPU_HOTSPOTS)
    prof_calls = []
    with mock.patch.object(run, "_git", return_value=GPU_DISJOINT), \
            mock.patch.object(run.hotspots, "profile", side_effect=lambda *a, **k: prof_calls.append(1) or GPU_HOTSPOTS):
        run._reprofile(cpu_launch=lambda: None, cpu_profile_observation={},
            direct_launch=lambda: None, anchor_build=[Path("/a")], resumed=None, args=args,
            current_anchor_commit=["bench1"], manifest=lambda: None, screen_state=None,
            node_reprofile=lambda _arm: None, longctx_reprofile=lambda: None,
            publish=lambda *a, **k: None, latest=None, cpu_measurement_window=nullcontext,
            selected_identity=None, resolved_campaign=None, gpu_profile_observation={},
            frozen_requests=[], gpu_long_context_hook=[None], hotspot_rows=rows_b, pp=0, tg=128,
            keep_timer=[timer])
    assert prof_calls == [] and rows_b == GPU_HOTSPOTS
    assert timer.to_dict()["stages"][0]["stage"] == "reprofile_bench"
    assert timer.to_dict()["stages"][0]["reason_code"] == "disjoint_hotspot"

    timer = keep_timing.KeepTimer(head="bench2")
    with mock.patch.object(run, "_git", return_value=GPU_OVERLAP), \
            mock.patch.object(run.hotspots, "profile", side_effect=lambda *a, **k: prof_calls.append(1) or GPU_HOTSPOTS):
        run._reprofile(cpu_launch=lambda: None, cpu_profile_observation={},
            direct_launch=lambda: None, anchor_build=[Path("/a")], resumed=None, args=args,
            current_anchor_commit=["bench2"], manifest=lambda: None, screen_state=None,
            node_reprofile=lambda _arm: None, longctx_reprofile=lambda: None,
            publish=lambda *a, **k: None, latest=None, cpu_measurement_window=nullcontext,
            selected_identity=None, resolved_campaign=None, gpu_profile_observation={},
            frozen_requests=[], gpu_long_context_hook=[None], hotspot_rows=rows_b, pp=0, tg=128,
            keep_timer=[timer])
    assert prof_calls == [1] and timer.to_dict()["stages"] == []


def test_aborted_keep_carries_its_stage_timing_on_the_abort_evidence():
    hypothesis = loop.Hypothesis("k", "statement", "falsifier", "pp512", "ggml/src/x.c")
    planner = mock.Mock()
    planner.propose.return_value = hypothesis
    planner.author.return_value = ("ggml/src/x.c",)
    critic = cpu_screen.RetainedCritic({"hypothesis": hypothesis.to_dict(), "paths": ["ggml/src/x.c"]})
    comparison = run.bench.Comparison(surface="pp512", anchor_samples=[100.0] * 5,
        candidate_samples=[110.0] * 5, effect=0.1, estimator="median_over_median", pairs=5,
        noise_floor_pct=1.0, residency={})
    aborted = loop.RunAborted("anchor guard")
    aborted.keep_path_timing = {"schema": keep_timing.SCHEMA, "stages": []}
    try:
        loop.iterate(planner=planner, critic=critic, context={},
            measure=lambda _h, _p: comparison,
            gate=lambda _h, _p: (True, [run.gates.Verdict("oracle", True)]),
            commit=mock.Mock(side_effect=aborted))
    except loop.RunAborted as exc:
        assert exc.inflight_keep["keep_path_timing"]["schema"] == keep_timing.SCHEMA
    else:
        raise AssertionError("abort must propagate")
