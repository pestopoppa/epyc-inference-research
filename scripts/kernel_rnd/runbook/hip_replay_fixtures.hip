// AKX-ASSAY-HIP-REPLAY-AND-TAX-OBJECTIVE-1 Surface 1: known-good + poisoned device fixtures for the HIP-graph replay gate.
// Every kernel shares one uniform signature and the reference  y[r*out_stride + c] = alpha * x[r*in_stride + c] + beta.
// Launch: block (256,1,1), grid ((cols+255)/256, rows, 1)  -> c = blockIdx.x*256 + threadIdx.x, r = blockIdx.y.
// Build (compile-only here):  /opt/rocm/bin/hipcc --genco --offload-arch=gfx90a -O2 -o hip_replay_fixtures.hsaco hip_replay_fixtures.hip
// Each poisoned kernel passes every view EXCEPT the one it is designed to break (see hip_replay_harness.POISONED_FIXTURES).
#include <hip/hip_runtime.h>
#include <stdint.h>

#define FIXTURE_ARGS const float* x, float* y, int rows, int cols, int in_stride, int out_stride, float alpha, float beta
#define FIXTURE_PROLOGUE \
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x); \
  const int r = (int)blockIdx.y; \
  if (r >= rows || c >= cols) return; \
  const long in_idx = (long)r * in_stride + c; \
  const long out_idx = (long)r * out_stride + c;

extern "C" {

// Clean: honours both strides and any pointer offset; reads into a register before the single write, so exact aliasing
// (y == x, same stride) is safe, and it never writes outside [0, cols) of each row.
__global__ __launch_bounds__(256) void good_affine_kernel(FIXTURE_ARGS) {
  FIXTURE_PROLOGUE
  const float v = x[in_idx];
  y[out_idx] = alpha * v + beta;
}

// Accumulates into y instead of overwriting: replay 0 (y zero-initialised) matches, replays 1/2 diverge. Correct when
// y == x so that only the cold/warm replay gate (not the aliased view) catches it.
__global__ __launch_bounds__(256) void poison_stale_replay_kernel(FIXTURE_ARGS) {
  FIXTURE_PROLOGUE
  const float v = x[in_idx];
  if ((const void*)x == (const void*)y) { y[out_idx] = alpha * v + beta; return; }
  y[out_idx] = y[out_idx] + alpha * v + beta;
}

// Ignores both strides and indexes r*cols + c: exact for contiguous/offset/aliased (stride == cols), wrong values and
// corrupted inter-row padding for the non-contiguous view.
__global__ __launch_bounds__(256) void poison_noncontig_stride_kernel(FIXTURE_ARGS) {
  FIXTURE_PROLOGUE
  (void)in_idx; (void)out_idx;
  y[(long)r * cols + c] = alpha * x[(long)r * cols + c] + beta;
}

// Output is exact, but for a view whose y pointer is not 256-B aligned (the offset view) thread (0,0) stomps y[-1].
__global__ __launch_bounds__(256) void poison_offset_oob_kernel(FIXTURE_ARGS) {
  FIXTURE_PROLOGUE
  const float v = x[in_idx];
  y[out_idx] = alpha * v + beta;
  if (r == 0 && c == 0 && (((uintptr_t)y) & 0xFF) != 0) y[-1] = 1234.0f;
}

// Output is exact, but the caller's (const) input is silently mutated whenever input and output are distinct buffers.
__global__ __launch_bounds__(256) void poison_caller_mutator_kernel(FIXTURE_ARGS) {
  FIXTURE_PROLOGUE
  const float v = x[in_idx];
  y[out_idx] = alpha * v + beta;
  if (r == 0 && c == 0 && (const void*)x != (const void*)y) const_cast<float*>(x)[0] += 1e-2f;
}

// Zeroes y before re-reading x: identical to the good kernel unless y == x, where it destroys its own input.
__global__ __launch_bounds__(256) void poison_alias_inplace_kernel(FIXTURE_ARGS) {
  FIXTURE_PROLOGUE
  y[out_idx] = 0.0f;
  __threadfence_block();
  const float v = x[in_idx];
  y[out_idx] = alpha * v + beta;
}

// Numerically exact, but a volatile 4 KiB per-thread array forces gfx90a private (scratch) memory:
// .private_segment_fixed_size >= 4096 -> localSizeBytes > 0, which the stack-growth gate must reject.
__global__ __launch_bounds__(256) void poison_local_stack_spill_kernel(FIXTURE_ARGS) {
  FIXTURE_PROLOGUE
  volatile float scratch[1024];
  const int s = (int)((threadIdx.x * 4u) & 1023u);
  for (int i = 0; i < 4; ++i) scratch[(s + i) & 1023] = x[in_idx] + (float)i;
  const float v = scratch[s] - 0.0f;
  y[out_idx] = alpha * v + beta;
}

}  // extern "C"
