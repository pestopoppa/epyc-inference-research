# FlashHead CPU kernel prototype

Offline, header-only C++17 two-stage lm_head (`flashhead_cpu.hpp`):

1. **Stage 1** – `score[c] = scale[c] * dot(int8 centroid[c], hidden)` (AVX-512 / AVX2+FMA under `-march=native`, scalar fallback), exact top-p clusters via `nth_element` (ties: higher score, lower cluster id).
2. **Stage 2** – gather the `p * cluster_size` token rows through `cluster_index_i32`, exact f32 dots, argmax (ties: lower token id).

`flashhead_verify.cpp` is a CLI (`validate | stage1 | full | bench`) emitting JSON. Build:

    g++ -std=c++17 -O3 -march=native -Wall -Wextra flashhead_verify.cpp -o flashhead_verify
    ./flashhead_verify bench /mnt/raid0/llm/tmp/colab_results/flashhead_qwen4_cluster_fit 512

Qwen4-35B-A3B artifacts: 7760 clusters x 32 x dim 2048 (vocab 248320). `bench` needs ~2 GB RAM and is single-threaded.
Tests: `tests/test_flashhead_cpp_kernel.py` (pure-Python reference; no numpy needed).
