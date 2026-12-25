#!/bin/bash
export HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0 HIP_VISIBLE_DEVICES=0 LLAMA_KV_AM_BETA=1
mkdir -p slots
echo $$ > server.pid
exec taskset -c 0-3 ../s1_builds/mmid_adaptive_hip/bin/llama-server -m /mnt/raid0/llm/models/Qwen3.8-27B-Q8_0.gguf --host 127.0.0.1 --port 18315 -fa 1 -ctk f16 -ctv f16 -c 16384 -ngl 99 -np 1 --threads-http 2 -t 4 -tb 4 --reasoning off --slot-save-path "$PWD/slots/" --cache-ram 0 --no-warmup >>server.log 2>&1
