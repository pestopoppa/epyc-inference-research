# KVU-16a v13 reconciliation

Recommend **SUPERSEDED** for the original 27B-specific KVU-16a measurement. The current EXL3 registry estimate separately **NEEDS_REGISTRY_UPDATE** after appropriate measurement and review. Do not substitute the old 27B number.

Origin/main `f247deff8` sets `server_mode.architect_critic.serving_shape.vram_non_kv_gib: 38.03` and ubatch 512. Live :8083 PID 1577347 serves Qwen3.8-Flash-Next-EXL3-3.05bpw + DFlash2 Q8_0 at ubatch 1024. No live server process serves Qwen3.8-27B-Q8_0; active model paths point elsewhere, although historical descriptions and performance catalogues still mention it.

The 27B r3 result was 51,338,338,304 minus 13,690,208,256 = 37,648,130,048 bytes (35.062553 GiB), a two-sample post-health maximum, not a qualified lifetime or runtime peak; it did not update the registry. Sources: root handoff lines 890–935 and `docs/reports/kv-cache/kvu16a-shape-load-r3-result-20261104/README.md`.
