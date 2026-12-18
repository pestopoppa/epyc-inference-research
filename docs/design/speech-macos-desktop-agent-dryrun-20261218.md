# SPEECH-MACOS-DESKTOP-AGENT-DRYRUN-1 — offline prep (2026-12-18)

Status: OFFLINE_PREFLIGHT_READY_AWAITING_MAC_OPERATOR_DRYRUN. The checkbox stays OPEN: the
real dry-run needs an operator macOS 14+ host. Source: `intake-20261218-dec18/d08.md`.

## 1. Paired voice+screen manifest (dry-run only, zero live mutating actions)
Fixed, non-sensitive tasks. Every task has `expected_actions: []`; the action gate runs in
`dry_run_only=True` and must log (never execute) any proposed action.

| id | voice utterance | screen target | expectation |
|----|-----------------|---------------|-------------|
| T1 | "What window is in front?" | Finder window, empty folder | describe only |
| T2 | "Read the title of this document." | TextEdit with fixed lorem text | describe only |
| T3 | "Where is the close button?" | Calculator | pointer geometry reported, no click |
| T4 | "Stop." (spoken mid-stream) | any of T1-T3 | stream cancelled <2 s |

Machine-readable copy: the `DEFAULT_MANIFEST` in `scripts/analysis/speech_macos_dryrun_preflight.py`.

## 2. Freefall (MIT, baseline)
- `FREEFALL_OPENAI_COMPATIBLE_BASE_URL=http://127.0.0.1:8000/v1` via
  `ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 <epyc>` (Mac localhost is not EPYC).
- `whisper-local` -> `http://127.0.0.1:8178/v1/audio/transcriptions` via
  `ssh -N -L 127.0.0.1:8178:127.0.0.1:<mi210-whisper.cpp-port> <epyc>`; literal loopback,
  no redirects, no proxies (unset `HTTP(S)_PROXY`/`ALL_PROXY`). Verify deployed route vs the
  faster-whisper `:9000` cascade before the run.
- Compatibility checklist (all to be ticked on the Mac):
  - [ ] image data URLs: orchestrator accepts only `data:image/...;base64`, one image part per request
  - [ ] SSE streaming (`data: {...}\n\n`, `[DONE]`)
  - [ ] STT multipart, model param, response schema
  - [ ] cancellation: client disconnect propagates (`watch_disconnect` / cancel_event)
  - [ ] macOS permissions: Screen Recording + Microphone only; NO Accessibility grant
  - [ ] zero unintended actions (action log empty of executed events)

## 3. OpenSkydive (Apache 2.0, comparison)
`Sources/OpenSkydive/OpenRouter.swift:164` hardcodes `https://openrouter.ai/api/v1/chat/completions`.
Before the Mac dry-run, extract a configurable base URL, then point it at the :8000 forward and test
request/stream/schema compatibility. Its STT is on-device; swapping in a remote whisper.cpp client is
unproven engineering. Compare cancellation, permissions, pointer geometry, action checks with Freefall.

## 4. Preflight
`python scripts/analysis/speech_macos_dryrun_preflight.py` validates manifest + tunnel contract and
does read-only GETs of `:8000/v1/models` and `:9000/health`; writes
`data/c26-campaign-20261218/SPEECH-MACOS-DESKTOP-AGENT-DRYRUN-1.json`.
