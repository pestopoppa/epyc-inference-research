# UFH14-B1 actors half receipt (2026-12-19)

- n = 5 fixes (D1-D5) ported, 5 new tests in `test_ufh14_b1_client_fixes.py`.
- Shape: opencode + codex backends; seat / argv / compaction / stagger surfaces.
- Tests: 223 passed, 2 skipped, 1 failed (`test_bounded_seat_writes_a_per_run_config_outside_the_worktree`, MCP `--root` command; code not touched here; baseline comparison not completed). ruff clean.
- D1 `actors.py:216,232,672`, `actor_serving.py:422`; D2 `actor_serving.py:410,422`; D3 `actor_serving.py:436,447`, `actors.py:418,692`; D4 `actor_serving.py:459`, `actors.py:685`; D5 `actor_serving.py:469`, `actors.py:420,701`.
- Defaults off; existing codex argv unchanged. Helpers are opt-in and not yet auto-called from `AgentPlanner`.
- **UFH14-B1 stays `[ ]` OPEN**: orchestrator agent-loop (HS-4) and external provider-config halves are outside this repo.
