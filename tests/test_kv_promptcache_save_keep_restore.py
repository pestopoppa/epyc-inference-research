"""KV-PROMPTCACHE-SAVE-AND-KEEP-RESTORE-1: contract simulator + static C++ backport checks (zero GPU)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "benchmark"))
import kv_promptcache_save_keep_restore as m  # noqa: E402

CPP = Path("/mnt/raid0/llm/tmp/s1_kv_promptcache_cow")
BASE_SHA = "afb3717a1"


def test_prompt_cache_save_keeps_the_state_to_restore():
    """Saving the outgoing slot under a tight cap must never evict the entry selected to restore."""
    for backport in (True, False):
        srv = m.Server(n_slots=1, cap_tokens=1500, backport=backport)
        x = m.Entry(tuple(range(1000)), 900)
        srv.ram.append(x)
        slot = srv.slots[0]
        slot.tokens, slot.last_user_end = tuple(range(50_000, 50_700)), 600
        req = tuple(range(1000)) + (7,)
        protect, src = srv._find_restore(slot, req)
        assert protect is x and src == "ram"
        srv._save(slot, protect)
        if backport:
            assert x in srv.ram, "protected restore entry evicted"
            assert srv.ram_used() <= srv.cap_tokens
            assert len(srv.disk) == 1, "outgoing state that cannot fit must spill, not vanish"
        else:
            assert x not in srv.ram  # pre-backport pop_oldest behaviour


def test_two_conversation_shared_system_prompt_reduction():
    new = m.scenario_two_conv(True)
    old = m.scenario_two_conv(False)
    assert new["context_tokens"] >= 20_000 and new["shared_system"] >= 10_000
    assert new["cap_breaches"] == 0
    reduction = 1 - new["mean_switch_eval"] / old["mean_switch_eval"]
    assert reduction >= 0.80, reduction


def test_three_conversation_two_slot_tight_cap():
    new = m.scenario_three_conv(True)
    old = m.scenario_three_conv(False)
    assert new["total_eval"] <= 64
    assert new["cap_breaches"] == 0 and new["max_ram_used"] <= new["cap_tokens"]
    assert new["disk_entries"] >= 1 and new["disk_restores"] >= 1  # disk spill + restore exercised
    assert old["total_eval"] > 64  # the replay really needs the backport


def test_reasoning_stripped_continuation_does_not_trigger_save():
    r = m.reasoning_stripped_trigger(strip=400)
    assert r["saves_triggered_delta"] == 0


def test_normal_next_turn_does_not_trigger_save():
    srv = m.Server(n_slots=1, cap_tokens=10**6)
    c = m.Conv(1, (), 2048)
    m.run_turn(srv, c)
    before = srv.saves_triggered
    assert m.run_turn(srv, c)["eval"] == 16
    assert srv.saves_triggered == before


def test_lost_threshold_gate():
    # divergence inside last user message but < 256 tokens lost -> no save (f_keep high)
    srv = m.Server(n_slots=1, cap_tokens=10**6)
    srv.slots[0].tokens, srv.slots[0].last_user_end = tuple(range(1000)), 1000
    srv.request(tuple(range(900)) + (9999,) * 10, 910)
    assert srv.saves_triggered == 0


# ---- static verification of the C++ backport -------------------------------------------------
needs_cpp = pytest.mark.skipif(not CPP.exists(), reason="C++ CoW worktree absent")


def _read(rel):
    return (CPP / rel).read_text()


@needs_cpp
def test_cpp_symbols_and_guards():
    chat = _read("common/chat.h")
    assert "int32_t last_user_message_end() const" in chat and "it->pos + it->len" in chat
    task_h, task_c = _read("tools/server/server-task.h"), _read("tools/server/server-task.cpp")
    assert "int32_t last_user_end = -1;" in task_h
    assert "const server_prompt_cache_state * protect = nullptr" in task_h
    assert "std::function<void(const server_prompt_cache_state &)> on_evict;" in task_h
    assert "std::list<server_prompt_cache_state> states;" in task_h  # address-stable container
    assert "oldest_unprotected(protect)" in task_c and "evict(victim)" in task_c
    assert "states.pop_front()" not in task_c, "unconditional pop_front must be gone"
    ctx = _read("tools/server/server-context.cpp")
    assert "is_other && lost >= 256" in ctx and "f_keep < 0.5f ||" in ctx
    assert "find_restore(ret->prompt, task.tokens)" in ctx
    assert "slot.prompt.last_user_end = spans.last_user_message_end()" in ctx
    assert "prompt_cache->disk_dir = params_base.slot_save_path" in ctx
    assert "prompt_cache.spill_requested" in ctx and "prompt_cache.spill_state(prompt, d_tgt, d_dft)" in ctx


@needs_cpp
def test_cpp_ggml_untouched():
    out = subprocess.run(["git", "diff", "--name-only", BASE_SHA, "--", "ggml/"], cwd=CPP, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


@needs_cpp
def test_cpp_disk_restore_and_single_protected_spill_symbols():
    task_h, task_c = _read("tools/server/server-task.h"), _read("tools/server/server-task.cpp")
    for sym in ("struct server_prompt_disk_entry", "std::list<server_prompt_disk_entry> disk;", "std::string disk_dir;",
                "bool spill_requested = false;", "bool spill_state(", "static bool read_spill(", "disk_erase(",
                "restore_hook", "const server_prompt_cache_state * protect = nullptr);"):
        assert sym in task_h, sym
    # framed file, atomic write, fail-closed read, disk candidates in selection, reload evicts only unprotected
    for g in ('KVPC_MAGIC[8] = {', 'KVPC_EOF', 'std::rename(tmp.c_str(), path.c_str())', "ftell(f) == KVPC_HDR + s_tgt + s_dft + 8",
              "for (const auto & e : disk)", "auto it_disk = disk.end();", "oldest_unprotected(protect)",
              "corrupt or missing disk cache file", "spill_requested = true;", "if (!disk_dir.empty())"):
        assert g in task_c, g


CPP_TEST = CPP / "tests" / "test-prompt-cache-save-keep.cpp"
CPP_BUILD = Path("/mnt/raid0/llm/builds/s1-kv-promptcache-cpu-check")


@needs_cpp
def test_cpp_unit_test_contract():
    src = CPP_TEST.read_text()
    assert "test_prompt_cache_save_keeps_the_state_to_restore" in src
    assert "test_disk_spill_roundtrip_and_fail_closed" in src
    assert "test_single_protected_entry_tight_cap_spills_to_disk" in src
    assert "test-prompt-cache-save-keep" in _read("tests/CMakeLists.txt")
    exe = CPP_BUILD / "bin" / "test-prompt-cache-save-keep"
    if not exe.exists():
        pytest.skip("offline CPU build of test-prompt-cache-save-keep absent")
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1")
    out = subprocess.run([str(exe)], capture_output=True, text=True, env=env, cwd=CPP)
    assert out.returncode == 0, out.stderr[-2000:]
    assert " 0 failed" in out.stderr
