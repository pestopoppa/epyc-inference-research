#!/usr/bin/env python3
"""KV-PROMPTCACHE-SAVE-AND-KEEP-RESTORE-1 contract simulator + live replay harness.

Offline: models the llama.cpp server slot selection / prompt-cache contract of upstream PR #35898
(outgoing-slot save when ``lcp < last_user_end and lost >= 256``) co-backported with PR #34873
(protect the entry selected to restore from eviction, strict RAM cap, disk spill on eviction).

Live (DEFERRED until post-AutoPilot, MI210/Zen5): ``--live URL`` replays the same scenarios against a running
llama-server (``--cache-ram N --slot-save-path DIR``) and reads ``timings.prompt_n`` (tokens evaluated).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

LOST_MIN = 256
F_KEEP_THOLD = 0.5
SIM_THOLD = 0.1


def lcp(a, b) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


@dataclass
class Entry:
    tokens: tuple
    last_user_end: int


@dataclass
class Slot:
    tokens: tuple = ()
    last_user_end: int = -1
    t_last: int = -1


@dataclass
class Server:
    n_slots: int
    cap_tokens: int  # RAM cap expressed in cached tokens (1 token == 1 byte-unit)
    backport: bool = True  # #35898 trigger + #34873 protect/spill
    slots: list = field(default_factory=list)
    ram: list = field(default_factory=list)  # oldest first, like std::list
    disk: list = field(default_factory=list)
    clock: int = 0
    max_ram_used: int = 0
    cap_breaches: int = 0
    disk_restores: int = 0
    saves_triggered: int = 0

    def __post_init__(self):
        self.slots = [Slot() for _ in range(self.n_slots)]

    def ram_used(self) -> int:
        return sum(len(e.tokens) for e in self.ram)

    def _track(self):
        used = self.ram_used()
        self.max_ram_used = max(self.max_ram_used, used)
        if used > self.cap_tokens:
            self.cap_breaches += 1

    def _save(self, slot: Slot, protect: Entry | None) -> None:
        if not slot.tokens:
            return
        # already (fully) contained in the cache -> skip
        if any(lcp(e.tokens, slot.tokens) == len(slot.tokens) for e in self.ram):
            return
        new = Entry(slot.tokens, slot.last_user_end)
        if len(new.tokens) > self.cap_tokens:
            return
        self.ram = [e for e in self.ram if not (lcp(e.tokens, new.tokens) == len(e.tokens) and e is not protect)]
        while self.ram_used() + len(new.tokens) > self.cap_tokens:
            victim = next((e for e in self.ram if e is not protect), None) if self.backport else (self.ram[0] if self.ram else None)
            if victim is None:
                if self.backport:
                    self.disk.append(new)  # outgoing state cannot fit without evicting the protected entry
                return
            self.ram.remove(victim)
            if self.backport:
                self.disk.append(victim)  # disk-persistence hook instead of silent pop_front
        self.ram.append(new)
        self._track()

    def _find_restore(self, slot: Slot, req) -> tuple[Entry | None, str]:
        best, src = None, ""
        f_best = len(slot.tokens) and lcp(slot.tokens, req) / len(slot.tokens) or -1.0
        s_best = lcp(slot.tokens, req) / len(req)
        pools = [(e, "ram") for e in self.ram]
        if self.backport:
            pools += [(e, "disk") for e in self.disk]
        for e, where in pools:
            lc = lcp(e.tokens, req)
            fk, sm = lc / len(e.tokens), lc / len(req)
            if fk < 0.25:
                continue
            if f_best < fk and s_best < sm:
                f_best, s_best, best, src = fk, sm, e, where
        return best, src

    def request(self, req: tuple, last_user_end: int) -> dict:
        """Process one completion request; returns {'eval': tokens evaluated, ...}."""
        self.clock += 1
        slot, sim_best, update_cache = None, 0.0, False
        for s in self.slots:
            sim = lcp(s.tokens, req) / len(req)
            if sim > sim_best and sim > SIM_THOLD:
                sim_best, slot = sim, s
        if slot is not None:
            lcp_tok = int(sim_best * len(req) + 0.5)
            f_keep = lcp_tok / len(slot.tokens)
            is_other = slot.last_user_end > 0 and lcp_tok < slot.last_user_end
            lost = len(slot.tokens) - lcp_tok
            update_cache = f_keep < F_KEEP_THOLD or (self.backport and is_other and lost >= LOST_MIN)
        else:
            slot = min(self.slots, key=lambda s: s.t_last)  # LRU
            update_cache = True
        restored_from = ""
        if update_cache:
            self.saves_triggered += 1
            protect, src = self._find_restore(slot, req)
            self._save(slot, protect if src == "ram" else None)
            if protect is not None and (protect in self.ram or protect in self.disk):
                (self.ram if protect in self.ram else self.disk).remove(protect)
                if src == "disk":
                    self.disk_restores += 1
                slot.tokens, slot.last_user_end = protect.tokens, protect.last_user_end
                restored_from = src
            else:
                slot.tokens, slot.last_user_end = (), -1
        n_eval = len(req) - lcp(slot.tokens, req)
        slot.tokens, slot.last_user_end, slot.t_last = req, last_user_end, self.clock
        return {"eval": n_eval, "restored_from": restored_from}

    def finish(self, reply: tuple):
        """Generation done: the slot now holds request + reply."""
        slot = max(self.slots, key=lambda s: s.t_last)
        slot.tokens = slot.tokens + reply


class Conv:
    def __init__(self, cid: int, system: tuple, n_user: int):
        self.cid = cid
        self.toks = system + tuple(range(cid * 1_000_000, cid * 1_000_000 + n_user))
        self.reply_ctr = 0

    def turn(self, n_new: int, reply_len: int = 16, strip_reasoning: int = 0):
        base = self.toks
        if strip_reasoning:
            base = base[:-strip_reasoning]  # reasoning tokens stripped from the history of the next request
        new = tuple(range(self.cid * 1_000_000 + 500_000 + len(self.toks), self.cid * 1_000_000 + 500_000 + len(self.toks) + n_new))
        req = base + new
        self.reply_ctr += 1
        reply = tuple(range(self.cid * 1_000_000 + 900_000 + len(req), self.cid * 1_000_000 + 900_000 + len(req) + reply_len))
        self.toks = req + reply
        return req, len(req), reply


def run_turn(srv: Server, conv: Conv, n_new=16, **kw) -> dict:
    req, lue, reply = conv.turn(n_new, **kw)
    r = srv.request(req, lue)
    srv.finish(reply)
    return r


def scenario_two_conv(backport: bool, sys_len=12_288, user_len=8_192, rounds=3) -> dict:
    system = tuple(range(sys_len))
    srv = Server(n_slots=1, cap_tokens=4 * (sys_len + user_len + 256), backport=backport)
    a, b = Conv(1, system, user_len), Conv(2, system, user_len)
    run_turn(srv, a)
    run_turn(srv, b)
    evals = []
    for _ in range(rounds):
        evals.append(run_turn(srv, a)["eval"])
        evals.append(run_turn(srv, b)["eval"])
    full = sys_len + user_len
    return {"backport": backport, "context_tokens": full, "shared_system": sys_len, "switch_evals": evals,
            "mean_switch_eval": sum(evals) / len(evals), "cap_breaches": srv.cap_breaches}


def scenario_three_conv(backport: bool, conv_len=4096, n_new=16) -> dict:
    srv = Server(n_slots=2, cap_tokens=int(conv_len * 1.5), backport=backport)
    convs = [Conv(i, (), conv_len) for i in (1, 2, 3)]
    for c in convs:
        run_turn(srv, c, n_new=n_new)
    evals = [run_turn(srv, c, n_new=n_new)["eval"] for c in convs]
    return {"backport": backport, "restored_evals": evals, "total_eval": sum(evals), "cap_breaches": srv.cap_breaches,
            "max_ram_used": srv.max_ram_used, "cap_tokens": srv.cap_tokens, "disk_restores": srv.disk_restores,
            "disk_entries": len(srv.disk)}


def reasoning_stripped_trigger(strip=400, n_new=16) -> dict:
    """Same conversation continues with its reasoning tokens stripped: must NOT trigger an outgoing save."""
    srv = Server(n_slots=1, cap_tokens=1_000_000)
    c = Conv(1, (), 2048)
    run_turn(srv, c)
    before = srv.saves_triggered
    # reply of 16 tokens + stripped suffix: lost >= 256 but lcp >= last_user_end
    c.toks = c.toks + tuple(range(7_000_000, 7_000_000 + strip))
    srv.slots[0].tokens = c.toks
    run_turn(srv, c, n_new=n_new, strip_reasoning=strip)
    return {"saves_triggered_delta": srv.saves_triggered - before}


# ---------------------------------------------------------------- live harness (deferred post-AutoPilot)
def _post(url: str, payload: dict) -> dict:
    import urllib.request

    req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:  # noqa: S310 - operator-supplied llama-server URL
        return json.loads(r.read())


def live_replay(base_url: str, sys_len: int, user_len: int, n_new: int) -> dict:
    """2-conversation (>=20K, >=10K shared system) and 3-conversation/2-slot replay; run server with
    --cache-ram <tight> --slot-save-path <dir> -np 1 (scenario A) / -np 2 (scenario B)."""
    system = list(range(1000, 1000 + sys_len))

    def call(tokens):
        out = _post(base_url.rstrip("/") + "/completion", {"prompt": tokens, "n_predict": 16, "temperature": 0, "cache_prompt": True})
        return out["timings"]["prompt_n"], out["tokens"] if "tokens" in out else []

    convs = {c: system + [c * 100_000 + i for i in range(user_len)] for c in (1, 2)}
    evals = []
    for c in (1, 2):
        call(convs[c] + [9] * n_new)
    for _ in range(3):
        for c in (1, 2):
            n, _ = call(convs[c] + [9] * n_new)
            evals.append(n)
    return {"switch_evals": evals, "status": "LIVE_RUN_COMPLETE"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--live", metavar="URL", help="replay against a live llama-server (post-AutoPilot only)")
    ap.add_argument("--sys-len", type=int, default=12_288)
    ap.add_argument("--user-len", type=int, default=8_192)
    ap.add_argument("--n-new", type=int, default=16)
    args = ap.parse_args(argv)
    if args.live:
        print(json.dumps(live_replay(args.live, args.sys_len, args.user_len, args.n_new), indent=2))
        return 0
    out = {
        "two_conv_new": scenario_two_conv(True, args.sys_len, args.user_len),
        "two_conv_baseline": scenario_two_conv(False, args.sys_len, args.user_len),
        "three_conv_new": scenario_three_conv(True),
        "three_conv_baseline": scenario_three_conv(False),
        "reasoning_stripped": reasoning_stripped_trigger(),
        "live_status": "DEFERRED_POST_AUTOPILOT",
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
