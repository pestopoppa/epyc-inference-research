"""Bounded escalation for a process group captured at launch."""

import os
import signal
import time
from typing import Callable, Optional


class ProcessGroupSurvived(RuntimeError):
    """The group did not drain within the SIGKILL grace period."""


def terminate_process_group(
    pgid: int, *, grace_s: float, kill_grace_s: Optional[float] = None,
    verified_empty: Optional[Callable[[], bool]] = None,
    validate: Optional[Callable[[], None]] = None,
    pump: Callable[[float], None] = time.sleep,
) -> tuple[str, ...]:
    """Signal an owned group and return the names of signals successfully sent.

    By default, poll for kernel group disappearance, including zombie reaping.
    A caller retaining the leader for identity verification can supply its own
    live-member census. The caller must guarantee ownership before signalling.
    """
    if type(pgid) is not int or pgid <= 0:
        raise ValueError("pgid must be a positive integer")

    def kernel_group_empty() -> bool:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        return False

    empty = kernel_group_empty if verified_empty is None else verified_empty
    if kill_grace_s is None:
        kill_grace_s = grace_s
    sent = []
    for sig, phase_grace in ((signal.SIGTERM, grace_s), (signal.SIGKILL, kill_grace_s)):
        if empty():
            return tuple(sent)
        if validate is not None:
            validate()
        try:
            os.killpg(pgid, sig)
            sent.append(sig.name)
        except ProcessLookupError:
            # Let the selected verification method confirm disappearance.
            pass
        deadline = time.monotonic() + phase_grace
        while not empty():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            pump(min(0.05, remaining))
        else:
            return tuple(sent)
    raise ProcessGroupSurvived(f"owned group {pgid} survived {sent}")
