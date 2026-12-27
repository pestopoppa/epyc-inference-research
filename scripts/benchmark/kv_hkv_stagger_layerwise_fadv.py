"""KV-HKV-STAGGER-LAYERWISE-FADV-1 offline pre-stage (CPU / KVU-20 leg, MIT HKV ideas)."""
from __future__ import annotations

import ctypes
import hashlib
import mmap
import os
import random
import re
import struct
import tempfile

PAGE = os.sysconf("SC_PAGE_SIZE")
MAGIC = b"KVU20SP1"
HDR = struct.Struct("<8sQ32s")  # magic, payload_len, sha256


def r6(x: float) -> float:
    return round(float(x), 6)


# ---------------- Non-goal guards ----------------
class NonGoalRefusal(RuntimeError):
    pass


def refuse_nvme_primary_l4(tier: str, host_ram_tb: float = 1.13) -> None:
    if tier.lower() in ("nvme", "nvme_primary", "l4_nvme"):
        raise NonGoalRefusal(
            f"NVMe-primary L4 KV offload refused: host has {host_ram_tb} TB DDR5 (non-goal, D4)")


def refuse_qbox_pruning(head_dim: int, normalized_keys: bool) -> None:
    if head_dim == 128 and normalized_keys:
        raise NonGoalRefusal("QBox pruning on 128-D normalized keys refused (declined in D4)")


# ---------------- Component A ----------------
def align_up(n: int, page: int = PAGE) -> int:
    return (n + page - 1) // page * page


def pack_aligned(payload: bytes) -> bytes:
    """Header(48B)+payload zero-padded so total length is a page multiple."""
    body = HDR.pack(MAGIC, len(payload), hashlib.sha256(payload).digest()) + payload
    return body + b"\0" * (align_up(len(body)) - len(body))


def unpack_aligned(blob: bytes) -> bytes:
    magic, n, digest = HDR.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError("bad magic")
    payload = blob[HDR.size:HDR.size + n]
    if hashlib.sha256(payload).digest() != digest:
        raise ValueError("sha256 mismatch")
    return payload


def spill_session(path: str, payload: bytes) -> dict:
    """Atomic page-aligned write: tmp -> fdatasync -> fadvise(DONTNEED) -> rename."""
    blob = pack_aligned(payload)
    d = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".spill.")
    try:
        view = memoryview(blob)
        off = 0
        while off < len(blob):
            off += os.write(fd, view[off:])
        os.fdatasync(fd)
        os.posix_fadvise(fd, 0, len(blob), os.POSIX_FADV_DONTNEED)
        os.close(fd)
        fd = -1
        os.replace(tmp, path)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return {"aligned_len": len(blob), "page_size": PAGE, "sha256": hashlib.sha256(payload).hexdigest()}


def restore_session(path: str) -> bytes:
    with open(path, "rb") as f:
        blob = f.read()
        os.posix_fadvise(f.fileno(), 0, len(blob), os.POSIX_FADV_DONTNEED)
    return unpack_aligned(blob)


def resident_fraction(path: str) -> float:
    """Fraction of file pages resident in page cache via mincore(2)."""
    size = os.path.getsize(path)
    if size == 0:
        return 0.0
    npages = (size + PAGE - 1) // PAGE
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), size, access=mmap.ACCESS_COPY)
        try:
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            vec = (ctypes.c_ubyte * npages)()
            if libc.mincore(ctypes.c_void_p(addr), size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            res = sum(v & 1 for v in vec)
            del vec
        finally:
            try:
                mm.close()
            except BufferError:
                pass
    return r6(res / npages)


# ---------------- Component B ----------------
class StaggeredIndexer:
    """<=1 layer refreshed per decode step; double-buffered; StrideKV s reuse.

    Per-layer refresh period = max(stride, n_layers) (round-robin, one layer/step).
    Refresh at step t writes staging_idx; published (swapped) at start of step t+1.
    Selection = sink + cached top-k over middle + always-fresh recent window.
    """

    def __init__(self, n_layers: int, stride: int = 2, k: int = 8, sink: int = 4, recent: int = 16):
        self.L, self.s, self.k, self.sink, self.recent = n_layers, stride, k, sink, recent
        self.active_idx = [None] * n_layers
        self.staging_idx = [None] * n_layers
        self.computed_at = [-1] * n_layers
        self.active_at = [-1] * n_layers
        self.step = 0
        self.max_per_step = 0
        self.max_staleness = 0

    def _topk(self, scores, n_ctx):
        lo, hi = self.sink, max(self.sink, n_ctx - self.recent)
        mid = sorted(range(lo, hi), key=lambda i: (-scores[i], i))[: self.k]
        return sorted(mid)

    def decode_step(self, scores_per_layer, n_ctx: int) -> list[list[int]]:
        t = self.step
        for l in range(self.L):  # publish previous step's staging
            if self.staging_idx[l] is not None:
                self.active_idx[l], self.staging_idx[l] = self.staging_idx[l], None
                self.active_at[l] = self.computed_at[l]
        refreshed = 0
        due = [l for l in range(self.L) if self.active_idx[l] is None and self.computed_at[l] < 0]
        if due:  # warmup: one layer per step, cold layers first
            cand = due[0]
        elif t % max(self.s, self.L) < self.L:
            cand = t % max(self.s, self.L)
        else:
            cand = None
        if cand is not None and cand < self.L and (self.computed_at[cand] < 0 or t - self.computed_at[cand] >= max(self.s, self.L)):
            self.staging_idx[cand] = self._topk(scores_per_layer[cand], n_ctx)
            self.computed_at[cand] = t
            refreshed += 1
        self.max_per_step = max(self.max_per_step, refreshed)
        out = []
        recent = list(range(max(self.sink, n_ctx - self.recent), n_ctx))
        for l in range(self.L):
            mid = self.active_idx[l] or self._fallback(n_ctx)
            out.append(sorted(set(range(min(self.sink, n_ctx))) | set(mid) | set(recent)))
            if self.active_at[l] >= 0:
                self.max_staleness = max(self.max_staleness, t - self.active_at[l])
        self.step += 1
        return out

    def _fallback(self, n_ctx):
        return []


def simulate_stall(n_layers: int, steps: int, stride: int = 2, unit_ms: float = 1.0, staggered: bool = True) -> dict:
    per = []
    for t in range(steps):
        if staggered:
            n = 1 if (t % max(stride, n_layers) < n_layers) else 0
        else:
            n = n_layers if t % stride == 0 else 0
        per.append(n * unit_ms)
    s = sorted(per)
    p50, p99 = s[len(s) // 2], s[min(len(s) - 1, int(0.99 * len(s)))]
    return {"max_layers_per_step": int(max(per) / unit_ms), "max_stall_ms": r6(max(per)),
            "p99": r6(p99), "p50": r6(p50)}


class HardRefusal(RuntimeError):
    pass


COOL_48T_CPUS = frozenset(range(48, 96))


def check_cpu_scope(cpus, threads: int) -> None:
    cpus = set(cpus)
    if threads == 96 or threads > 48:
        raise HardRefusal("96T runs refused: Cool-48T only")
    if cpus & set(range(48)):
        raise HardRefusal("CPUs 0-47 refused: Cool-48T (nodes 2+3) only")
    if not cpus <= COOL_48T_CPUS:
        raise HardRefusal("cpuset outside Cool-48T")


def abba_plan(contexts=(32768, 131072), reps: int = 2) -> list[tuple[int, str]]:
    plan = []
    for c in contexts:
        for _ in range(reps):
            plan += [(c, "A"), (c, "B"), (c, "B"), (c, "A")]
    return plan


def tail_ratio(lat_ms: list[float]) -> float:
    s = sorted(lat_ms)
    return r6(s[min(len(s) - 1, int(0.99 * len(s)))] / s[len(s) // 2])


def paired_tail_harness(cpus, threads: int, live: bool = False, a_lat=None, b_lat=None) -> dict:
    check_cpu_scope(cpus, threads)
    if live:
        raise HardRefusal("live run not enabled in offline pre-stage")
    out = {"mode": "staged", "plan": abba_plan(), "threads": threads}
    if a_lat and b_lat:
        ra, rb = tail_ratio(a_lat), tail_ratio(b_lat)
        out.update(base_ratio=ra, stag_ratio=rb, reduction=r6(1 - rb / ra), meets_30pct=(1 - rb / ra) >= 0.30)
    return out


# ---------------- Component C ----------------
def needle_positions(n_tokens: int, n_needles: int = 8, seed: int = 0) -> list[int]:
    rng = random.Random(seed * 1000003 + n_tokens)
    seg = n_tokens // n_needles
    return [i * seg + rng.randrange(seg // 4, 3 * seg // 4) for i in range(n_needles)]


def simulate_recall(n_tokens: int, mode: str, n_layers: int = 48, n_needles: int = 8, seed: int = 0,
                    drift: float = 0.35) -> dict:
    """Offline KV scorer: layerwise = exact; streaming = per-layer eviction drift accumulates."""
    pos = needle_positions(n_tokens, n_needles, seed)
    rng = random.Random(seed * 7919 + n_tokens + (0 if mode == "layerwise" else 1))
    hits = 0
    for _p in pos:
        margin = 1.0
        if mode == "streaming":
            for _ in range(n_layers):
                margin += rng.gauss(0, drift) - 0.02  # eviction drift random walk
        hits += margin > 0.0
    return {"n_tokens": n_tokens, "mode": mode, "hits": int(hits), "needles": n_needles,
            "recall": r6(hits / n_needles)}


def needle_gate(contexts=(131072, 262144), seed: int = 0) -> dict:
    rows, blocked = [], False
    for n in contexts:
        ref = simulate_recall(n, "layerwise", seed=seed)
        cand = simulate_recall(n, "streaming", seed=seed)
        regress = cand["hits"] < ref["hits"]
        blocked |= regress
        rows.append({"n_tokens": n, "layerwise": ref, "streaming": cand,
                     "regression": regress, "lost_ge_2": ref["hits"] - cand["hits"] >= 2})
    return {"rows": rows, "promotion_blocked": blocked}


def live_needle_gate(endpoint: str | None, allow_live: bool = False):
    if not allow_live or not endpoint:
        raise HardRefusal("live endpoint mode staged only; not enabled")
    raise NotImplementedError("live endpoint mode staged for the live-run leg")


PII_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\b\d{3}[-.]\d{3}[-.]\d{4}\b|\b\d{3}-\d{2}-\d{4}\b")


def pii_hits(text: str) -> int:
    return len(PII_RE.findall(text))
