#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash (DS41) Fail-Closed MemoryBill & Chunked CSA2 Indexer Model.

Implements `DS41-INDEXER-MEMBILL-1` (grounded in `intake-3201` `jasontitus/mlx-stream`
and `intake-3218` Eliseev & Mazur `arXiv:2312.17238v1` for EPYC 9655 Zen 5 `E22`
DDR5-5600 `1.13 TiB` + AMD MI210 `64 GiB` HBM2e `gfx90a`):

  1. Fail-closed `MemoryBill` pre-allocation budget tracker across `host_ram` and
     `gpu_hbm` domains, refusing any reservation that breaches budget atomically.
  2. Compact `int32[512]` selected-ID + 1-bit-per-8-token candidate-block chunked
     CSA2 indexer memory model strictly enforcing `<= 2 GiB` transient scoring peak
     across `32K..256K` (and up to `1M`) context lengths.
  3. Explicit prefill transient `munmap` accounting preventing `glibc` malloc's
     large-block arena cache from retaining multi-GiB NUMA-skewed dirty pages across
     EPYC NPS4 quadrants when transitioning from prefill to decode.
  4. DDR5-5600 RAM single-token decode lock-in (`E22-cpu-membw-ddr5-5600-20261129`:
     `485.9-539.3 GB/s` RAM vs `26 GB/s` PCIe Gen4 / `13.8 GB/s` SSD), rejecting
     SSD streaming or PCIe H2D miss-copying on single-token decode.
  5. Prefill-only next-layer / pre-attention router prefetch guard (strictly gated
     to batched MI210 prefill with `n_tokens >= 64`, empty-slot-only zero-eviction,
     and bounded `b <= 4` pinned DMA staging buffers).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Schema & Hardware / DS41 Constants (`intake-3201`, `intake-3218`, `E22`)
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "epyc.ds41_indexer_membill.v1"

GIB = 1024**3
MIB = 1024**2
TIB = 1024**4

# Chunked CSA2 indexer transient cap (mlx-stream `index_select_block_bytes = 2 << 30`).
INDEX_TRANSIENT_CAP_BYTES = 2 * GIB
DEFAULT_MUNMAP_THRESHOLD_BYTES = 4 * MIB

# EPYC 9655 Zen 5 E22 DDR5-5600 & AMD MI210 gfx90a ceilings.
EPYC_RAM_DEFAULT_BUDGET_BYTES = int(1.05 * TIB)  # conservative ceiling within 1.13 TiB host
MI210_HBM_DEFAULT_BUDGET_BYTES = 60 * GIB        # 64 GiB HBM2e minus ROCm/KFD reserve
EPYC_DDR5_5600_BW_MIN_GBPS = 485.9
EPYC_DDR5_5600_BW_MAX_GBPS = 539.3
MI210_PCIE_GEN4_BW_GBPS = 26.0
SSD_UNCACHED_BW_GBPS = 13.8

# Prefill-only router prefetch guard defaults (`intake-3201` + `intake-3218`).
DEFAULT_MIN_PREFILL_PREFETCH_TOKENS = 64
MAX_PINNED_DMA_STAGING_BUFFERS = 4  # Eliseev & Mazur §3.3 fixed b=4 staging pool

VALID_DOMAINS: frozenset[str] = frozenset({"host_ram", "gpu_hbm"})
VALID_PHASES: frozenset[str] = frozenset({"persistent", "prefill", "decode"})
VALID_RECLAIM_POLICIES: frozenset[str] = frozenset(
    {"resident", "munmap_transient", "pool_reusable"}
)

ALLOWED_DECODE_EXPERT_MODES: frozenset[str] = frozenset(
    {"ddr5_ram_cpu_share", "cpu_ram_resident", "moe_cache_cpu_share"}
)
FORBIDDEN_DECODE_EXPERT_MODES: frozenset[str] = frozenset(
    {"ssd_stream", "pcie_h2d_miss_copy", "gpu_lru_offload_pcie", "pcie_offload"}
)

EXPERT_RECORD_BYTES_BY_QUANT: dict[str, int] = {
    "mxfp4": 18_800_000,   # 35.39M params @ ~4.25 bpw = 18.80 MB/expert (288.8 GB routed)
    "exl3_3bpw": 13_300_000,  # K=3 mul1 EXL3 = 13.30 MB/expert (204.5 GB routed)
}

RESIDENT_FOOTPRINT_DEFAULTS: dict[str, dict[str, int]] = {
    "mxfp4": {
        "routed_experts_host_bytes": 288_800_000_000,
        "engram_host_bytes": 195 * GIB,
        "dense_trunk_bytes": 24 * GIB,
    },
    "exl3_3bpw": {
        "routed_experts_host_bytes": 204_500_000_000,
        "engram_host_bytes": 195 * GIB,
        "dense_trunk_bytes": 24 * GIB,
    },
}


class MemoryBillOverflowError(RuntimeError):
    """Raised fail-closed when a reservation, transient cap, or munmap contract is breached."""


class PolicyViolationError(RuntimeError):
    """Raised fail-closed on DDR5-5600 decode lock-in or prefill-only prefetch violation."""


# ---------------------------------------------------------------------------
# DS41 Geometry & Compact Chunked CSA2 Indexer Memory Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DS41Geometry:
    """Verified DeepSeek-V4.1-Flash (`deepseek_v41`) architecture geometry (`intake-3201`)."""

    n_moe_layers: int = 40
    n_routed_experts: int = 384
    top_k: int = 6
    n_shared_experts: int = 1
    hidden_size: int = 5120
    moe_intermediate_size: int = 2304
    hc_mult: int = 4
    window_size: int = 128
    index_topk: int = 512
    candidate_block_size: int = 8
    max_position_embeddings: int = 1_048_576
    served_span_rows: int = 953
    selection_pos_bytes: int = 3
    score_bytes_per_pos: int = 4       # FP32 indexer score
    select_mask_bytes_per_pos: int = 1  # working select/bool buffer (4 + 1 = 5 B/row/pos)

    @property
    def selected_keys(self) -> int:
        return self.window_size + self.index_topk

    @property
    def index_id_bytes_per_row(self) -> int:
        """`int32[512]` selected key IDs per query row (= 2,048 B for index_topk=512)."""
        return self.index_topk * 4

    def candidate_blocks(self, context_positions: int) -> int:
        if context_positions <= 0:
            raise ValueError(f"context_positions must be > 0, got {context_positions}")
        return math.ceil(context_positions / self.candidate_block_size)

    def candidate_bitset_bytes_per_row(self, context_positions: int) -> int:
        """1-bit-per-candidate-block packed bitset bytes per row (`ceil(ceil(N/8)/8)`)."""
        return math.ceil(self.candidate_blocks(context_positions) / 8)

    def compact_selection_bytes_per_row(self, context_positions: int) -> int:
        """Kept compact selection per row: `int32[index_topk]` + 1-bit/block candidate bitset."""
        return self.index_id_bytes_per_row + self.candidate_bitset_bytes_per_row(context_positions)

    def scoring_bytes_per_row(self, context_positions: int) -> int:
        """Transient scoring + working mask + compact block output bytes for 1 query row."""
        return (
            (self.score_bytes_per_pos + self.select_mask_bytes_per_pos) * context_positions
            + self.compact_selection_bytes_per_row(context_positions)
        )


@dataclass(frozen=True)
class ChunkedCSA2IndexerPlan:
    """Memory model for compact `int32[512]` + 1-bit-block chunked CSA2 indexer scoring."""

    context_positions: int
    span_rows: int
    block_rows: int
    n_scoring_blocks: int
    transient_cap_bytes: int
    peak_transient_bytes: int
    selected_ids_bytes: int
    candidate_bitset_bytes: int
    compact_kept_selection_bytes: int
    conservative_carry_bytes: int
    dense_unpacked_baseline_bytes: int
    compact_vs_dense_ratio: float
    candidate_blocks_per_row: int
    index_topk: int
    within_transient_cap: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def plan_chunked_csa2_indexer(
    *,
    context_positions: int,
    span_rows: int | None = None,
    geometry: DS41Geometry = DS41Geometry(),
    transient_cap_bytes: int = INDEX_TRANSIENT_CAP_BYTES,
) -> ChunkedCSA2IndexerPlan:
    """Compute fail-closed chunked CSA2 indexer memory plan strictly capped at `<= 2 GiB`.

    Replaces dense `[rows, positions]` FP32/bool masks with compact `int32[512]` selected IDs
    and 1-bit-per-8-token candidate-block bitsets, and chunks query rows into sequential scoring
    blocks of `block_rows` rows so transient scoring scratch NEVER exceeds `transient_cap_bytes`.
    """
    if context_positions <= 0:
        raise ValueError(f"context_positions must be > 0, got {context_positions}")
    if context_positions > geometry.max_position_embeddings:
        raise MemoryBillOverflowError(
            f"context_positions={context_positions} exceeds DS41 max_position_embeddings="
            f"{geometry.max_position_embeddings}"
        )
    if transient_cap_bytes <= 0:
        raise ValueError(f"transient_cap_bytes must be > 0, got {transient_cap_bytes}")

    eff_span_rows = (
        int(span_rows)
        if span_rows is not None
        else min(context_positions, geometry.served_span_rows)
    )
    if eff_span_rows <= 0:
        raise ValueError(f"span_rows must be > 0, got {eff_span_rows}")

    per_row_transient = geometry.scoring_bytes_per_row(context_positions)
    if per_row_transient > transient_cap_bytes:
        raise MemoryBillOverflowError(
            f"Chunked CSA2 indexer single-row transient ({per_row_transient:,} B) exceeds "
            f"transient_cap_bytes ({transient_cap_bytes:,} B) at context_positions={context_positions}"
        )

    fit_rows = transient_cap_bytes // per_row_transient
    block_rows = min(eff_span_rows, max(1, int(fit_rows)))
    n_blocks = math.ceil(eff_span_rows / block_rows)
    peak_transient = block_rows * per_row_transient

    if peak_transient > transient_cap_bytes:
        raise MemoryBillOverflowError(
            f"Chunked CSA2 indexer peak_transient={peak_transient:,} B exceeds cap "
            f"{transient_cap_bytes:,} B"
        )

    cand_blocks = geometry.candidate_blocks(context_positions)
    sel_ids_bytes = eff_span_rows * geometry.index_id_bytes_per_row
    cand_bitset_bytes = eff_span_rows * geometry.candidate_bitset_bytes_per_row(context_positions)
    compact_kept = sel_ids_bytes + cand_bitset_bytes
    conservative_carry = compact_kept + eff_span_rows * geometry.selection_pos_bytes * context_positions
    dense_baseline = eff_span_rows * (geometry.score_bytes_per_pos + geometry.select_mask_bytes_per_pos) * context_positions
    ratio = dense_baseline / max(1, compact_kept)

    return ChunkedCSA2IndexerPlan(
        context_positions=int(context_positions),
        span_rows=eff_span_rows,
        block_rows=block_rows,
        n_scoring_blocks=n_blocks,
        transient_cap_bytes=int(transient_cap_bytes),
        peak_transient_bytes=peak_transient,
        selected_ids_bytes=sel_ids_bytes,
        candidate_bitset_bytes=cand_bitset_bytes,
        compact_kept_selection_bytes=compact_kept,
        conservative_carry_bytes=conservative_carry,
        dense_unpacked_baseline_bytes=dense_baseline,
        compact_vs_dense_ratio=round(ratio, 3),
        candidate_blocks_per_row=cand_blocks,
        index_topk=geometry.index_topk,
        within_transient_cap=peak_transient <= transient_cap_bytes,
    )


# ---------------------------------------------------------------------------
# Fail-Closed MemoryBill Budget Tracker + Explicit Prefill `munmap` Accounting
# ---------------------------------------------------------------------------


@dataclass
class BillItem:
    name: str
    domain: str          # "host_ram" | "gpu_hbm"
    phase: str           # "persistent" | "prefill" | "decode"
    nbytes: int
    reclaim_policy: str  # "resident" | "munmap_transient" | "pool_reusable"
    description: str = ""
    released: bool = False
    munmapped: bool = False


@dataclass(frozen=True)
class MunmapEvent:
    name: str
    domain: str
    phase: str
    nbytes: int
    reclaimed_to_os: bool = True
    avoided_glibc_arena_retention: bool = True


class MemoryBill:
    """Fail-closed itemized pre-allocation budget tracker with explicit prefill `munmap` accounting."""

    def __init__(
        self,
        *,
        host_ram_budget_bytes: int = EPYC_RAM_DEFAULT_BUDGET_BYTES,
        gpu_hbm_budget_bytes: int = MI210_HBM_DEFAULT_BUDGET_BYTES,
        munmap_threshold_bytes: int = DEFAULT_MUNMAP_THRESHOLD_BYTES,
    ) -> None:
        if host_ram_budget_bytes <= 0:
            raise ValueError(f"host_ram_budget_bytes must be > 0, got {host_ram_budget_bytes}")
        if gpu_hbm_budget_bytes <= 0:
            raise ValueError(f"gpu_hbm_budget_bytes must be > 0, got {gpu_hbm_budget_bytes}")
        if munmap_threshold_bytes < 0:
            raise ValueError(f"munmap_threshold_bytes must be >= 0, got {munmap_threshold_bytes}")

        self.budgets: dict[str, int] = {
            "host_ram": int(host_ram_budget_bytes),
            "gpu_hbm": int(gpu_hbm_budget_bytes),
        }
        self.munmap_threshold_bytes = int(munmap_threshold_bytes)
        self._items: dict[str, BillItem] = {}
        self._live_bytes: dict[str, int] = {"host_ram": 0, "gpu_hbm": 0}
        self._peak_bytes: dict[str, int] = {"host_ram": 0, "gpu_hbm": 0}
        self._phase_peak_bytes: dict[str, dict[str, int]] = {
            "persistent": {"host_ram": 0, "gpu_hbm": 0},
            "prefill": {"host_ram": 0, "gpu_hbm": 0},
            "decode": {"host_ram": 0, "gpu_hbm": 0},
        }
        self._munmap_events: list[MunmapEvent] = []
        self._total_munmapped_bytes: int = 0
        self._glibc_arena_retained_bytes: int = 0

    def budget_bytes(self, domain: str) -> int:
        if domain not in VALID_DOMAINS:
            raise ValueError(f"invalid domain {domain!r}; expected one of {sorted(VALID_DOMAINS)}")
        return self.budgets[domain]

    def live_bytes(self, domain: str) -> int:
        if domain not in VALID_DOMAINS:
            raise ValueError(f"invalid domain {domain!r}")
        return self._live_bytes[domain]

    def peak_bytes(self, domain: str) -> int:
        if domain not in VALID_DOMAINS:
            raise ValueError(f"invalid domain {domain!r}")
        return self._peak_bytes[domain]

    def headroom_bytes(self, domain: str) -> int:
        return self.budgets[domain] - self._live_bytes[domain]

    @property
    def total_munmapped_bytes(self) -> int:
        return self._total_munmapped_bytes

    @property
    def munmap_events(self) -> list[MunmapEvent]:
        return list(self._munmap_events)

    def unreleased_prefill_transients(self) -> list[BillItem]:
        return [
            item
            for item in self._items.values()
            if item.phase == "prefill"
            and item.reclaim_policy == "munmap_transient"
            and not item.released
        ]

    def reserve(
        self,
        name: str,
        nbytes: int,
        *,
        domain: str = "host_ram",
        phase: str = "persistent",
        reclaim_policy: str | None = None,
        description: str = "",
        transient_cap_bytes: int | None = None,
    ) -> BillItem:
        """Fail-closed reservation: validates cap & domain budget BEFORE updating live totals."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("reservation name must be a non-empty string")
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
            raise ValueError(f"reservation {name!r}: nbytes must be a non-negative int, got {nbytes!r}")
        if domain not in VALID_DOMAINS:
            raise ValueError(f"reservation {name!r}: invalid domain {domain!r}")
        if phase not in VALID_PHASES:
            raise ValueError(f"reservation {name!r}: invalid phase {phase!r}")
        if name in self._items and not self._items[name].released:
            raise ValueError(f"duplicate live MemoryBill reservation: {name!r}")

        policy = reclaim_policy
        if policy is None:
            if phase == "prefill" and domain == "host_ram" and nbytes >= self.munmap_threshold_bytes:
                policy = "munmap_transient"
            else:
                policy = "resident"
        if policy not in VALID_RECLAIM_POLICIES:
            raise ValueError(f"reservation {name!r}: invalid reclaim_policy {policy!r}")

        # Large host prefill transients MUST use explicit munmap_transient policy so glibc
        # malloc arenas never retain multi-GiB dirty pages across NPS4 quadrants.
        if (
            phase == "prefill"
            and domain == "host_ram"
            and nbytes >= self.munmap_threshold_bytes
            and policy != "munmap_transient"
        ):
            raise MemoryBillOverflowError(
                f"Prefill host transient {name!r} ({nbytes:,} B >= {self.munmap_threshold_bytes:,} B) "
                f"must declare reclaim_policy='munmap_transient' (got {policy!r}) to avoid glibc arena retention"
            )

        if transient_cap_bytes is not None and nbytes > transient_cap_bytes:
            raise MemoryBillOverflowError(
                f"Reservation {name!r} ({nbytes:,} B) exceeds transient cap ({transient_cap_bytes:,} B)"
            )

        projected = self._live_bytes[domain] + nbytes
        limit = self.budgets[domain]
        if projected > limit:
            raise MemoryBillOverflowError(
                f"MemoryBill OVERFLOW on {domain} reserving {name!r} ({nbytes:,} B): "
                f"projected {projected:,} B > budget {limit:,} B (live={self._live_bytes[domain]:,} B, "
                f"shortfall={projected - limit:,} B)"
            )

        item = BillItem(
            name=name,
            domain=domain,
            phase=phase,
            nbytes=nbytes,
            reclaim_policy=policy,
            description=description,
        )
        self._items[name] = item
        self._live_bytes[domain] = projected
        if projected > self._peak_bytes[domain]:
            self._peak_bytes[domain] = projected
        if projected > self._phase_peak_bytes[phase][domain]:
            self._phase_peak_bytes[phase][domain] = projected
        return item

    def munmap_transient(self, name: str) -> MunmapEvent:
        """Explicitly `munmap` a live prefill/host transient back to OS pages."""
        if name not in self._items:
            raise KeyError(f"MemoryBill item not found: {name!r}")
        item = self._items[name]
        if item.released:
            raise ValueError(f"MemoryBill item {name!r} is already released")
        if item.reclaim_policy != "munmap_transient":
            raise ValueError(
                f"MemoryBill item {name!r} has reclaim_policy={item.reclaim_policy!r}, not 'munmap_transient'"
            )
        item.released = True
        item.munmapped = True
        self._live_bytes[item.domain] -= item.nbytes
        self._total_munmapped_bytes += item.nbytes
        ev = MunmapEvent(
            name=item.name,
            domain=item.domain,
            phase=item.phase,
            nbytes=item.nbytes,
            reclaimed_to_os=True,
            avoided_glibc_arena_retention=(item.domain == "host_ram"),
        )
        self._munmap_events.append(ev)
        return ev

    def release(self, name: str) -> int:
        """Release a live item (delegating to `munmap_transient` for `munmap_transient` items)."""
        if name not in self._items:
            raise KeyError(f"MemoryBill item not found: {name!r}")
        item = self._items[name]
        if item.released:
            raise ValueError(f"MemoryBill item {name!r} is already released")
        if item.reclaim_policy == "munmap_transient":
            return self.munmap_transient(name).nbytes
        item.released = True
        self._live_bytes[item.domain] -= item.nbytes
        if item.domain == "host_ram" and item.phase == "prefill":
            self._glibc_arena_retained_bytes += item.nbytes
        return item.nbytes

    def release_prefill_transients(self) -> dict[str, Any]:
        """Explicitly `munmap` all live prefill `munmap_transient` items and return accounting summary."""
        events: list[MunmapEvent] = []
        for item in list(self.unreleased_prefill_transients()):
            events.append(self.munmap_transient(item.name))
        return {
            "munmapped_count": len(events),
            "munmapped_bytes": sum(e.nbytes for e in events),
            "events": [dataclasses.asdict(e) for e in events],
            "remaining_unreleased_prefill_transients": len(self.unreleased_prefill_transients()),
        }

    def assert_prefill_transients_munmapped(self) -> None:
        """Fail closed at prefill -> decode boundary if any prefill transient was not `munmap`ped."""
        leaked = self.unreleased_prefill_transients()
        if leaked:
            names = [f"{it.name} ({it.nbytes:,} B)" for it in leaked]
            raise MemoryBillOverflowError(
                "Prefill -> decode boundary violation: prefill transients were not explicitly "
                f"munmapped ({len(leaked)} active): " + ", ".join(names)
            )

    def summary(self) -> dict[str, Any]:
        return {
            "budgets": dict(self.budgets),
            "live_bytes": dict(self._live_bytes),
            "peak_bytes": dict(self._peak_bytes),
            "headroom_bytes": {d: self.headroom_bytes(d) for d in VALID_DOMAINS},
            "phase_peak_bytes": {
                p: dict(vals) for p, vals in self._phase_peak_bytes.items()
            },
            "process_bound_bytes": {
                d: max(
                    self._phase_peak_bytes["persistent"][d],
                    self._phase_peak_bytes["prefill"][d],
                    self._phase_peak_bytes["decode"][d],
                )
                for d in VALID_DOMAINS
            },
            "total_munmapped_bytes": self._total_munmapped_bytes,
            "munmap_event_count": len(self._munmap_events),
            "unreleased_prefill_transients": [i.name for i in self.unreleased_prefill_transients()],
            "glibc_arena_retained_bytes": self._glibc_arena_retained_bytes,
            "items": [dataclasses.asdict(it) for it in self._items.values()],
        }


# ---------------------------------------------------------------------------
# DDR5-5600 RAM Single-Token Decode Lock-In (`E22` + `intake-3201` / `3218`)
# ---------------------------------------------------------------------------


def enforce_ddr5_decode_lockin(
    *,
    phase: str,
    expert_execution_mode: str,
    n_tokens: int = 1,
    quant_format: str = "mxfp4",
    geometry: DS41Geometry = DS41Geometry(),
    gpu_cache_hit_rate: float = 0.12,
    ddr5_bw_gbps: float = 512.0,
    pcie_bw_gbps: float = MI210_PCIE_GEN4_BW_GBPS,
    ssd_bw_gbps: float = SSD_UNCACHED_BW_GBPS,
) -> dict[str, Any]:
    """Enforce DDR5-5600 RAM single-token decode lock-in for DS41 miss experts.

    Rejects SSD streaming and PCIe Gen4 H2D expert miss-copying during single-token/small-verify
    decode (`n_tokens <= 8`): on EPYC 9655 `E22` (`485.9-539.3 GB/s`), executing missed routed
    experts in-place on DDR5-5600 RAM is ~17-20x faster than PCIe Gen4 (`26 GB/s`) and ~35-39x
    faster than uncached SSD (`13.8 GB/s`).
    """
    norm_phase = str(phase).strip().lower()
    norm_mode = str(expert_execution_mode).strip().lower()
    norm_quant = str(quant_format).strip().lower()
    if norm_quant not in EXPERT_RECORD_BYTES_BY_QUANT:
        raise ValueError(
            f"unknown quant_format={quant_format!r}; expected one of {sorted(EXPERT_RECORD_BYTES_BY_QUANT)}"
        )
    if n_tokens <= 0:
        raise ValueError(f"n_tokens must be > 0, got {n_tokens}")
    if not (0.0 <= gpu_cache_hit_rate <= 1.0):
        raise ValueError(f"gpu_cache_hit_rate must be in [0, 1], got {gpu_cache_hit_rate}")

    expert_bytes = EXPERT_RECORD_BYTES_BY_QUANT[norm_quant]
    routed_bytes_per_token = geometry.n_moe_layers * geometry.top_k * expert_bytes
    miss_bytes_per_token = routed_bytes_per_token * (1.0 - gpu_cache_hit_rate)

    # Raw routed-expert bandwidth ceilings (tok/s, decimal GB/s).
    ddr5_tok_s_ceiling = (ddr5_bw_gbps * 1e9) / max(1.0, float(routed_bytes_per_token))
    pcie_tok_s_ceiling = (pcie_bw_gbps * 1e9) / max(1.0, miss_bytes_per_token)
    ssd_tok_s_ceiling = (ssd_bw_gbps * 1e9) / max(1.0, miss_bytes_per_token)

    is_decode_regime = (norm_phase == "decode") or (n_tokens == 1)
    if is_decode_regime:
        if norm_mode in FORBIDDEN_DECODE_EXPERT_MODES:
            raise PolicyViolationError(
                f"DS41 DDR5-5600 single-token decode lock-in VIOLATION: mode={expert_execution_mode!r} "
                f"is forbidden in phase={norm_phase!r} (n_tokens={n_tokens}). "
                f"EPYC 9655 E22 DDR5-5600 RAM ceiling ({ddr5_tok_s_ceiling:.1f} tok/s) beats "
                f"MI210 PCIe Gen4 H2D miss-copy ({pcie_tok_s_ceiling:.1f} tok/s, "
                f"{ddr5_tok_s_ceiling / max(pcie_tok_s_ceiling, 1e-6):.1f}x slower) and SSD streaming "
                f"({ssd_tok_s_ceiling:.1f} tok/s). Lock decode misses to 'ddr5_ram_cpu_share'."
            )
        if norm_mode not in ALLOWED_DECODE_EXPERT_MODES:
            raise PolicyViolationError(
                f"DS41 DDR5-5600 decode lock-in VIOLATION: unrecognized decode expert mode "
                f"{expert_execution_mode!r}; expected one of {sorted(ALLOWED_DECODE_EXPERT_MODES)}"
            )

    return {
        "phase": norm_phase,
        "n_tokens": int(n_tokens),
        "quant_format": norm_quant,
        "expert_execution_mode": norm_mode,
        "ddr5_lockin_enforced": is_decode_regime,
        "locked_to_ddr5_ram": norm_mode in ALLOWED_DECODE_EXPERT_MODES,
        "routed_bytes_per_token": routed_bytes_per_token,
        "miss_bytes_per_token": int(round(miss_bytes_per_token)),
        "ddr5_ram_tok_s_ceiling": round(ddr5_tok_s_ceiling, 2),
        "pcie_gen4_miss_tok_s_ceiling": round(pcie_tok_s_ceiling, 2),
        "ssd_stream_tok_s_ceiling": round(ssd_tok_s_ceiling, 2),
        "ddr5_vs_pcie_speedup": round(ddr5_tok_s_ceiling / max(pcie_tok_s_ceiling, 1e-9), 2),
        "ddr5_vs_ssd_speedup": round(ddr5_tok_s_ceiling / max(ssd_tok_s_ceiling, 1e-9), 2),
    }


# ---------------------------------------------------------------------------
# Prefill-Only Next-Layer Router Prefetch Guard (`intake-3201` + `intake-3218`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouterPrefetchDecision:
    authorized: bool
    phase: str
    n_tokens: int
    min_prefill_tokens: int
    staging_buffers: int
    staging_bytes: int
    evict_resident_slots: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class RouterPrefetchGuard:
    """Fail-closed guard restricting zero-training next-layer router prefetch to batched prefill."""

    def __init__(
        self,
        *,
        min_prefill_tokens: int = DEFAULT_MIN_PREFILL_PREFETCH_TOKENS,
        max_staging_buffers: int = MAX_PINNED_DMA_STAGING_BUFFERS,
        quant_format: str = "mxfp4",
    ) -> None:
        if min_prefill_tokens < 2:
            raise ValueError(f"min_prefill_tokens must be >= 2, got {min_prefill_tokens}")
        if not (1 <= max_staging_buffers <= MAX_PINNED_DMA_STAGING_BUFFERS):
            raise ValueError(
                f"max_staging_buffers must be in [1, {MAX_PINNED_DMA_STAGING_BUFFERS}], "
                f"got {max_staging_buffers}"
            )
        norm_quant = str(quant_format).strip().lower()
        if norm_quant not in EXPERT_RECORD_BYTES_BY_QUANT:
            raise ValueError(f"unknown quant_format={quant_format!r}")
        self.min_prefill_tokens = int(min_prefill_tokens)
        self.max_staging_buffers = int(max_staging_buffers)
        self.quant_format = norm_quant
        self.expert_record_bytes = EXPERT_RECORD_BYTES_BY_QUANT[norm_quant]

    def authorize(
        self,
        *,
        phase: str,
        n_tokens: int,
        staging_buffers: int = MAX_PINNED_DMA_STAGING_BUFFERS,
        evict_resident_slots: bool = False,
        bill: MemoryBill | None = None,
        bill_item_name: str = "prefill_router_prefetch_dma_staging",
    ) -> RouterPrefetchDecision:
        """Authorize next-layer router prefetch strictly for batched prefill; fail closed otherwise."""
        norm_phase = str(phase).strip().lower()
        if norm_phase != "prefill":
            raise PolicyViolationError(
                f"RouterPrefetchGuard VIOLATION: next-layer router prefetch is strictly PREFILL-ONLY "
                f"(refused in phase={phase!r}, n_tokens={n_tokens}). During single-token decode, "
                "execute missed experts in-place on DDR5-5600 RAM instead of PCIe prefetching."
            )
        if n_tokens < self.min_prefill_tokens:
            raise PolicyViolationError(
                f"RouterPrefetchGuard VIOLATION: batched prefill threshold not met "
                f"(n_tokens={n_tokens} < min_prefill_tokens={self.min_prefill_tokens}); "
                "PCIe H2D transfer cannot amortize below batched prefill width."
            )
        if evict_resident_slots:
            raise PolicyViolationError(
                "RouterPrefetchGuard VIOLATION: evict_resident_slots=True is forbidden; "
                "speculative router lookahead may land into empty slots ONLY (zero evictions)."
            )
        if staging_buffers < 1 or staging_buffers > self.max_staging_buffers:
            raise PolicyViolationError(
                f"RouterPrefetchGuard VIOLATION: staging_buffers={staging_buffers} outside "
                f"fixed pinned DMA pool [1, {self.max_staging_buffers}] (Eliseev & Mazur §3.3)."
            )

        staging_bytes = int(staging_buffers) * self.expert_record_bytes
        if bill is not None:
            bill.reserve(
                bill_item_name,
                staging_bytes,
                domain="gpu_hbm",
                phase="prefill",
                reclaim_policy="pool_reusable",
                description=f"b={staging_buffers} fixed pinned DMA staging buffers ({self.quant_format})",
            )

        return RouterPrefetchDecision(
            authorized=True,
            phase=norm_phase,
            n_tokens=int(n_tokens),
            min_prefill_tokens=self.min_prefill_tokens,
            staging_buffers=int(staging_buffers),
            staging_bytes=staging_bytes,
            evict_resident_slots=False,
            reason=(
                f"Authorized batched prefill (n_tokens={n_tokens} >= {self.min_prefill_tokens}, "
                f"empty-slot-only, b={staging_buffers} pinned DMA staging buffers)"
            ),
        )


# ---------------------------------------------------------------------------
# End-to-End DS41 Planner & CLI
# ---------------------------------------------------------------------------


def plan_ds41_memory_bill(
    *,
    context_positions: int,
    quant_format: str = "mxfp4",
    host_ram_budget_bytes: int = EPYC_RAM_DEFAULT_BUDGET_BYTES,
    gpu_hbm_budget_bytes: int = MI210_HBM_DEFAULT_BUDGET_BYTES,
    span_rows: int | None = None,
    prefill_batch_tokens: int = 512,
    enable_router_prefetch: bool = True,
    decode_expert_mode: str = "ddr5_ram_cpu_share",
    release_prefill_before_decode: bool = True,
    geometry: DS41Geometry = DS41Geometry(),
) -> dict[str, Any]:
    """Build a complete fail-closed DS41 prefill + decode MemoryBill and policy verification report."""
    norm_quant = str(quant_format).strip().lower()
    if norm_quant not in RESIDENT_FOOTPRINT_DEFAULTS:
        raise ValueError(
            f"unknown quant_format={quant_format!r}; expected one of {sorted(RESIDENT_FOOTPRINT_DEFAULTS)}"
        )

    defaults = RESIDENT_FOOTPRINT_DEFAULTS[norm_quant]
    bill = MemoryBill(
        host_ram_budget_bytes=host_ram_budget_bytes,
        gpu_hbm_budget_bytes=gpu_hbm_budget_bytes,
    )

    # 1. Persistent resident allocations (host DDR5-5600 RAM + MI210 HBM2e).
    bill.reserve(
        "ds41_routed_experts_ram",
        defaults["routed_experts_host_bytes"],
        domain="host_ram",
        phase="persistent",
        reclaim_policy="resident",
        description=f"All 40x384 DS41 routed experts resident in EPYC DDR5-5600 RAM ({norm_quant})",
    )
    bill.reserve(
        "ds41_engram_host_ram",
        defaults["engram_host_bytes"],
        domain="host_ram",
        phase="persistent",
        reclaim_policy="resident",
        description="195 GiB Engram sidecar tables resident in host DDR5-5600 RAM",
    )
    bill.reserve(
        "ds41_dense_trunk_gpu",
        defaults["dense_trunk_bytes"],
        domain="gpu_hbm",
        phase="persistent",
        reclaim_policy="resident",
        description="Dense attention, shared experts, embeddings, LM head on MI210 HBM2e",
    )

    # 2. Chunked CSA2 indexer plan (strictly <= 2 GiB transient cap).
    indexer_plan = plan_chunked_csa2_indexer(
        context_positions=context_positions,
        span_rows=span_rows,
        geometry=geometry,
        transient_cap_bytes=INDEX_TRANSIENT_CAP_BYTES,
    )
    bill.reserve(
        "csa2_indexer_chunk_transient",
        indexer_plan.peak_transient_bytes,
        domain="host_ram",
        phase="prefill",
        reclaim_policy="munmap_transient",
        transient_cap_bytes=INDEX_TRANSIENT_CAP_BYTES,
        description="Chunked CSA2 indexer scoring + working mask transient (<= 2 GiB cap)",
    )
    bill.reserve(
        "csa2_compact_selection_kept",
        indexer_plan.compact_kept_selection_bytes,
        domain="gpu_hbm",
        phase="prefill",
        reclaim_policy="pool_reusable",
        description="Kept int32[512] selected IDs + 1-bit/block candidate bitset",
    )

    # 3. Prefill-only next-layer router prefetch guard (batched MI210 prefill only).
    prefetch_decision: RouterPrefetchDecision | None = None
    if enable_router_prefetch:
        guard = RouterPrefetchGuard(quant_format=norm_quant)
        prefetch_decision = guard.authorize(
            phase="prefill",
            n_tokens=prefill_batch_tokens,
            staging_buffers=MAX_PINNED_DMA_STAGING_BUFFERS,
            evict_resident_slots=False,
            bill=bill,
        )

    # 4. Explicit prefill transient munmap accounting before entering decode.
    munmap_report: dict[str, Any] | None = None
    if release_prefill_before_decode:
        munmap_report = bill.release_prefill_transients()
        bill.release("csa2_compact_selection_kept")
        if prefetch_decision is not None:
            bill.release("prefill_router_prefetch_dma_staging")

    bill.assert_prefill_transients_munmapped()

    # 5. Single-token decode DDR5-5600 RAM lock-in + bounded decode verify wave reservation.
    decode_lockin = enforce_ddr5_decode_lockin(
        phase="decode",
        expert_execution_mode=decode_expert_mode,
        n_tokens=1,
        quant_format=norm_quant,
        geometry=geometry,
    )
    decode_compact_kv_sel = geometry.compact_selection_bytes_per_row(context_positions) * 8
    bill.reserve(
        "csa2_decode_verify_selection",
        decode_compact_kv_sel,
        domain="gpu_hbm",
        phase="decode",
        reclaim_policy="pool_reusable",
        description="Compact int32[512] + 1-bit candidate block selection for 8-tok verify step",
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "context_positions": int(context_positions),
        "quant_format": norm_quant,
        "indexer_plan": indexer_plan.to_dict(),
        "router_prefetch": prefetch_decision.to_dict() if prefetch_decision else None,
        "prefill_munmap": munmap_report,
        "decode_lockin": decode_lockin,
        "memory_bill": bill.summary(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ctx-tokens", type=int, default=131072, help="Context length in tokens")
    ap.add_argument("--quant", choices=sorted(EXPERT_RECORD_BYTES_BY_QUANT), default="mxfp4")
    ap.add_argument("--host-budget-gib", type=float, default=EPYC_RAM_DEFAULT_BUDGET_BYTES / GIB)
    ap.add_argument("--gpu-budget-gib", type=float, default=MI210_HBM_DEFAULT_BUDGET_BYTES / GIB)
    ap.add_argument("--prefill-batch-tokens", type=int, default=512)
    ap.add_argument("--no-router-prefetch", action="store_true")
    ap.add_argument("--decode-expert-mode", type=str, default="ddr5_ram_cpu_share")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    report = plan_ds41_memory_bill(
        context_positions=args.ctx_tokens,
        quant_format=args.quant,
        host_ram_budget_bytes=int(args.host_budget_gib * GIB),
        gpu_hbm_budget_bytes=int(args.gpu_budget_gib * GIB),
        prefill_batch_tokens=args.prefill_batch_tokens,
        enable_router_prefetch=not args.no_router_prefetch,
        decode_expert_mode=args.decode_expert_mode,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        idx = report["indexer_plan"]
        mb = report["memory_bill"]
        print(
            f"DS41 MemoryBill OK | ctx={args.ctx_tokens:,} | quant={args.quant} | "
            f"indexer_peak={idx['peak_transient_bytes'] / GIB:.3f} GiB (<=2.000 GiB, "
            f"blocks={idx['n_scoring_blocks']}x{idx['block_rows']}) | "
            f"munmapped={mb['total_munmapped_bytes'] / MIB:.1f} MiB | "
            f"host_peak={mb['peak_bytes']['host_ram'] / GIB:.2f} GiB | "
            f"gpu_peak={mb['peak_bytes']['gpu_hbm'] / GIB:.2f} GiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
