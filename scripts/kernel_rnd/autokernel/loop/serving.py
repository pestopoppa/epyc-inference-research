#!/usr/bin/env python3
"""Serving-throughput measurement: a keep is real only if it improves SERVING, not a
llama-bench proxy (R23-43, operator directive 2026-09-04: "the only performance that
matters is serving performance").

WHY THIS EXISTS. llama-bench measures a fixed-workload forward pass. It is deterministic
and cheap -- the right tool for the planner to SCREEN hypotheses -- but it is a PROXY, and
2026-09-04 proved the proxy diverges: two keeps worth +23.3% / +10.1% on the dec-b4 bench
surface moved DFlash2 serving decode by ~0% (71.22 t/s, flat). So the KEEP GATE and the
HEADLINE move to `llama-server` under the champion's CANONICAL RECIPE, which is also the
recipe production needs at promotion -- built once, used for both.

THE RECIPE IS GENERAL. `spec_decode.type` is one of {none, draft-dflash, draft-mtp,
draft-dspark, ...}; a model that does not use speculative decode carries `none` and its
own optimal `np`. Nothing about DFlash2 is baked into the framework; today's champion
just happens to serve the 27B on gfx90a with DFlash2 at np4 (the aggregate-throughput
knee measured by DF2-5).

THE METRIC. `aggregate_tok_s` is the sum of each concurrent slot's reported
`predicted_per_second`. It is not common-window wall throughput; changing to that estimator would
require a new metric identity and calibration.

This module is backend-blind about the kernel: it takes two BUILD DIRECTORIES (champion vs
candidate) and the recipe, and returns a paired A/B `Comparison`-shaped result the loop's
keep gate already knows how to read.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
import concurrent.futures as cf
import base64
import contextlib
import functools
import tempfile
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
from typing import TYPE_CHECKING
import urllib.request
import urllib.error

from . import clock_policy
from . import (floor_selfcheck, headline_admissibility, hip_launch_proof, kernel_coverage, launch_affinity,
               loadgen_selfcheck, lifecycle_observation, procguard, ram_admit, residency, status)
from . import native_server_response as server_response
from .floor_units import FLOOR_UNITS, UNIT_ARM, UNIT_PROCESS, UNIT_SESSION
from .serving_server_owner import (ServerOwnershipRefused, ServerPortOwner,
                                   require_free_port)
from .loop import ActorStopped, MeasurementFailed, MeasurementInvalid

if TYPE_CHECKING:
    from .resolved_recipe import ResolvedRecipe

#: Schema of the on-disk recipe file, and part of the recipe's identity: a schema bump
#: changes what the fields MEAN, so it must change the hash too.
RECIPE_SCHEMA = "epyc.autokernel.canonical_recipe.v1"
#: The temperature every recipe serialised without one was measured at (the retired dataclass
#: default). It is a historical fact kept for hash stability, NOT a served regime.
LEGACY_UNDECLARED_TEMPERATURE = 0.6


def _valid_numa_policy(value: object) -> bool:
    """Accept only numactl policies the recipe can launch and the resolver can parse."""
    if not isinstance(value, str) or not re.fullmatch(
            r"--(?:interleave=(?:all|[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*)|"
            r"membind=[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*)", value):
        return False
    nodes = value.split("=", 1)[1]
    for part in nodes.split(","):
        if "-" in part:
            start, end = part.split("-", 1)
            if int(start) > int(end):
                return False
    return True
LEGACY_INSTRUMENT = "legacy_v1"
MATCHED_INSTRUMENT = "matched_process_v2"
MATCHED_ESTIMATOR = "median(candidate)/median(anchor)-1;paired-bootstrap-p95.v1"
MATCHED_ORDER = "autokernel.evaluator.statistics.OrderSchedule.v1"
MATCHED_CALIBRATION_PAIRS = 24

# ---------------------------------------------------------------------------
# THE UNIT OF A FLOOR (R23-55 / INF-73 U2). A floor is a dispersion, and a
# dispersion only exists relative to WHAT WAS RESAMPLED between two readings.
# INF-70's RETEST-1 measured the same host on the same day in two units:
#
#   * `arm`     -- two readings inside ONE server session (an arm-scoped knob
#                  toggled between requests):            sd 0.501%
#   * `session` -- two readings from two sessions of one process
#   * `process` -- two readings from two SEPARATE launches: sd 2.793%
#
# ~13x coarser between processes than within a session. Sizing against the wrong
# unit is not a rounding error: INF-70's 0.171% ARM floor sized CHAMP-2 THP at 4
# sessions/side where the session-unit answer is 4,780 -- a 1200-fold
# underestimate that would have been spent as real host time. So the unit is a
# REQUIRED field of every floor record, and a gate handed a floor of a different
# unit than the effect REFUSES: it does not warn, and it does not rescale.
# The dependency-free floor_units leaf owns the vocabulary. Keep these imported
# names public here for existing callers, without making bench import serving.

#: The unit `compare` itself measures in: every sample of every arm is a FRESH
#: server launch (`_measure_once` launches, fires `np` requests, tears down), so
#: between-process variance is inside every effect this module produces. DERIVED
#: from the harness, never configured -- a caller cannot relabel it.
COMPARE_EFFECT_UNIT = UNIT_PROCESS
#: Same reasoning for the A/A: `calibrate_floor` relaunches per sample.
CALIBRATION_UNIT = UNIT_PROCESS


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _instrument(instrument, pairs):
    if instrument not in (LEGACY_INSTRUMENT, MATCHED_INSTRUMENT):
        raise RecipeError("unknown serving instrument")
    if instrument == MATCHED_INSTRUMENT and (type(pairs) is not int or not 1 <= pairs <= 64):
        raise RecipeError("matched serving requires 1–64 predeclared pairs")
    return instrument == MATCHED_INSTRUMENT


def _matched_plan(pairs, *, seed=None, futility=None):
    from ..evaluator.statistics import OrderSchedule, ORDER_ANCHOR_FIRST
    # Draw before the first observation and retain the draw. A reschedule is the
    # same declared missing arm, not an outcome-dependent new schedule.
    seed = seed or os.urandom(16).hex()
    schedule = OrderSchedule.derive(campaign_seed=seed, candidate_id="serving-process",
                                    base_blocks=pairs)
    orders = [["anchor", "candidate"] if schedule.order_for(i) == ORDER_ANCHOR_FIRST
              else ["candidate", "anchor"] for i in range(pairs)]
    plan = {"instrument": MATCHED_INSTRUMENT, "estimator": MATCHED_ESTIMATOR,
            "unit": "process", "pairs": pairs, "stopping": "fixed_pairs",
            "order_algorithm": MATCHED_ORDER, "seed": seed, "orders": orders}
    if futility is not None:
        # AK-EVAL-FUT: pre-registered futility-only looks; `pairs` stays the declared max.
        from . import futility as futility_mod
        if not (isinstance(futility, dict) and futility.get("schema") == futility_mod.SCHEMA
                and futility.get("stop_on_answer") is False):
            raise RecipeError("a futility plan must be the futility-only schema")
        plan.update(stopping=futility_mod.STOPPING, futility=dict(futility))
    return plan


#: SL-4: a prompt of at least this many tokens (or 4 bytes/token of text) makes the
#: workload PREFILL-HEAVY. After a prefill-heavy arm the next arm reads low (external:
#: cc64 -15..20% after a 128k sweep), so a fixed anchor-first order biases the effect.
PREFILL_HEAVY_TOKENS = 8192
LEGACY_ORDER_ANCHOR_FIRST = "anchor_first"
LEGACY_ORDER_RANDOMIZED = "randomized"
LEGACY_ORDER_PLAN_SCHEMA = "epyc.autokernel.serving_legacy_order_plan.v1"


def _legacy_order_plan(pairs, *, seed=None):
    """The legacy instrument's seeded, counterbalanced arm order, drawn BEFORE the first
    launch and recorded in the comparison, by the same `OrderSchedule` matched uses."""
    from ..evaluator.statistics import OrderSchedule, ORDER_ANCHOR_FIRST
    seed = seed or os.urandom(16).hex()
    schedule = OrderSchedule.derive(campaign_seed=seed, candidate_id="serving-process-legacy",
                                    base_blocks=pairs)
    orders = [["anchor", "candidate"] if schedule.order_for(i) == ORDER_ANCHOR_FIRST
              else ["candidate", "anchor"] for i in range(pairs)]
    return {"schema": LEGACY_ORDER_PLAN_SCHEMA, "instrument": LEGACY_INSTRUMENT,
            "pairs": pairs, "order_algorithm": MATCHED_ORDER, "seed": seed,
            "orders": orders}


#: Largest `timings.prompt_n` a measured slot may report on a warm-KV (decode-only) round.
#: Structural, not calibrated: C8-1-LCATTN r3 saw 4 per slot; anything near the tens of
#: thousands means the "cached" prompt was re-evaluated inside the measured window.
MEASURED_PROMPT_N_MAX = 16


def warm_kv_bound(frozen_requests, longctx) -> int | None:
    """`MEASURED_PROMPT_N_MAX` when these requests claim a warm-KV measured round.

    The claim is the request itself: a prefill-heavy frozen body with `cache_prompt`
    true relies on the discarded warmup round having filled the KV. Derived, not passed,
    so the floor and the compare paths cannot disagree. A `longctx` surface has its own
    restored-slot `prompt_n` bounds and never reaches the plain HTTP round."""
    if longctx is not None or not prefill_heavy(frozen_requests):
        return None
    try:
        warm = any(json.loads(body).get("cache_prompt") is True for _id, body in frozen_requests)
    except (ValueError, AttributeError, TypeError):
        return None
    return MEASURED_PROMPT_N_MAX if warm else None


def require_decode_only(rows, bound: int | None) -> None:
    """Refuse a warm-KV round whose measured slots did not all report a small `prompt_n`."""
    if bound is None:
        return
    seen = [row.get("prompt_n") for row in rows if row.get("phase") == "measurement"]
    if not seen or any(type(n) is not int or not 0 <= n <= bound for n in seen):
        raise PrefillContaminated(
            f"measured round is not decode-only: prompt_n per slot {seen}, bound {bound}")


def prefill_heavy(frozen_requests) -> bool:
    """True when any frozen request body carries a prefill-heavy prompt."""
    for _prompt_id, body in frozen_requests or ():
        try:
            prompt = json.loads(body).get("prompt")
        except (ValueError, AttributeError, TypeError):
            continue
        if isinstance(prompt, list) and len(prompt) >= PREFILL_HEAVY_TOKENS:
            return True
        if isinstance(prompt, str) and len(prompt) >= 4 * PREFILL_HEAVY_TOKENS:
            return True
    return False


def comparison_instrument_matches(comparison, *, instrument, pairs):
    """Reuse an original observation only on its original instrument, never upgrade it."""
    if not isinstance(comparison, Mapping):
        return False
    if instrument == LEGACY_INSTRUMENT:
        return comparison.get("schema") == "epyc.autokernel.serving_ab.v1"
    if instrument != MATCHED_INSTRUMENT or type(pairs) is not int or not 1 <= pairs <= 64:
        return False
    plan = comparison.get("measurement_plan")
    return (comparison.get("schema") == "epyc.autokernel.serving_ab.v2"
            and comparison.get("pairs") == pairs and isinstance(plan, dict)
            and isinstance(plan.get("seed"), str) and len(plan["seed"]) == 32
            and all(c in "0123456789abcdef" for c in plan["seed"])
            and _plan_rebuilds(plan, pairs))


def _plan_rebuilds(plan, pairs):
    try:
        return plan == _matched_plan(pairs, seed=plan["seed"], futility=plan.get("futility"))
    except RecipeError:
        return False


def _matched_frame(recipe, resolved, frozen_requests):
    if resolved is None:
        raise RecipeError("matched serving requires the original resolved launch")
    return {"recipe_hash": recipe.recipe_hash,
            "request_digest": request_digest(recipe, frozen_requests),
            "backend": resolved.backend,
            "model": resolved.model.to_dict(),
            "drafter": None if resolved.drafter is None else resolved.drafter.to_dict(),
            "environment": {k: v for k, v in resolved.launch_env if k not in LOADER_OWNED_ENV},
            "topology_prefix": list(resolved.argv[:resolved.argv.index(resolved.executable.path)]),
            "applicability": "same_workload_source_build_treatment_only"}


def _matched_summary(anchor, candidate, pairs):
    return json.loads(_matched_summary_cached(tuple(anchor), tuple(candidate), pairs))


@lru_cache(maxsize=8)
def _matched_summary_cached(anchor, candidate, pairs):
    from .bench import bootstrap_floor
    from ..evaluator.statistics import percentile
    # Reuse the existing paired-index scalar exactly. The outer bootstrap is an
    # explicitly descriptive interval, never a replacement gate endpoint.
    scalar = bootstrap_floor(anchor, candidate, ks=(pairs,))[pairs]
    rng = random.Random(20260910)
    estimates = []
    for _ in range(256):
        indices = [rng.randrange(len(anchor)) for _ in anchor]
        estimates.append(bootstrap_floor([anchor[i] for i in indices],
            [candidate[i] for i in indices], ks=(pairs,), draws=2000)[pairs])
    return json.dumps({"floor_pct": scalar,
            "interval": {"level": 0.95, "low_pct": percentile(estimates, .025),
                         "high_pct": percentile(estimates, .975),
                         "method": "paired_outer_bootstrap.v1", "outer_draws": 256,
                         "inner_draws": 2000, "seed": 20260910,
                         "use": "descriptive_only_not_gate_endpoint"},
            "scalar_method": {"owner": "autokernel.loop.bench.bootstrap_floor",
                              "draws": 20000, "seed": 20260829,
                              "quantile": .95, "round_digits": 3}}, allow_nan=False)


def _validate_matched_floor(row, recipe, frozen_requests, pairs, *, resolved=None):
    if (row.get("schema") != "epyc.autokernel.serving_floor.v2"
            or row.get("instrument") != MATCHED_INSTRUMENT
            or row.get("estimator") != MATCHED_ESTIMATOR or row.get("unit") != "process"
            or row.get("comparison_pairs") != pairs or row.get("order_algorithm") != MATCHED_ORDER
            or row.get("recipe_hash") != recipe.recipe_hash
            or row.get("request_digest") != request_digest(recipe, frozen_requests)):
        raise ServingFloorMismatch("matched floor instrument/unit/count/workload differs")
    count = row.get("calibration_pairs")
    a, c = row.get("anchor_samples"), row.get("candidate_samples")
    if (type(count) is not int or not MATCHED_CALIBRATION_PAIRS <= count <= 256
            or not isinstance(a, list) or not isinstance(c, list) or len(a) != count or len(c) != count
            or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in a + c)
            or row.get("process_launches") != 2 * count
            or row.get("calibration_plan") != _matched_plan(count, seed=row.get("calibration_plan", {}).get("seed"))):
        raise ServingFloorMismatch("matched floor original pair membership differs")
    replay = _matched_summary(a, c, pairs)
    if (any(row.get(key) != value for key, value in replay.items())
            or row.get("content_sha256") != _digest({k: v for k, v in row.items()
                                                    if k not in {"content_sha256", "conditions"}})):
        raise ServingFloorMismatch("matched floor reducer replay or original content differs")
    interval = row.get("interval", {})
    if (interval.get("level") != .95 or interval.get("use") != "descriptive_only_not_gate_endpoint"
            or not all(type(interval.get(k)) in (int, float) and math.isfinite(interval[k])
                       for k in ("low_pct", "high_pct"))
            or not 0 <= interval["low_pct"] <= interval["high_pct"]):
        raise ServingFloorMismatch("matched floor descriptive interval differs")
    if resolved is not None and row.get("frame") != _matched_frame(recipe, resolved, frozen_requests):
        raise ServingFloorMismatch("matched floor placement/model/environment frame differs")

#: Variables the LOADER owns. A recipe may neither set nor unset these, and the refusal is
#: a hard error rather than a silent override: `LD_LIBRARY_PATH` is what pins the build's
#: OWN ggml, and three ggml generations live on this host -- a binary that inherits another
#: tree's ggml runs silently wrong and no exit code reports it. `HSA_OVERRIDE_GFX_VERSION` is
#: deliberately UNSET by the loader env for the same reason. An arm that needs either of
#: these is not an env arm; it is a different build or a different device.
LOADER_OWNED_ENV = ("LD_LIBRARY_PATH", "HSA_OVERRIDE_GFX_VERSION",
                    launch_affinity.ROCR_AFFINITY_ENV_KEY)
#: Keys the loader WRITES (GPS-PIN-3, operator D2 2026-10-22): the DSO path, and the ROCr
#: affinity knob on a pinned (`cpu_list`) launch. Both are sealed functions of build and
#: placement, so identity sites compare recipe env with these excluded.
LOADER_SET_ENV = ("LD_LIBRARY_PATH", launch_affinity.ROCR_AFFINITY_ENV_KEY)

#: `env_readback` key standing for "the recipe does not set this variable at all".
UNSET = "unset"

#: The verification-path selector for speculative decoding. NOT a tuning knob: it selects
#: which VERIFICATION PATH the server runs, so it changes both the throughput and the
#: EXACTNESS of the output. Left unset, a greedy speculative launch silently falls back to
#: the SERIAL verification path, which accepts exactly one token per target decode and can
#: therefore never exceed 1x -- measured 2026-09-23 on DeepSeek-V4.1-Flash-DSpark: 7.18 t/s
#: with a drafter under serial verification against an 11.43 t/s NO-DRAFTER control, i.e.
#: the drafter made it WORSE. That is why its absence is a refusal in the recipe layer and
#: not a default (`resolved_recipe._validate_template`).
SPEC_EXACT_ENV = "LLAMA_SPEC_EXACT"
#: Verification paths this recipe layer knows how to name. `batched-greedy-inexact` is the
#: batched path measured at 17.85 t/s median (block 2, acceptance 51.6%); it is "inexact"
#: in the sense that batched verification may differ from the serial greedy sequence.
SPEC_EXACT_MODES = ("batched-greedy-inexact",)

#: Schema of the per-launch residency block. Additive: every consumer reads it via
#: `.get()`, and a record written before R23-60 simply has no block.
RESIDENCY_SCHEMA = "epyc.autokernel.serving_residency.v1"
#: Sampled DURING the launch, over a window that encloses the request phase, and the
#: device held at least `residency.RESIDENT_FLOOR_BYTES`.
RESIDENCY_PROVEN = "proven"
#: The instrument could not be read, or the window did not cover the request phase.
#: NOT a claim that the launch ran on the CPU -- a claim that nobody knows. It is a
#: recorded fact rather than a refusal because an unreadable sysfs node is an
#: INSTRUMENT failure, and refusing every launch on one would stop the campaign on a
#: fault that says nothing about the measurement.
RESIDENCY_UNPROVEN = "unproven"
#: CPU launches neither require nor earn a GPU residency warrant.
RESIDENCY_NOT_APPLICABLE = "not_applicable"

#: Characters a recipe name may carry VERBATIM into `serving-floor.<name>.json`: safe in a
#: filename and as an unquoted shell word -- no `/`, no whitespace, no glob metacharacter,
#: no leading dot. `+` and `=` are in the set deliberately, so a `with_env` arm name
#: (`base+GGML_NOHUGEPAGE_PROCESS=1`) stays readable on disk instead of being hashed away.
_FLOOR_SAFE_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._+=@-")

#: Cap on the floor-file key, leaving room for the `serving-floor.` prefix and the `.json`
#: suffix inside the 255-byte filename limit. A name derived by `with_env` twice grows
#: without bound otherwise, and the failure would land as ENAMETOOLONG mid-campaign.
FLOOR_KEY_MAX = 120

#: Prompts fired at the server. Distinct so the slots do not share a KV prefix (a shared
#: prefix would understate the real per-request work); enough of them to cover np up to 8.
_PROMPTS = (
    "Prove by induction that the sum of the first n odd numbers is n squared, then compute n=20.",
    "Explain how a red-black tree keeps its height logarithmic, then insert 7,3,18,10,22,8,11.",
    "Derive the closed form of the Fibonacci sequence via generating functions, step by step.",
    "A train leaves A at 60 km/h and another leaves B at 90 km/h 200 km apart; when do they meet? Show work.",
    "Prove that there are infinitely many primes, then list the first ten primes above 1000.",
    "Explain the CAP theorem and give a concrete example system for each of CP, AP, and CA.",
    "Compute the eigenvalues of [[2,1],[1,2]] and explain what they mean geometrically.",
    "Describe Dijkstra's algorithm and trace it on a 6-node weighted graph you define.",
)


@dataclass(frozen=True)
class Recipe:
    """A champion's canonical serving configuration. General over spec-decode type."""
    name: str
    model: str
    device: str = "ROCm0"
    ngl: int = 99
    #: {"type": "none"} | {"type": "draft-dflash"|"draft-mtp"|"draft-dspark",
    #: "drafter": path, "ngld": int, "draft_n_max": int}
    #: `draft-dspark` is an EXTERNAL-drafter type (a second GGUF, arch deepseek41-dspark)
    #: and the server refuses it at anything but `--parallel 1`, so a dspark recipe at
    #: np>1 is refused by the recipe layer rather than silently launched -- see
    #: `resolved_recipe._validate_template`.
    spec_decode: dict = field(default_factory=lambda: {"type": "none"})
    np: int = 4
    ctx: int = 16384
    threads: int = 8
    batch: int = 2048
    ubatch: int = 2048
    ctk: str = "f16"
    ctv: str = "f16"
    fa: str = "on"
    kv_unified: bool = False
    extra_flags: tuple = ()
    #: CPU affinity for the server's host threads, e.g. "184-191". None = UNPINNED, which is
    #: what every floor calibrated to date measured, so it stays the default: setting it
    #: changes the measured condition and INVALIDATES the recipe's serving floor until that
    #: floor is re-calibrated (R23-49). Unpinned host threads are free to land on 0-95, the
    #: CPU campaign's bench region -- kernel-verified 2026-09-07, every logical CPU on this
    #: host shares a physical core with 0-95, so this pollutes their arms and our own.
    cpu_list: str | None = None
    #: workload
    n_predict: int = 256
    #: The sampling temperature the workload runs at. NO default: 0.6 matched no served role
    #: (registry defaults 0.1-0.3, :8083 direct traffic 1.0), so a recipe that does not say
    #: which regime it measures is refused at resolution (`_validate_workload`), never
    #: silently run at one. Legacy serialisations that omit it are read by `from_dict`.
    temperature: float | None = None
    top_p: float = 0.95
    top_k: int = 20
    metric: str = "aggregate_tok_s"
    #: Extra environment variables set on the server process at LAUNCH, on top of the
    #: loader env. This is what makes a launch-time knob expressible as an ARM at all:
    #: `GGML_NOHUGEPAGE_PROCESS=1` (a `prctl(PR_SET_THP_DISABLE)` shim, distinct from the
    #: already-on madvise `GGML_NOHUGEPAGE`) cannot be reached through argv, and on the CPU
    #: surface it cut between-launch variance 25.3x (sd 2.510% -> 0.481%). Default None
    #: keeps every shipped recipe launching EXACTLY as it does today: this makes the arm
    #: expressible, it does not adopt it. Setting it CHANGES THE MEASURED CONDITION and so
    #: invalidates the recipe's serving floor until that floor is re-calibrated, exactly as
    #: `cpu_list` does (R23-49).
    env: dict | None = None
    #: Declarative post-launch readback: prove the env arm TOOK EFFECT. Each entry is
    #: {"field": <'/proc/<pid>/status' field>, "expect": <value>} for an unconditional
    #: check, or {"field": ..., "env": <variable>, "expect": {<env value>: <field value>,
    #: "unset": <field value>}} for one that asserts in BOTH directions from a single
    #: declaration -- e.g.
    #:     {"field": "THP_enabled", "env": "GGML_NOHUGEPAGE_PROCESS",
    #:      "expect": {"1": "0", "unset": "1"}}
    #: reads THP_enabled=0 on the treatment arm and THP_enabled=1 on the control. An env
    #: state the declaration does not cover is a REFUSAL at construction, not a skipped
    #: check: a control arm whose readback was never declared is a control that was never
    #: checked, and a control that is secretly the treatment cannot be detected afterwards.
    env_readback: tuple = ()
    #: Environment variables explicitly REMOVED from the launched process after the
    #: inherited and loader environments are assembled.  This is deliberately separate
    #: from `env`: absence from `env` means "inherit", while presence here means "unset".
    #: A tuple keeps the declaration immutable; construction canonicalises its order so
    #: equivalent recipes have one serialized identity. Kept last to preserve the legacy
    #: positional constructor shape for every pre-existing field.
    explicit_unsets: tuple[str, ...] = ()
    #: AKX-ALL-13a: `-tb` (`--threads-batch`: the prompt-processing / batched-verify team)
    #: when it DIFFERS from `threads`. None = `-tb` follows `-t`, the historical launch; a
    #: value equal to `threads` is normalised to None, so every existing recipe keeps its
    #: serialization and hash (and its floors). Kept after `explicit_unsets` for the
    #: positional constructor. The 2026-10-20 Q38FN depth sweep: `-tb 96` lifts shallow
    #: prefill +21-29% with decode unchanged.
    threads_batch: int | None = None
    #: Explicit CPU memory policy. Absent preserves all legacy recipe identities and launches.
    #: Supported spellings match the closed canonical topology grammar.
    numa: str | None = None

    def __post_init__(self) -> None:
        if self.numa is not None:
            if not _valid_numa_policy(self.numa):
                raise RecipeError("numa must be --interleave=all|nodes or --membind=nodes")
            if self.device != "none" or self.ngl != 0 or not self.cpu_list:
                raise RecipeError("numa requires a CPU recipe with ngl=0 and cpu_list")
        for key, value in (self.env or {}).items():
            self._validate_env_key(key, "env")
            if not isinstance(value, str):
                raise RecipeError(
                    f"env {key!r}={value!r}: environment variables are strings. Quote the "
                    f"value in the recipe JSON -- coercing it here would let the record "
                    f"claim a value the process never saw.")
            if key in LOADER_OWNED_ENV:
                raise RecipeError(
                    f"recipe env may not set {key!r}: it is owned by the loader env, and "
                    f"overriding it would break the three-ggml-generations linkage "
                    f"guarantee the residency check depends on. An arm that needs a "
                    f"different {key} is a different BUILD, not an env arm.")
        if isinstance(self.explicit_unsets, str):
            raise RecipeError("explicit_unsets must be a sequence of environment keys, not a string")
        try:
            unsets = tuple(self.explicit_unsets)
        except TypeError as exc:
            raise RecipeError("explicit_unsets must be a sequence of environment keys") from exc
        for key in unsets:
            self._validate_env_key(key, "explicit_unsets")
            if key in LOADER_OWNED_ENV:
                raise RecipeError(
                    f"recipe env may not unset {key!r}: it is owned by the loader env, and "
                    f"removing it would break the loader's linkage/device guarantee. An arm "
                    f"that needs a different {key} is not an env arm.")
        if len(set(unsets)) != len(unsets):
            duplicates = sorted(key for key in set(unsets) if unsets.count(key) > 1)
            raise RecipeError(f"explicit_unsets contains duplicate keys: {duplicates}")
        unsets = tuple(sorted(unsets))
        conflict = sorted(set(self.env or {}).intersection(unsets))
        if conflict:
            raise RecipeError(
                f"recipe env keys cannot be both set and explicitly unset: {conflict}")
        object.__setattr__(self, "explicit_unsets", unsets)
        if self.threads_batch is not None:
            if isinstance(self.threads_batch, bool) or not isinstance(self.threads_batch, int) \
                    or self.threads_batch <= 0:
                raise RecipeError("threads_batch must be a positive integer or null")
            if self.threads_batch == self.threads:
                object.__setattr__(self, "threads_batch", None)
        # Resolve the readback declaration NOW, so an uncovered env state fails at
        # construction (including through `with_env`) rather than mid-measurement.
        self.readback_expectations()

    @staticmethod
    def _validate_env_key(key: object, source: str) -> None:
        """Reject keys that cannot be passed faithfully through an OS environment."""
        if not isinstance(key, str) or not key or "=" in key or "\0" in key:
            raise RecipeError(
                f"{source} key {key!r}: environment variable names must be non-empty "
                f"strings containing neither '=' nor NUL")

    @classmethod
    def load(cls, path: Path | str) -> "Recipe":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, d: Mapping) -> "Recipe":
        d = dict(d)
        d.pop("schema", None)
        # Recipes serialised before 2026-11-23 omit the key and were MEASURED at the then
        # dataclass default; reading that back faithfully keeps every legacy recipe_hash
        # (and so every floor calibrated under it) intact. New recipes must declare it.
        d.setdefault("temperature", LEGACY_UNDECLARED_TEMPERATURE)
        d["extra_flags"] = tuple(d.get("extra_flags", ()))
        if d.get("env") is not None:
            d["env"] = dict(d["env"])
        d["explicit_unsets"] = d.get("explicit_unsets") or ()
        d["env_readback"] = tuple(dict(c) for c in (d.get("env_readback") or ()))
        return cls(**d)

    def to_dict(self) -> dict:
        """Every field, in the shape `from_dict` reads back. There are no cosmetic fields:
        each one either changes what is launched or changes what the number means."""
        out = {"schema": RECIPE_SCHEMA, "name": self.name, "model": self.model,
               "device": self.device, "ngl": self.ngl,
               "spec_decode": dict(self.spec_decode), "np": self.np, "ctx": self.ctx,
               "threads": self.threads, "batch": self.batch, "ubatch": self.ubatch,
               "ctk": self.ctk, "ctv": self.ctv, "fa": self.fa,
               "kv_unified": self.kv_unified, "extra_flags": list(self.extra_flags),
               "cpu_list": self.cpu_list, "n_predict": self.n_predict,
               "temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k,
               "metric": self.metric, "env": dict(self.env or {}),
               "env_readback": [dict(c) for c in self.env_readback]}
        # Additive only when the new semantic is used: legacy recipe serialization and
        # hashes remain byte-for-byte identical, so old floors are not reinterpreted.
        if self.explicit_unsets:
            out["explicit_unsets"] = list(self.explicit_unsets)
        if self.threads_batch is not None:
            out["threads_batch"] = self.threads_batch
        if self.numa is not None:
            out["numa"] = self.numa
        return out

    @property
    def effective_threads_batch(self) -> int:
        """The `-tb` the server is launched with."""
        return self.threads if self.threads_batch is None else self.threads_batch

    @property
    def recipe_hash(self) -> str:
        """Content-addressed identity of the SERVING recipe, emitted with every serving row.

        A champion identified only by a commit hash is under-specified once a launch recipe
        is part of the artifact (R23-59): the same commit launched at a different `np`, a
        different pin, or -- now that `env` exists -- with a different launch-time knob is a
        different measurement wearing the same name. This digest is what lets a gate REFUSE
        a measurement whose recipe does not match the one the floor was calibrated under,
        instead of silently comparing two conditions.

        It covers `to_dict()`, i.e. every field including `env`, `explicit_unsets`, and
        `env_readback`. `None` and `{}` env normalise to the same digest, because "no extra
        env" is one condition. The explicit-unset field is omitted when empty to preserve
        every legacy digest.
        """
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True,
                       separators=(",", ":")).encode("utf-8")).hexdigest()

    def readback_expectations(self) -> tuple[tuple[str, str], ...]:
        """`(status field, expected value)` pairs this recipe's env must produce at launch."""
        env = self.env or {}
        out: list[tuple[str, str]] = []
        for check in self.env_readback:
            try:
                field_name, expect = check["field"], check["expect"]
            except (TypeError, KeyError) as exc:
                raise RecipeError(
                    f"env_readback entry {check!r} needs 'field' and 'expect'") from exc
            if isinstance(expect, str):
                out.append((field_name, expect))
                continue
            var = check.get("env")
            if not var:
                raise RecipeError(
                    f"env_readback for {field_name!r} maps expectations by env value but "
                    f"names no 'env' variable to read them from")
            state = env.get(var, UNSET)
            if state not in expect:
                raise RecipeError(
                    f"env_readback for {field_name!r} does not cover {var}={state!r} "
                    f"(declared: {sorted(expect)}). Declare BOTH directions or drop the "
                    f"check -- an undeclared state is an UNCHECKED arm, and a control that "
                    f"is secretly the treatment is unrecoverable after the fact.")
            out.append((field_name, str(expect[state])))
        return tuple(out)

    def server_env(self, build_dir: Path, *,
                   base: Mapping[str, str] | None = None) -> dict[str, str]:
        """The exact environment the server is launched with: inherited env, then the
        loader pin, then the recipe's own `env`, then its explicit unsets LAST.

        Precedence is explicit unset > recipe set > loader > inherited, and it is total only
        because the loader's own variables are refused to both recipe states
        (`LOADER_OWNED_ENV`) -- so the recipe can override any host variable it likes
        without ever being able to silently drop the linkage pin the residency check
        depends on.
        """
        env = dict(os.environ if base is None else base)
        env.pop("HSA_OVERRIDE_GFX_VERSION", None)
        env["LD_LIBRARY_PATH"] = str(Path(build_dir) / "bin")
        env.pop(launch_affinity.ROCR_AFFINITY_ENV_KEY, None)
        if self.cpu_list:  # layer 1: no ROCr thread is born outside the pin (GPS-PIN-3)
            env[launch_affinity.ROCR_AFFINITY_ENV_KEY] = launch_affinity.ROCR_AFFINITY_ENV_VALUE
        env.update(self.env or {})
        for key in self.explicit_unsets:
            env.pop(key, None)
        return env

    def with_env(self, *, name: str | None = None, **overrides: str | None) -> "Recipe":
        """A sibling recipe differing only in `env` -- the two arms of a paired env A/B from
        ONE recipe file, with no JSON editing. A `None` value explicitly UNSETS a variable
        after inherited env is assembled, so the control arm of an ON recipe is
        `with_env(KNOB=None)`. Setting a value replaces an unset marker, and unsetting a
        value removes any recipe override; the source recipe is never mutated.

        The name gets the override appended by default, because the serving floor FILE is
        keyed by recipe name (`serving-floor.<name>.json`) and a different env is a
        different measured condition: reusing the name would point the new arm at the old
        arm's floor file. Pass `name=` to override deliberately.

        The name is no longer the only guard, and was never a sufficient one: `load_floor`
        refuses any floor whose stamped `recipe_hash` is not this recipe's, so even a
        deliberate `name=` collision is caught at the point of use instead of being judged
        against the wrong bar. The filename is `floor_key(name)`, not the raw name -- an
        env VALUE reaches the name here and may carry `/` or whitespace.
        """
        merged = dict(self.env or {})
        unsets = set(self.explicit_unsets)
        for key, value in overrides.items():
            if value is None:
                merged.pop(key, None)
                unsets.add(key)
            else:
                merged[key] = value
                unsets.discard(key)
        if name is None:
            name = self.name + "".join(
                f"+{k}={UNSET if v is None else v}" for k, v in sorted(overrides.items()))
        return replace(self, name=name, env=merged, explicit_unsets=tuple(sorted(unsets)))

    def server_argv(self, build_dir: Path, port: int) -> list[str]:
        argv = ["taskset", "-c", self.cpu_list] if self.cpu_list else []
        if self.numa is not None:
            argv = ["numactl", self.numa, "--", *argv]
        argv += [str(Path(build_dir) / "bin" / "llama-server"),
                "-m", self.model, "-np", str(self.np), "-c", str(self.ctx),
                "-t", str(self.threads), "-tb", str(self.effective_threads_batch),
                "-b", str(self.batch), "-ub", str(self.ubatch),
                "-ctk", self.ctk, "-ctv", self.ctv, "--device", self.device,
                "-ngl", str(self.ngl), "-fa", self.fa,
                "--host", "127.0.0.1", "--port", str(port), "--metrics", "--slots"]
        sd = self.spec_decode
        if sd.get("type", "none") != "none":
            # A SELF-DRAFTING model carries its draft head inside the weights (MTP, and any
            # future variant of it), so there is no second GGUF and `-md` must NOT be passed.
            # Requiring `drafter` unconditionally made every self-drafting model inexpressible
            # as a recipe -- found 2026-09-08 trying to sweep Qwen3.6-35B-A3B-MTP. `drafter`
            # is therefore OPTIONAL, and its absence is the declaration that the model drafts
            # for itself; `ngld` is likewise only meaningful with a separate drafter.
            if sd.get("drafter"):
                argv += ["-md", sd["drafter"], "-ngld", str(sd.get("ngld", self.ngl))]
            argv += ["--spec-type", sd["type"]]
            if "draft_n_max" in sd:
                argv += ["--spec-draft-n-max", str(sd["draft_n_max"])]
        argv += ["--kv-unified" if self.kv_unified else "--no-kv-unified"]
        argv += list(self.extra_flags)
        return argv

    def describe(self) -> str:
        """One line naming every condition the number is conditional on.

        `env` is rendered even when empty (`env=none`), like `cpu=unpinned`: a record must
        never be able to claim an arm it did not run, and the reader of a serving row can
        only tell the treatment from the control by what the recipe says it launched.
        """
        sd = self.spec_decode.get("type", "none")
        pin = f" cpu={self.cpu_list}" if self.cpu_list else " cpu=unpinned"
        numa = f" numa={self.numa}" if self.numa is not None else ""
        env = self.env or {}
        env_states = ([f"{k}={v}" for k, v in sorted(env.items())]
                      + [f"{k}=<unset>" for k in self.explicit_unsets])
        envs = " env=" + ",".join(env_states) if env_states else " env=none"
        rb = self.readback_expectations()
        rbs = " readback=" + ",".join(f"{f}={v}" for f, v in rb) if rb else ""
        tb = f" tb={self.threads_batch}" if self.threads_batch is not None else ""
        return (f"{self.name} [np{self.np} {sd} {self.metric}{pin}{numa}{tb}{envs}{rbs} "
                f"#{self.recipe_hash[:12]}]")


class RecipeError(ValueError):
    """A recipe declares something that cannot be measured honestly."""


class EnvReadbackFailed(RuntimeError):
    """The launched server does not show the state its env claims to have set.

    "I set the knob" is not evidence the knob took effect. This is raised in BOTH
    directions -- a CONTROL arm that is secretly the treatment is unrecoverable after
    the fact, so verifying only that ON is on is not verification.
    """


class ServerDied(MeasurementFailed):
    """The server exited during load or measurement -- a build/config fault, not noise."""


class PrefillContaminated(ServerDied):
    """A decode-only round re-evaluated its prompt, so its rate would time prefill."""


def _stderr_tail(path, offset: int, limit: int = 4000) -> str:
    """Last `limit` chars of what this launch appended to the stderr log; "" if none."""
    if not path:
        return ""
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read()
    except OSError:
        return ""
    return data.decode("utf-8", "replace")[-limit:].strip()


@contextlib.contextmanager
def _calibration_stderr_log():
    """Enable AK_SERVING_STDERR_LOG for a calibration unless the caller already set it.

    The tail of a failing launch rides in the ServerDied record, so the scratch file is
    removed afterwards; a caller-provided log is left alone and kept.
    """
    if os.environ.get("AK_SERVING_STDERR_LOG"):
        yield
        return
    fd, scratch = tempfile.mkstemp(prefix="ak-serving-stderr-", suffix=".log")
    os.close(fd)
    os.environ["AK_SERVING_STDERR_LOG"] = scratch
    try:
        yield
    finally:
        os.environ.pop("AK_SERVING_STDERR_LOG", None)
        try:
            os.unlink(scratch)
        except OSError:
            pass


class ServingNotResident(RuntimeError):
    """The launch was SAMPLED, over a window covering the request phase, and the device
    never held the model. The measurement did not happen on the GPU.

    Deliberately NOT the same failure as an unreadable instrument. This is a positive
    observation of absence over a window that DID overlap the phenomenon, so it is a
    refusal for the same reason `EnvReadbackFailed` is one: a CPU-resident arm silently
    filed as a GPU number is unrecoverable after the fact -- no later reader can tell,
    and no re-analysis can rescue it. Distinct class and distinct message, because
    "the knob did not take effect" and "this did not run on the device" are different
    defects with different fixes.
    """


class ServingFloorMismatch(RuntimeError):
    """The floor on disk was calibrated under a DIFFERENT recipe than the one running.

    A floor is a property of the measured CONDITION, not of the recipe's NAME. The store
    keys it by name (`serving-floor.<name>.json`) and nothing used to check that the file
    was produced by the recipe now being gated -- so any recipe edit silently reused the
    old floor and the gate judged one condition against another's bar. R23-49 is the
    standing proof: pinning `cpu_list` to 184-191 voided the unpinned floor, and only a
    human noticing forced the recalibration. An `env` arm makes this sharper still: its
    entire purpose is to change DISPERSION, which is to change the floor itself.
    """


class FloorUnitMismatch(ServingFloorMismatch):
    """The floor's UNIT is absent, unknown, or not the effect's unit (R23-55).

    A subclass so every caller that already refuses on `ServingFloorMismatch` refuses on
    this too -- an effect judged against a floor of another unit is not a weaker verdict,
    it is a verdict about a different question (0.501% arm vs 2.793% process, ~13x, and a
    1200-fold sizing error on the one occasion it was worked through end to end).
    """


class HostDegradedDuringCalibration(RecipeError):
    """A matched floor calibration carries too many robust per-pair outliers, even after
    bounded re-measurement, to file as this host's ordinary noise.

    Origin: one 5.5-minute degraded block during a 24-pair A/A inflated Q38FN's matched
    floor from ~0.65% to 6.528% -- `calibrate_floor` had no trimming and no degraded-host
    guard, and the contaminated number then carried forward epoch to epoch via
    `_carry_forward_floor` (DS41-C69) because zero contradicting anchor-guard A/A rows
    reads as "no contradiction" (DS41-C87). Threat model is honest-but-fallible, not
    adversarial, so the remedy is RE-MEASURE, never silently dropping data to shrink the
    floor: a flagged pair gets one bounded re-measurement, and only a host that is STILL
    degraded after that refuses outright.
    """


def unit_refusal(floor_unit: str | None, effect_unit: str | None, *,
                 path: object = None, what: str = "floor") -> str:
    """The refusal text, in one place so every gate says the same thing.

    Names BOTH units (or the missing one) and the file, because "units differ" without the
    two names is a message nobody can act on.
    """
    where = "" if path is None else f" {path}"
    if floor_unit is None:
        return (f"{what}{where} carries no admissible `unit`: it is a legacy record "
                f"written before R23-55, so NOTHING says whether its dispersion was "
                f"measured within one server session (`arm`, INF-70 sd 0.501%) or across "
                f"process launches (`process`, sd 2.793% -- ~13x coarser). REFUSING to "
                f"gate an effect measured in unit {effect_unit!r} against it: on the one "
                f"occasion this was worked through, the arm-unit reading under-sized the "
                f"experiment 1200-fold. Fix: recalibrate this floor "
                f"(serving.calibrate_floor + serving.write_floor(..., unit=...)); the "
                f"legacy file is left exactly as it is.")
    if effect_unit is None:
        return (f"effect declares no measurement `unit`, so it cannot be judged against "
                f"{what}{where} (unit {floor_unit!r}). Pass the unit the effect was "
                f"actually measured in, one of {FLOOR_UNITS}; guessing is what R23-55 "
                f"exists to stop.")
    return (f"UNIT MISMATCH: effect measured in unit {effect_unit!r}, {what}{where} "
            f"calibrated in unit {floor_unit!r}. A floor is a dispersion over what was "
            f"RESAMPLED between readings, so these are bars on different questions "
            f"(INF-70 RETEST-1: arm sd 0.501% vs process-launch sd 2.793%, ~13x coarser). "
            f"REFUSING rather than warning or rescaling: recalibrate a "
            f"{effect_unit}-unit floor for this condition.")


def check_unit(floor_unit: str | None, effect_unit: str | None, *,
               path: object = None, what: str = "floor") -> str:
    """Admit a floor as the bar for an effect, or raise. Returns the agreed unit."""
    if (floor_unit not in FLOOR_UNITS or effect_unit not in FLOOR_UNITS
            or floor_unit != effect_unit):
        raise FloorUnitMismatch(unit_refusal(
            floor_unit if floor_unit in FLOOR_UNITS else None,
            effect_unit if effect_unit in FLOOR_UNITS else None,
            path=path, what=what))
    return floor_unit


def _status_fields(text: str) -> dict[str, str]:
    """`/proc/<pid>/status` as a mapping. `THP_enabled:\t1` -> {"THP_enabled": "1"}."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            out[key.strip()] = value.strip()
    return out


def verify_env_readback(recipe: Recipe, pid: int, *,
                        status_text: str | None = None,
                        expectations: Sequence[tuple[str, str]] | None = None
                        ) -> dict[str, str | None]:
    """Prove the recipe's env arm took effect on the LAUNCHED process, or refuse.

    Fail-closed in both directions and in every failure mode: a mismatch raises, a field the
    kernel does not expose raises, and an unreadable `/proc` raises. It aborts rather than
    warns because the failure this guards is a mislabelled CONTROL arm -- if the control
    silently ran as the treatment, the A/B measured nothing and nothing downstream can tell.

    `pid` is `Popen.pid`, which is the SERVER even under `taskset`: taskset `exec`s the
    binary in place rather than forking, and `PR_SET_THP_DISABLE` survives `exec`.
    """
    expectations = (recipe.readback_expectations() if expectations is None
                    else tuple(expectations))
    if not expectations:
        return {}
    if status_text is None:
        try:
            status_text = Path(f"/proc/{pid}/status").read_text()
        except OSError as exc:
            raise EnvReadbackFailed(
                f"{recipe.describe()}: cannot read /proc/{pid}/status ({exc}), so the env "
                f"arm is unverified -- refusing the measurement.") from exc
    fields = _status_fields(status_text)
    observed: dict[str, str | None] = {}
    for field_name, expect in expectations:
        got = fields.get(field_name)
        observed[field_name] = got
        if got != expect:
            raise EnvReadbackFailed(
                f"{recipe.describe()}: /proc/{pid}/status {field_name}={got!r}, but this "
                f"recipe's env requires {expect!r}. Setting the variable is not evidence it "
                f"took effect -- refusing the measurement.")
    return observed


def _environ_fields(blob: str) -> dict[str, str]:
    """`/proc/<pid>/environ` (NUL-separated `K=V`) as a mapping."""
    out: dict[str, str] = {}
    for entry in blob.split("\0"):
        key, sep, value = entry.partition("=")
        if sep and key:
            out[key] = value
    return out


def verify_process_environ(recipe: Recipe, pid: int, *,
                           expectations: Sequence[tuple[str, str]],
                           environ_text: str | None = None) -> dict[str, str | None]:
    """Prove the LAUNCHED process carries the environment this recipe claims, or refuse.

    This is the witness for a measurement-relevant variable that has no `/proc/<pid>/status`
    field -- `LLAMA_SPEC_EXACT` is the case that forced it. `expectations` are
    `("environ:<KEY>", <value> | UNSET)` pairs, exactly as
    `resolved_recipe._witness_reports` derives them from the resolved launch, so nothing is
    hand-declared twice.

    WHAT THIS RECORDS, precisely: that the variable was DELIVERED to the process at exec
    with that value (or was absent). It does not record that the server READ it. The
    complementary half -- that the knob is compiled into the executing artifact at all -- is
    the `strings <binary> | grep <KNOB>` check, which lives with the build provenance and is
    not duplicated here. Fail-closed in both directions, like `verify_env_readback`.
    """
    expectations = tuple(expectations)
    if not expectations:
        return {}
    if environ_text is None:
        try:
            environ_text = Path(f"/proc/{pid}/environ").read_text()
        except OSError as exc:
            raise EnvReadbackFailed(
                f"{recipe.describe()}: cannot read /proc/{pid}/environ ({exc}), so the "
                f"launch environment is unwitnessed -- refusing the measurement.") from exc
    fields = _environ_fields(environ_text)
    observed: dict[str, str | None] = {}
    for field_name, expect in expectations:
        key = field_name.partition("environ:")[2] or field_name
        got = fields.get(key)
        observed[field_name] = got
        want = None if expect == UNSET else expect
        if got != want:
            raise EnvReadbackFailed(
                f"{recipe.describe()}: /proc/{pid}/environ {key}={got!r}, but this recipe's "
                f"launch requires {want!r}. Declaring the variable is not evidence the "
                f"process received it -- refusing the measurement.")
    return observed



# ---------------------------------------------------------------------------
# GPU residency for the SERVING path (R23-60).
#
# The bench path has proven residency per invocation since the rebuild; this path did
# not, so every serving number taken before 2026-09-08 -- the 4.581% floor and the gate
# reading included -- is un-PROVEN as GPU-resident. That is a missing proof, not a
# suspected defect, and it cannot be retro-fitted: a residency tuple invented on read
# claims warrant the original run never captured.
#
# One mechanism, shared with bench: `residency.Sampler`, `residency.RESIDENT_FLOOR_BYTES`.
# No second threshold is defined here.
# ---------------------------------------------------------------------------

def argv_binary(argv: Sequence[str]) -> str:
    """The server executable inside a (possibly topology-prefixed) launch argv."""
    for token in argv:
        if Path(str(token)).name == "llama-server":
            return str(token)
    return str(argv[0])


def covers_request_phase(record: Mapping) -> bool:
    """Did the sampling window actually ENCLOSE the phase it claims to be evidence about?

    Containment, which is strictly stronger than overlap -- the launch controls both
    clocks, so anything less is a bug rather than a limitation. This is the predicate a
    READER applies to the recorded timestamps: a measurement whose window does not
    overlap the phenomenon is not evidence of its absence, which is exactly why a
    post-hoc 0% VRAM reading is the NORMAL result on a finished llama-bench and proves
    nothing. Missing timestamps are False: an unknown window is not a covering one.
    """
    window_start, window_end = record.get("window_start"), record.get("window_end")
    request_start, request_end = record.get("request_start"), record.get("request_end")
    if None in (window_start, window_end, request_start, request_end):
        return False
    return window_start <= request_start and request_end <= window_end


def _residency_record(sampler, *, window_start: float, window_end: float,
                      request_start: float | None,
                      request_end: float | None, backend: str = "gpu") -> dict:
    """One launch's residency evidence: what bench records, plus the window it covers.

    `status` is three-valued in effect: `proven`, `unproven`, or -- when the window DID
    cover the request phase and the device was empty throughout -- a refusal raised by
    `_refuse_if_not_resident`, which never reaches a record a reader could mistake for a
    result.
    """
    proof = dict(sampler.proof)
    sampled = bool(proof.get("samples")) and bool(proof.get("vram_reads"))
    record = {"schema": RESIDENCY_SCHEMA, "backend": backend, **proof,
              # Distinguishes an unreadable instrument from a device read as empty.
              "sampled": sampled,
              "resident_floor_bytes": residency.RESIDENT_FLOOR_BYTES,
              "window_start": window_start, "window_end": window_end,
              "window_s": round(window_end - window_start, 3),
              "request_start": request_start, "request_end": request_end}
    record["covers_request_phase"] = covers_request_phase(record)
    trace = getattr(sampler, "clock_trace", None)
    if trace is not None:
        record["clock_trace"] = trace
        record["clock_phase_markers"] = {"window_start": window_start,
                                         "request_start": request_start,
                                         "request_end": request_end, "window_end": window_end}
    record["status"] = (RESIDENCY_NOT_APPLICABLE if backend == "cpu" else
                        RESIDENCY_PROVEN
                        if sampled and record["covers_request_phase"] and proof.get("resident")
                        else RESIDENCY_UNPROVEN)
    record["gpu_residency"] = record["status"]
    if backend == "cpu":
        # These need a CPU lifecycle sampler; absence is never a clean observation.
        record["cpu_placement"] = "unproven"
        record["contention"] = "unproven"
    return record


def _refuse_if_not_resident(recipe: Recipe, record: Mapping, *, backend: str = "gpu") -> None:
    """Abort a launch MEASURED non-resident. Record, but do not abort, an unsampled one.

    The asymmetry is the same one `verify_env_readback` enforces, and it is not a
    preference: a launch whose window covered the request phase and read an empty device
    is positive evidence that the number is not a GPU number, and a CPU-resident arm
    filed as GPU is unrecoverable. A launch nobody could sample is an instrument fault --
    it carries `unproven` and travels with the number, so a reader can refuse it later
    with the whole record in hand.
    """
    proof = record.get("hip_proof") or {}
    if backend == "gpu" and proof.get("status") == hip_launch_proof.REFUTED:
        raise ServingNotResident(
            f"{recipe.describe()}: HIP LAUNCH REFUTED -- legs {proof.get('legs')}; "
            f"linkage {str((proof.get('linkage') or {}).get('tail', ''))[-160:]!r}; "
            f"foreign ggml {(proof.get('maps') or {}).get('foreign')}. This launch did not "
            f"run this build on the device -- refusing to file its number as a GPU result.")
    if record.get("status") == RESIDENCY_PROVEN:
        return
    if (record.get("status") == RESIDENCY_NOT_APPLICABLE and backend == "cpu"
            and recipe.ngl == 0 and recipe.device == "none"):
        return
    if not (record.get("sampled") and record.get("covers_request_phase")):
        return
    raise ServingNotResident(
        f"{recipe.describe()}: GPU RESIDENCY REFUTED -- peak VRAM "
        f"{record.get('peak_vram_bytes')} B (median {record.get('median_vram_bytes')} B) "
        f"over {record.get('samples')} samples spanning the request phase "
        f"[{record.get('request_start')}, {record.get('request_end')}], below the "
        f"{residency.RESIDENT_FLOOR_BYTES} B resident floor. This launch did not execute "
        f"on the device -- refusing to return a serving number that would be filed as a "
        f"GPU result.")


def _residency_fold(records: Sequence[Mapping]) -> dict:
    """Aggregate per-launch evidence for a row, in the shape `bench.compare` folds it.

    `status` is `proven` only when EVERY launch in the row is proven: a row is a claim
    about all of its launches, and one unproven launch makes the row's provenance
    unproven no matter how the rest sampled.
    """
    rows = [dict(record) for record in records]
    cpu_only = bool(rows) and all(row.get("backend") == "cpu" for row in rows)
    fold = {"schema": RESIDENCY_SCHEMA,
            "backend": "cpu" if cpu_only else "gpu",
            "status": RESIDENCY_NOT_APPLICABLE if cpu_only else (
                RESIDENCY_UNPROVEN if not rows else (
                RESIDENCY_PROVEN
                if all(r.get("status") == RESIDENCY_PROVEN for r in rows)
                else RESIDENCY_UNPROVEN)),
            "invocations": len(rows),
            "resident": sum(1 for r in rows if r.get("resident")),
            "proven": sum(1 for r in rows if r.get("status") == RESIDENCY_PROVEN),
            "resident_floor_bytes": residency.RESIDENT_FLOOR_BYTES}
    fold["gpu_residency"] = fold["status"]
    if not cpu_only:
        hip = hip_launch_proof.fold_launches(rows)   # AKX-ALL-14: the row carries the proof
        if hip is not None:
            fold["hip_proof"] = hip
    if cpu_only:
        fold["cpu_placement"] = "unproven"
        fold["contention"] = "unproven"
    if not rows:
        return fold
    fold.update({
        "peak_vram_bytes": max((r.get("peak_vram_bytes") or 0) for r in rows),
        "median_vram_bytes": int(statistics.median(
            [(r.get("median_vram_bytes") or 0) for r in rows])),
        "peak_kfd_processes": max((r.get("peak_kfd_processes") or 0) for r in rows),
        "sclk_min_mhz": min((r.get("sclk_min_mhz") or 0) for r in rows),
        "sclk_max_mhz": max((r.get("sclk_max_mhz") or 0) for r in rows),
        "clock_stable": all(r.get("clock_stable") for r in rows),
        "samples": sum((r.get("samples") or 0) for r in rows),
        "covers_request_phase": all(r.get("covers_request_phase") for r in rows),
        "window_start": min((r.get("window_start") or 0.0) for r in rows),
        "window_end": max((r.get("window_end") or 0.0) for r in rows)})
    return fold


def _measure_once(recipe: Recipe, build_dir: Path, port: int,
                  boot_timeout_s: int = 360, *,
                  evidence: list | None = None,
                  resolved_recipe: "ResolvedRecipe | None" = None,
                  frozen_requests: Sequence[tuple[str, bytes]] | None = None,
                  observation: list | None = None,
                  observation_session: lifecycle_observation.ObservationSession | None = None,
                  response_capture: server_response.ServerResponseCapture | None = None,
                  cpu_profile_capture=None, longctx=None,
                  target_sample_steps: list | None = None
                  ) -> float:
    """Launch the server under `recipe`, fire `np` concurrent requests, return aggregate
    tok/s. The server is always stopped, even on error.

    GPU residency is sampled ACROSS THE WHOLE LAUNCH -- the sampler starts before
    `Popen` and stops after teardown, so the window encloses both the model load and the
    request phase, and the record carries both pairs of timestamps so a reader can
    confirm the overlap instead of taking it on trust. "I invoked the HIP build" is not
    evidence of a HIP run and `ldd` cannot supply one: llama.cpp dlopens
    `libggml-hip.so`, so the executable shows no HIP linkage either way.

    `evidence`, when given, receives this launch's residency record -- appended in a
    `finally`, so a failed launch still leaves its window on the record rather than
    vanishing. Passing a sink is OPTIONAL and the residency REFUSAL is not: a launch
    measured non-resident raises `ServingNotResident` whether or not anyone asked for
    the record.

    `target_sample_steps`, when given, receives this launch's `aggregate_target_sample_steps_s_est`
    (SL-2, reporting only); it never changes the returned tok/s.

    `longctx` (`longctx.SurfaceLaunch`, opt-in targets only) replaces the per-slot
    request with the long-context protocol: restore the saved slot, then request A
    (prefill at depth) in the warmup round and request B (decode at depth) in the
    measured round. Launch, readback, residency and teardown are unchanged.
    """
    request_rows: list[dict] = []
    process_pid: int | None = None
    teardown = "not_started"
    failure: str | None = None
    observer_finish_ok = observation_session is None
    cpu_observer = None
    cpu_observer_error = None
    cpu_invalidity = []
    response_reference = None
    serving_exception: Exception | None = None
    if cpu_profile_capture is not None:
        from .cpu_profile import CpuProfileCapture
        if (type(cpu_profile_capture) is not CpuProfileCapture or resolved_recipe is None
                or resolved_recipe.backend != "cpu" or frozen_requests is None):
            raise RecipeError("CPU profiling requires concrete capture and frozen CPU launch")
        cpu_profile_capture.validate_launch(resolved_recipe, frozen_requests)
    if response_capture is not None and type(response_capture) is not server_response.ServerResponseCapture:
        raise RecipeError("response capture must be the concrete native server recorder")
    if response_capture is not None and (resolved_recipe is None or frozen_requests is None):
        raise RecipeError("server response capture requires the frozen resolved launch")
    if response_capture is not None:
        response_capture.validate_launch(resolved_recipe, frozen_requests)
    if longctx is not None and (resolved_recipe is None or frozen_requests is None):
        raise RecipeError("long-context launch requires the frozen resolved launch")

    def observe(method: str, *args) -> bool:
        if cpu_observer is not None:
            try:
                getattr(cpu_observer, method)(*args)
            except Exception as exc:
                # Factual telemetry cannot alter serving or owned teardown.
                try:
                    cpu_observer.note_hook_failure(method, exc)
                except Exception:
                    pass
        if observation_session is None:
            return True
        try:
            getattr(observation_session, method)(*args)
            return True
        except Exception as exc:
            # The session retains its own diagnostic whenever it can. Observation is
            # auxiliary: it must never skip owned teardown or replace a serving error.
            try:
                observation_session.note_hook_failure(method, exc)
            except Exception:
                pass
            return False
    if frozen_requests is not None:
        if len(frozen_requests) != recipe.np:
            raise RecipeError("frozen request count must equal recipe.np")
        for prompt_id, body in frozen_requests:
            if not isinstance(prompt_id, str) or not prompt_id.strip() \
                    or not isinstance(body, bytes) or not body:
                raise RecipeError("frozen requests need non-empty prompt IDs and body bytes")
        if len({item[0] for item in frozen_requests}) != len(frozen_requests):
            raise RecipeError("frozen request prompt IDs must be unique within a launch")
    backend = "cpu" if recipe.device == "none" and recipe.ngl == 0 else "gpu"
    if resolved_recipe is not None:
        # Refuse unsupported capabilities or moved inputs before sampler/Popen.
        resolved_recipe.validate_launch(recipe, build_dir, port)
        argv = list(resolved_recipe.argv)
        launch_env = dict(resolved_recipe.launch_env)
        backend = resolved_recipe.backend
    else:
        argv = recipe.server_argv(build_dir, port)
        launch_env = recipe.server_env(build_dir)
    if (backend == "cpu" and resolved_recipe is not None
            and observation_session is None and cpu_profile_capture is None):
        # Native observed/profile paths already own their collectors. The legacy
        # CPU path needs raw facts, not a fabricated sealed native context.
        try:
            cpu_observer = residency.CpuLifecycleSampler()
        except Exception as exc:
            cpu_observer_error = f"{type(exc).__name__}: {exc}"[:256]
    observe("start", "setup")
    # DS41-C84: before this CPU launch, end what is provably this campaign's orphan
    # (a dead run's or a closed call's process, or one inside the campaign scratch);
    # DURING it, a campaign process that is not this loop's own and burns CPU in two
    # consecutive intervals is an observed contradiction -- the launch is refused
    # (MeasurementInvalid), never silently contaminated. No-op without an installed
    # campaign guard (run.py installs one).
    guard_watch = None
    guard_conditions: list[dict] = []
    if backend == "cpu":
        try:
            guard_watch = procguard.measurement_watch(f"serving:{recipe.name}")
        except Exception:
            guard_watch = None
    sampler = None
    # Kernel-coverage capture (kernel_coverage.py): when the loop enabled it, this
    # launch's stderr goes to a file that is compacted to kernel-path markers at
    # teardown. Off (None -> /dev/null, as before) for every other caller.
    coverage_sink = None
    window_start = time.time()
    request_start: float | None = None
    request_end: float | None = None
    hip_maps = None
    affinity_pin = None
    srv = None
    stderr_log = None
    stderr_offset = 0
    try:
        if cpu_profile_capture is None:
            sampler = residency.Sampler()
        else:
            from .cpu_profile import CpuOnlySampler
            sampler = CpuOnlySampler()
        with sampler:
            observe("phase", "load")
            coverage_sink = kernel_coverage.open_launch_sink(recipe, build_dir)
            require_free_port(port)
            # DS41-W8d: DS41-class launches need RAM admission BEFORE Popen. Pre-launch
            # check only: argv/env and every recipe identity are untouched.
            ram_admit.guard_launch(argv)
            # Diagnostic only: AK_SERVING_STDERR_LOG keeps the server's stderr for a row
            # chasing a server-side failure. Unset, this launch is unchanged.
            stderr_log = os.environ.get("AK_SERVING_STDERR_LOG")
            stderr_file = open(stderr_log, "ab") if stderr_log and coverage_sink is None else None
            if stderr_file is not None:
                stderr_offset = os.path.getsize(stderr_log)
            else:
                stderr_log = None
            try:
                srv = subprocess.Popen(argv, stdout=subprocess.DEVNULL,
                                       stderr=(stderr_file if stderr_file is not None
                                               else subprocess.DEVNULL if coverage_sink is None
                                               else coverage_sink.handle),
                                       env=launch_env)
            finally:
                if stderr_file is not None:
                    stderr_file.close()
            process_pid = srv.pid
            # G1 round-2 F6: the expiry watcher stops exactly this launch at expected_end.
            residency.OWN_LAUNCHES.register(srv)
            # G6: own-PID KFD VRAM (a HIP-proof leg) on GPU launches only; a CPU
            # residency record is unchanged.
            if backend == "gpu" and callable(getattr(sampler, "watch_pid", None)):
                sampler.watch_pid(srv.pid)
            # G1 constraint (e): in-run abort at the 62 GiB capacity ceiling -- the
            # sampler terminates THIS launch (srv) the first time its own KFD VRAM
            # passes the ceiling; the breach is raised below as VramCeilingExceeded.
            if backend == "gpu" and callable(getattr(sampler, "abort_above", None)):
                from .surface_validation import GPU_CAPACITY_CEILING_BYTES
                sampler.abort_above(GPU_CAPACITY_CEILING_BYTES,
                                    lambda: residency.terminate_own_process(srv))
            observe("attach_target", srv.pid)
            # Placement is an overlapping launcher marker inside the load window;
            # load itself remains open until the health marker below.
            observe("phase", "placement")
            try:
                port_owner = ServerPortOwner(srv, port)
                if cpu_profile_capture is not None:
                    cpu_profile_capture.attach_target(srv.pid)
                for _ in range(boot_timeout_s // 2):
                    if srv.poll() is not None:
                        raise ServerDied(f"server exited {srv.returncode} during load ({recipe.describe()})")
                    if not port_owner.listener_ready():
                        time.sleep(2)
                        continue
                    try:
                        health = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                        if callable(getattr(health, "close", None)):
                            health.close()
                        break
                    except urllib.error.HTTPError as exc:
                        exc.close()
                        time.sleep(2)
                    except Exception:
                        time.sleep(2)
                else:
                    raise ServerDied("server not healthy within boot timeout")
                port_owner.require_listener()
                observe("phase", "health")
                # The env arm is verified on the LIVE process, before a single token is measured.
                if resolved_recipe is None:
                    verify_env_readback(recipe, srv.pid)
                else:
                    verify_env_readback(
                        recipe, srv.pid,
                        expectations=resolved_recipe.readback_expectations)
                if backend == "gpu":
                    hip_maps = hip_launch_proof.mapped_ggml(srv.pid, Path(build_dir) / "bin")
                # Every task of OUR server inside the recipe's cpu_list before a token is
                # measured (2026-10-22): re-pin stragglers, refuse the launch if one escapes.
                # Layer 2. Layer 1 (the ROCr env knob) is set by `Recipe.server_env` on a
                # pinned launch (GPS-PIN-3, threaded through the identity sites via
                # `LOADER_SET_ENV`). Operator 2026-10-22, STACKCHG-GPUPIN-20261022: D1 =
                # REFUSE on a stray thread (the raise below; no warn mode). `affinity.escapes_end` records
                # whether a thread created after this pin (e.g. a later ROCr thread) escaped.
                if recipe.cpu_list:
                    pin = launch_affinity.pin_own_child(srv.pid, recipe.cpu_list)
                    affinity_pin = None if pin is None else pin.as_dict()
                    if pin is not None and not pin.ok:
                        raise ServerDied(
                            f"tasks escape cpu_list {recipe.cpu_list} after re-pin: "
                            f"{pin.escapes_after or 'no tasks readable'} ({recipe.describe()})")

                sched_log = (loadgen_selfcheck.SchedulingLog()
                             if loadgen_selfcheck.enabled() else None)
                round_release = [0.0]

                def one(i: int, phase: str) -> tuple:
                    # Ownership checks bracket the original request timers.
                    port_owner.require_listener()
                    if longctx is not None:
                        result = longctx.serve(port, i, phase, frozen_requests[i], capture=(
                            response_capture is not None or cpu_profile_capture is not None))
                        port_owner.require_listener()
                        return (*result, {"status": "unavailable",
                                          "reason": "long-context protocol reports no draft counters"})
                    if frozen_requests is None:
                        prompt_id = f"legacy-slot-{i}"
                        body = json.dumps({"prompt": _PROMPTS[i % len(_PROMPTS)],
                                           "n_predict": recipe.n_predict,
                                           "temperature": recipe.temperature,
                                           "top_p": recipe.top_p, "top_k": recipe.top_k,
                                           "cache_prompt": False}).encode()
                    else:
                        prompt_id, body = frozen_requests[i]
                    record = {"phase": phase, "slot_index": i, "prompt_id": prompt_id,
                              "request_sha256": hashlib.sha256(body).hexdigest(),
                              "predicted_n": None, "predicted_per_second": None,
                              "prompt_n": None, "terminal": False, "error": None}
                    response_bytes = None
                    started_monotonic = time.monotonic()
                    if sched_log is not None:   # AKR-SG-1; off by default, no effect then
                        sched_log.record(round_release[0], started_monotonic)
                    ended_monotonic = started_monotonic
                    result = (0, 0.0, False)
                    target_steps = {"status": "unavailable", "reason": "request failed"}
                    try:
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/completion", data=body,
                            headers={"Content-Type": "application/json"})
                        http_error = None
                        try:
                            opened = urllib.request.urlopen(req, timeout=600)
                        except urllib.error.HTTPError as exc:
                            if response_capture is None and cpu_profile_capture is None:
                                try:  # the server's stderr is discarded; its error body is the only reason left
                                    detail = exc.read(240).decode("utf-8", "replace")
                                except Exception:
                                    detail = ""
                                if detail:
                                    exc.msg = f"{exc.msg}: {detail}"
                                exc.close()
                                raise
                            opened, http_error = exc, exc
                        try:
                            if response_capture is None and cpu_profile_capture is None:
                                response_bytes = opened.read()
                            else:
                                response_bytes = opened.read(server_response.MAX_RESPONSE_BYTES + 1)
                                if len(response_bytes) > server_response.MAX_RESPONSE_BYTES:
                                    response_bytes = None
                                    raise ValueError("server response exceeds raw capture byte budget")
                        finally:
                            if callable(getattr(opened, "close", None)):
                                opened.close()
                        ended_monotonic = time.monotonic()
                        port_owner.require_listener()
                        if http_error is not None:
                            raise http_error
                        response = json.loads(response_bytes)
                        timings = response.get("timings", {})
                        # per-request decode rate, NOT wall-clock: each slot reports its own
                        # predicted_n / predicted_ms; the aggregate remains the sum of rates.
                        if frozen_requests is not None:
                            if not isinstance(timings, Mapping):
                                raise ValueError("response timings must be an object")
                            tokens = timings.get("predicted_n")
                            rate = timings.get("predicted_per_second")
                            if isinstance(tokens, bool) or not isinstance(tokens, int) \
                                    or tokens < 0:
                                raise ValueError("predicted_n must be a non-negative integer")
                            if isinstance(rate, bool) or not isinstance(rate, (int, float)) \
                                    or not math.isfinite(float(rate)) or rate < 0:
                                raise ValueError(
                                    "predicted_per_second must be a finite non-negative number")
                            rate = float(rate)
                        else:
                            tokens = int(timings.get("predicted_n", 0))
                            rate = float(timings.get("predicted_per_second", 0.0))
                        terminal = response.get("stop") is True
                        record.update(predicted_n=tokens, predicted_per_second=rate,
                                      prompt_n=timings.get("prompt_n"), terminal=terminal)
                        result = (tokens, rate, terminal)
                        target_steps = _target_steps_slot(timings)
                    except Exception as exc:
                        ended_monotonic = time.monotonic()
                        record["error"] = f"{type(exc).__name__}: {exc}"
                    captured = None if response_capture is None and cpu_profile_capture is None else server_response.RawServerResponse(
                        phase, i, prompt_id, body, response_bytes, started_monotonic,
                        ended_monotonic, record["error"])
                    return (*result, record, captured, target_steps)

                # The request phase proper starts HERE, warmup included: the
                # residency window must overlap the work, not merely the boot.
                request_start = time.time()
                request_started_monotonic = time.monotonic()
                # Warmup: one full np-wide round discarded, so cold-cache/clock-ramp does not
                # land in the measured sample (the first calibration run read high, then settled).
                observe("phase", "warmup")
                if cpu_profile_capture is not None:
                    cpu_profile_capture.begin_round("warmup")
                with cf.ThreadPoolExecutor(recipe.np) as ex:
                    warmup_rows = list(ex.map(lambda i: one(i, "warmup"), range(recipe.np)))
                if cpu_profile_capture is not None:
                    cpu_profile_capture.end_round("warmup")
                observe("phase", "measurement")
                if cpu_profile_capture is not None:
                    cpu_profile_capture.begin_round("measurement")
                if sched_log is not None:
                    sched_log.rows.clear()      # judge the measured round only
                with cf.ThreadPoolExecutor(recipe.np) as ex:
                    round_release[0] = time.monotonic()
                    rows = list(ex.map(lambda i: one(i, "measurement"), range(recipe.np)))
                    measured_wall_s = time.monotonic() - round_release[0]
                if cpu_profile_capture is not None:
                    cpu_profile_capture.end_round("measurement")
                    cpu_profile_capture.retain_responses(tuple(row[4] for row in warmup_rows + rows))
                observe("checkpoint", "measurement_end")
                request_end = time.time()
                request_ended_monotonic = time.monotonic()
                # Post-warm-up re-check (read-only): threads born at the first request or the
                # draft load must still be inside cpu_list. Recorded, not enforced, here.
                if affinity_pin is not None:
                    try:
                        affinity_pin["escapes_end"] = launch_affinity.escapes(
                            srv.pid, recipe.cpu_list)
                    except Exception as exc:  # telemetry never alters serving
                        affinity_pin["escapes_end_error"] = f"{type(exc).__name__}: {exc}"[:256]
                request_rows = [row[3] for row in warmup_rows + rows]
                if response_capture is not None:
                    # Persistence is outside both timed rounds and still inside the
                    # existing owned lifecycle, before its finally-driven teardown.
                    response_reference = response_capture.seal(
                        tuple(row[4] for row in warmup_rows + rows), process_pid=srv.pid,
                        request_started_monotonic_s=request_started_monotonic,
                        request_ended_monotonic_s=request_ended_monotonic)
                if sched_log is not None:
                    sched_log.require_valid(requested_n=recipe.np)
                toks = [row[0] for row in rows]
                if any(row[3]["error"] for row in warmup_rows + rows):
                    slot_errors = []
                    for row in warmup_rows + rows:
                        text = str(row[3]["error"] or "")[:300]
                        if text and text not in slot_errors:
                            slot_errors.append(text)
                    raise ServerDied("one or more serving slots failed; see collected observation"
                                     + (": " + " | ".join(slot_errors[:3]) if slot_errors else ""))
                if frozen_requests is None and min(toks) < recipe.n_predict // 2:
                    raise ServerDied(f"degenerate measurement: tokens={toks}")
                if frozen_requests is not None and not all(row[2] for row in warmup_rows + rows):
                    raise ServerDied("frozen request lacks explicit terminal completion")
                require_decode_only(request_rows, warm_kv_bound(frozen_requests, longctx))
                value = sum(row[1] for row in rows)
            finally:
                observe("phase", "teardown")
                if cpu_profile_capture is not None:
                    # Perf cleanup cannot skip the serving owner's server teardown.
                    try:
                        if cpu_profile_capture.active:
                            cpu_profile_capture.abort("serving teardown with unfinished perf")
                    except Exception as exc:
                        cpu_profile_capture.failed = str(exc)
                srv.terminate()
                try:
                    # 180 s, not 30: a --no-mmap server unmaps ~0.5 TB of anonymous pages
                    # on SIGTERM, and the node/host/engram profilers write their JSON dumps
                    # from atexit AFTER that. A kill here silently costs the whole
                    # instrumented capture (recorded as teardown="killed"), and a healthy
                    # server never needs the extra window.
                    srv.wait(180)
                    teardown = "terminated"
                except Exception:
                    srv.kill()
                    srv.wait(10)
                    teardown = "killed"
    except ram_admit.RamAdmissionRefused as exc:
        # Pre-launch refusal: nothing was measured, so it is a ServerDied-class
        # instrument failure (like the port refusal), never a candidate regression.
        serving_exception = ServerDied(f"DS41 RAM admission refused: {exc}")
        failure = f"ServerDied: {serving_exception}"
        raise serving_exception from exc
    except ServerOwnershipRefused as exc:
        serving_exception = ServerDied(f"serving endpoint ownership refused: {exc}")
        failure = f"ServerDied: {serving_exception}"
        raise serving_exception from exc
    except Exception as exc:
        if residency.OWN_LAUNCHES.reason is not None:
            # The G1 window watcher stopped this launch: an aborted measurement, never a
            # server failure and never a result.
            serving_exception = residency.MeasurementAborted(residency.OWN_LAUNCHES.reason)
            failure = f"{type(serving_exception).__name__}: {serving_exception}"
            raise serving_exception from exc
        breach = getattr(sampler, "ceiling_breach", None)
        if isinstance(breach, dict):
            # The server died because the ceiling hook terminated it: that is the cause.
            serving_exception = residency.VramCeilingExceeded(breach)
            failure = f"{type(serving_exception).__name__}: {serving_exception}"
            raise serving_exception from exc
        serving_exception = exc
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if srv is not None:
            residency.OWN_LAUNCHES.unregister(srv)
        if cpu_observer is not None:
            try:
                cpu_observer.finish()
            except Exception as exc:
                cpu_observer_error = f"{type(exc).__name__}: {exc}"[:256]
        if guard_watch is not None:
            try:
                guard_conditions = guard_watch.finish()
            except Exception:
                guard_conditions = []
        window_end = time.time()
        try:
            if sampler is not None:
                try:
                    record = _residency_record(sampler, window_start=window_start,
                                               window_end=window_end,
                                               request_start=request_start,
                                               request_end=request_end, backend=backend)
                    if backend == "gpu":
                        binary = Path(argv_binary(argv))
                        record["hip_proof"] = hip_launch_proof.fold(
                            record, maps=hip_maps,
                            link=hip_launch_proof.linkage(
                                binary, dict(launch_env).get("LD_LIBRARY_PATH")))
                    if affinity_pin is not None:
                        record["affinity"] = affinity_pin
                    if cpu_observer is not None:
                        try:
                            record["cpu_lifecycle"] = cpu_observer.observation
                            cpu_invalidity = residency.cpu_lifecycle_invalidity(
                                record["cpu_lifecycle"], recipe.cpu_list)
                            record["measurement_validity"] = {
                                "status": "invalid" if cpu_invalidity else "unproven",
                                "failed_conditions": cpu_invalidity}
                        except Exception as exc:
                            cpu_observer_error = f"{type(exc).__name__}: {exc}"[:256]
                    if cpu_observer_error is not None:
                        record["cpu_lifecycle_error"] = cpu_observer_error
                    if longctx is not None and request_rows:
                        record["longctx"] = longctx.launch_record(request_rows)
                    if evidence is not None:
                        evidence.append(record)
                    exported = {
                        "schema": "epyc.autokernel.serving_observation.v1",
                        "process_pid": process_pid, "requests": request_rows,
                        "residency": record, "teardown": teardown, "failure": failure}
                    if response_reference is not None:
                        exported["server_responses"] = response_reference
                    if isinstance(serving_exception, ServerDied):
                        # Name the cause: the failing launch's own stderr, so a floor
                        # that died with an HTTP 500 is not a cause-unknown failure.
                        tail = _stderr_tail(stderr_log, stderr_offset)
                        if tail:
                            exported["server_stderr_tail"] = tail
                            serving_exception.args = (
                                f"{serving_exception} | server stderr tail: {tail[-1500:]}",)
                        serving_exception.record = exported
                    if observation is not None:
                        observation.append(exported)
                except Exception:
                    if failure is None:
                        raise
                    # Preserve the serving exception already in flight. The auxiliary
                    # export failure cannot replace the launch/readback/request cause.
        finally:
            observer_finish_ok = observe("finish")
            if cpu_profile_capture is not None:
                cpu_profile_capture.finish()
            kernel_coverage.close_launch_sink(coverage_sink)
    # Success path only. An exception already in flight carries its own reason, and
    # replacing it with a residency refusal would hide the real fault -- while the
    # record above is appended either way, so a failed launch still leaves its window.
    residency.OWN_LAUNCHES.raise_if_aborted()
    if callable(getattr(sampler, "raise_if_ceiling_breached", None)):
        sampler.raise_if_ceiling_breached()
    _refuse_if_not_resident(recipe, record, backend=backend)
    if observation_session is not None and (
            not observer_finish_ok or not observation_session.shutdown_resolved):
        raise lifecycle_observation.ObserverShutdownUnresolved(
            "lifecycle observer ownership remains unresolved; refusing a successor unit")
    if guard_conditions:
        cpu_invalidity = list(cpu_invalidity) + guard_conditions
    if cpu_invalidity:
        raise MeasurementInvalid("CPU arm invalid: " + ", ".join(sorted(
            {item["condition"] for item in cpu_invalidity})), {
                "schema": "epyc.autokernel.serving_invalid_arm.v1",
                "status": "measurement_invalid", "failed_conditions": cpu_invalidity,
                "recipe": recipe.to_dict(), "recipe_hash": recipe.recipe_hash,
                "resolved_recipe": (resolved_recipe.to_dict() if resolved_recipe is not None
                                    else None), "build_dir": str(build_dir),
                "request_digest": request_digest(recipe, frozen_requests),
                "frozen_requests": None if frozen_requests is None else [
                    {"prompt_id": prompt_id, "body_base64": base64.b64encode(body).decode("ascii"),
                     "sha256": hashlib.sha256(body).hexdigest()} for prompt_id, body in frozen_requests],
                "process_pid": process_pid, "teardown": teardown,
                "requests": request_rows, "residency": record,
                "observed_rate_not_admissible_tok_s": value})
    if target_sample_steps is not None:
        block = _target_steps_aggregate([row[5] for row in rows], value)
        block.update(verifier_steps_per_sec=verifier_steps_per_sec(
            [row[5] for row in rows], measured_wall_s), wall_s=measured_wall_s,
            tokens_per_sec=value)
        target_sample_steps.append(block)
    return value


def _sorted_devs(runs: Sequence[float]) -> list[float]:
    """|deviation from median| in percent, ascending. The ONE definition `floor_pct`,
    `_spread` and `floor_ci` share, so a CI can never describe a different statistic."""
    med = statistics.median(runs)
    return sorted(abs(r / med - 1.0) * 100.0 for r in runs) if med else [0.0] * len(runs)


def _p95_of_sorted(devs: Sequence[float]) -> float:
    return devs[min(len(devs) - 1, int(round(0.95 * (len(devs) - 1))))]


#: Identity of the legacy floor's interval. Changing the draws, the seed or the statistic
#: is a different CI, so the method string is versioned and written with the numbers.
FLOOR_CI_METHOD = "percentile_bootstrap.p95_dev_from_median.resample_n.v1"
FLOOR_CI_LEVEL = 0.95
FLOOR_CI_DRAWS = 20000
FLOOR_CI_SEED = 2361


def floor_ci(runs: Sequence[float], *, level: float = FLOOR_CI_LEVEL,
             draws: int = FLOOR_CI_DRAWS, seed: int = FLOOR_CI_SEED) -> dict:
    """Bootstrap interval for the legacy floor's own statistic (R23-61).

    `floor_pct` is p95 |deviation from median| -- an EXTREME order statistic. At n=10 the
    5th-95th percentile of its sampling distribution spanned 4.200%-7.821% on the champion,
    so the point estimate alone carries no usable precision and every gate built on it
    inherits that. This resamples the launches WITH replacement at the calibration's own
    `n`, recomputes the identical statistic, and reports the percentile interval.

    DESCRIPTIVE, NOT A GATE ENDPOINT. A percentile bootstrap of a tail order statistic is
    biased toward the observed sample's own tail (a resample only ever redraws launches
    that were observed, never a more extreme one), so the upper bound is optimistic at
    small n. It exists so a reader
    can see how wide the bar is; no decision rule reads it. Deterministic: fixed seed.
    """
    values = [float(value) for value in runs]
    if (len(values) < 2 or any(not math.isfinite(v) or v <= 0 for v in values)):
        raise RecipeError("floor CI needs >= 2 finite positive launch values")
    if not 0.0 < level < 1.0 or type(draws) is not int or draws < 100:
        raise RecipeError("floor CI needs 0 < level < 1 and >= 100 draws")
    rng = random.Random(seed)
    n = len(values)
    estimates = sorted(_p95_of_sorted(_sorted_devs([values[rng.randrange(n)] for _ in range(n)]))
                       for _ in range(draws))
    tail = (1.0 - level) / 2.0

    def quantile(q: float) -> float:
        return estimates[min(draws - 1, max(0, int(round(q * (draws - 1)))))]

    return {"level": level, "low_pct": round(quantile(tail), 3),
            "median_pct": round(quantile(0.5), 3),
            "high_pct": round(quantile(1.0 - tail), 3), "n": n,
            "method": FLOOR_CI_METHOD, "draws": draws, "seed": seed,
            "use": "descriptive_only_not_gate_endpoint"}


def _spread(runs: Sequence[float]) -> dict:
    """Per-arm dispersion, in the SAME grammar the serving floor is defined in.

    WHY A MEANS-ONLY COMPARATOR IS NOT ENOUGH. The `GGML_NOHUGEPAGE_PROCESS` effect on the
    CPU surface was a COMPRESSED DOWNSIDE TAIL, not a shifted mean: between-launch sd fell
    25.3x (2.510% -> 0.481%) while the median moved +5.23%. A comparator that reports only
    medians can return "no effect" on a real one -- the arm that removes the bad launches
    looks identical to the arm that keeps them once the tail is averaged away. So every
    serving row now carries, per arm, the same p95-deviation-from-median the floor itself is
    (`calibrate_floor`), plus sd/min/max and the per-launch values.

    REPORTING ONLY. No decision rule reads these fields; nothing here changes a verdict.
    """
    runs = list(runs)
    med = statistics.median(runs)
    devs = _sorted_devs(runs)
    p95 = _p95_of_sorted(devs)
    sd = statistics.pstdev(runs)
    return {"n": len(runs), "median": med, "mean": statistics.fmean(runs), "sd": sd,
            "cv_pct": round(sd / med * 100.0, 3) if med else None,
            "min": min(runs), "max": max(runs),
            "range_pct": round((max(runs) - min(runs)) / med * 100.0, 3) if med else None,
            # p95 |deviation from median|, IDENTICAL in definition to `floor_pct`, so an
            # arm's own spread is directly comparable to the floor it must clear.
            "p95_dev_pct": round(p95, 3), "max_dev_pct": round(devs[-1], 3),
            "runs": runs}


# ---------------------------------------------------------------------------
# VERIFIER STEPS/S (INF-62 SL-2). tok/s = steps/s x tokens/step, and only steps/s is a
# kernel property: tokens/step is the drafter's acceptance trajectory, which is what
# makes the np4 serving floor (3.536%) ~5.5x wider than the tg128 floor (0.638%). So
# every launch now reports an ESTIMATED target-step rate BESIDE `aggregate_tok_s`, with the
# same estimator shape (sum over slots of each slot's own count / its own
# `predicted_ms`), so `tok_s == steps_s * tokens_per_step` holds per slot exactly.
#
# THE KEEP GATE (SL-2 gate, 2026-11-07). For a NON-speculative comparison nothing here
# is read by a decision: the gate is `recipe.metric` against the tok/s floor, unchanged.
# When EITHER arm is speculative, `compare` decides `decisive` on this steps/s effect
# against a STEPS/S floor (`steps_floor_path`, schema `STEPS_FLOOR_SCHEMA`) while the
# headline (`effect`, `anchor_tok_s`, `noise_floor_pct`) stays tok/s. A floor calibrated
# on tok/s is NEVER reused as the steps/s bar: without a steps/s floor record the
# speculative gate fails closed (`decisive: None`, `gate.refusal`). The per-launch and
# comparison blocks below keep their `role` strings, which downstream readers key on.
#
# ESTIMATOR. The server counts `n_draft_verif_steps` per slot (server-context.cpp) but
# does NOT export it in `timings`: only `predicted_n`, `predicted_ms`, `draft_n` and
# `draft_n_accepted` (the latter two only when the slot drafted at all). Every decoded
# token is either one plain target sample or one of the `1 + accepted` tokens a
# verification step emits, so
#     predicted_n - draft_n_accepted = verif_steps + plain_steps
# = the number of TARGET sampling steps, the first (prefill-sampled) token included. It
# over-counts `n_draft_verif_steps` by the plain steps (>= 1 per request), which is the
# kernel-relevant count anyway: each one is a target forward pass. If a server ever
# exports the counter itself it is preferred and the estimator string says so.
#
# NOT THE HANDOFF'S METRIC. SL-2 asks for `n_draft_verif_steps`/wall; this is an estimate
# that differs by the plain steps, hence the `_est` names. The exact count needs the
# champion server to add it to `result_timings` (a kernel-tree change, champion boundary).
# ---------------------------------------------------------------------------
TARGET_STEPS_SCHEMA = "epyc.autokernel.serving_target_sample_steps_est.v1"
TARGET_STEPS_METRIC = "aggregate_target_sample_steps_s_est"
TARGET_STEPS_ESTIMATOR_SERVER = "server_n_draft_verif_steps"
TARGET_STEPS_ESTIMATOR_TARGET_STEPS = "predicted_n_minus_draft_n_accepted"
TARGET_STEPS_ESTIMATOR_NO_SPEC = "predicted_n_no_speculation"
#: Timing keys a server exporting the counter directly would use; first match wins.
_SERVER_VERIF_STEP_KEYS = ("draft_verif_steps", "n_draft_verif_steps")


def verifier_steps_per_sec(slots, wall_s):
    """Exact exported verifier counts over measured round wall time, or unavailable."""
    if isinstance(wall_s, bool) or not isinstance(wall_s, (int, float)) or not math.isfinite(wall_s) or wall_s <= 0:
        raise ValueError("wall_s must be finite and positive")
    if not slots or any(slot.get("estimator") != TARGET_STEPS_ESTIMATOR_SERVER
                        or type(slot.get("target_sample_steps_est")) is not int
                        or slot["target_sample_steps_est"] < 0 for slot in slots):
        return None
    return sum(slot["target_sample_steps_est"] for slot in slots) / wall_s


def serving_cell_manifest():
    """Canonical long-context cell; the caller must supply a frozen prompt and proof."""
    return [{"name": "longctx_32k", "ctx_tokens": 32768, "prompt_tokens": 32768}]


def randomize_arm_order(arms, seed):
    """Seeded ABBA or BAAB schedule for two distinct arms."""
    arms = tuple(arms)
    if len(arms) != 2 or arms[0] == arms[1]:
        raise ValueError("two distinct arms are required")
    first, second = arms if random.Random(seed).getrandbits(1) else arms[::-1]
    return [first, second, second, first]


def require_kernel_epoch(kernel_epoch, baseline_epoch):
    if kernel_epoch is None and baseline_epoch is None:
        return  # legacy unpinned caller and baseline
    if not isinstance(kernel_epoch, str) or not kernel_epoch.strip():
        raise ServingFloorMismatch("kernel_epoch is required for a baseline comparison")
    if not isinstance(baseline_epoch, str) or not baseline_epoch.strip():
        raise ServingFloorMismatch("baseline kernel_epoch is missing")
    if kernel_epoch != baseline_epoch:
        raise ServingFloorMismatch("kernel_epoch differs from the baseline")


def _target_steps_slot(timings: object) -> dict:
    """One slot's ESTIMATED target sampling-step count and rate from its response `timings`. Never raises:
    this is a reporting field and must not turn a valid serving sample into a failure."""
    if not isinstance(timings, Mapping):
        return {"status": "unavailable", "reason": "timings is not an object"}

    def count(key: str):
        value = timings.get(key)
        return value if type(value) is int and value >= 0 else None

    predicted_n = count("predicted_n")
    ms = timings.get("predicted_ms")
    if (predicted_n is None or isinstance(ms, bool) or not isinstance(ms, (int, float))
            or not math.isfinite(float(ms)) or ms <= 0):
        return {"status": "unavailable", "reason": "predicted_n/predicted_ms missing or invalid"}
    draft_n, accepted = count("draft_n"), count("draft_n_accepted")
    server_steps = next((count(key) for key in _SERVER_VERIF_STEP_KEYS
                         if count(key) is not None), None)
    if server_steps is not None:
        steps, estimator = server_steps, TARGET_STEPS_ESTIMATOR_SERVER
    elif "draft_n" not in timings and "draft_n_accepted" not in timings:
        # The server omits both counters when the slot never drafted: every decoded
        # token was one plain target step.
        steps, estimator = predicted_n, TARGET_STEPS_ESTIMATOR_NO_SPEC
    elif draft_n is None or accepted is None or accepted > draft_n or accepted > predicted_n:
        return {"status": "unavailable", "reason": "draft counters missing or inconsistent"}
    else:
        steps, estimator = predicted_n - accepted, TARGET_STEPS_ESTIMATOR_TARGET_STEPS
    if steps <= 0:
        return {"status": "unavailable", "reason": "zero verifier steps"}
    return {"status": "ok", "estimator": estimator, "predicted_n": predicted_n,
            "predicted_ms": float(ms), "draft_n": draft_n, "draft_n_accepted": accepted,
            "target_sample_steps_est": steps,
            "target_sample_steps_per_second_est": steps * 1000.0 / float(ms),
            "tokens_per_step": predicted_n / steps}


def _target_steps_aggregate(slots: Sequence[Mapping], aggregate_tok_s: float) -> dict:
    """One launch's `aggregate_target_sample_steps_s_est`: the sum of the measured slots' rates,
    or `None` with a reason when any slot could not state its count (never partial)."""
    slots = [dict(slot) for slot in slots]
    out = {"schema": TARGET_STEPS_SCHEMA, "metric": TARGET_STEPS_METRIC,
           "role": "reporting_only_not_gate", "aggregate_tok_s": aggregate_tok_s,
           "slots": slots}
    if not slots or any(slot.get("status") != "ok" for slot in slots):
        return {**out, "status": "unavailable", "value": None, "estimator": None,
                "tokens_per_step": None}
    estimators = sorted({slot["estimator"] for slot in slots})
    value = sum(slot["target_sample_steps_per_second_est"] for slot in slots)
    # SL-2 acceptance guard: accepted draft tokens per target step, pooled over slots, from
    # the SAME counters. None unless every slot exported `draft_n_accepted` (a slot with no
    # draft counters cannot state acceptance, so a speculative keep fails closed on it).
    accepted = [slot.get("draft_n_accepted") for slot in slots]
    acceptance = (sum(accepted) / sum(slot["target_sample_steps_est"] for slot in slots)
                  if all(type(a) is int for a in accepted) else None)
    return {**out, "status": "ok", "value": value, "accepted_per_step": acceptance,
            "estimator": estimators[0] if len(estimators) == 1 else "mixed:" + ",".join(estimators),
            "tokens_per_step": aggregate_tok_s / value if value > 0 else None}


def _target_steps_summary(launches: Sequence[Mapping]) -> dict:
    """Per-arm steps/s summary in the floor's own grammar (`_spread`). `median` is None
    unless EVERY launch of the arm stated its steps/s -- a median over a subset would be
    a different sample than the tok/s median it sits beside."""
    launches = list(launches)
    values = [launch.get("value") if isinstance(launch, Mapping) else None
              for launch in launches]
    complete = bool(values) and all(
        type(v) in (int, float) and math.isfinite(v) and v > 0 for v in values)
    estimators = sorted({str(launch.get("estimator")) for launch in launches
                         if isinstance(launch, Mapping) and launch.get("estimator")})
    tps = [launch.get("tokens_per_step") if isinstance(launch, Mapping) else None
           for launch in launches]
    acc = [launch.get("accepted_per_step") if isinstance(launch, Mapping) else None
           for launch in launches]
    acc_complete = bool(acc) and all(type(v) in (int, float) and math.isfinite(v) for v in acc)
    return {"metric": TARGET_STEPS_METRIC, "n": len(values),
            "status": "ok" if complete else "unavailable",
            "acceptance_status": "ok" if acc_complete else "unavailable",
            "acceptance_samples": acc,
            "median_accepted_per_step": statistics.median(acc) if acc_complete else None,
            "estimators": estimators,
            "median": statistics.median(values) if complete else None,
            "spread": _spread(values) if complete else None,
            "floor_ci": floor_ci(values) if complete and len(values) >= 2 else None,
            "median_tokens_per_step": (statistics.median(tps) if complete and all(
                type(v) in (int, float) for v in tps) else None),
            "samples": values}


def _target_steps_comparison(anchor: Sequence[Mapping], candidate: Sequence[Mapping]) -> dict:
    """Paired steps/s view of a serving A/B, same effect definition as the tok/s one
    (median(candidate)/median(anchor) - 1). No decision rule reads it."""
    a, c = _target_steps_summary(anchor), _target_steps_summary(candidate)
    effect = (c["median"] / a["median"] - 1.0
              if a["status"] == c["status"] == "ok" else None)
    am, cm = a["median_accepted_per_step"], c["median_accepted_per_step"]
    acc_effect = (cm / am - 1.0 if am is not None and cm is not None and am > 0
                  else (0.0 if am == 0 and cm == 0 else None))
    return {"schema": TARGET_STEPS_SCHEMA, "metric": TARGET_STEPS_METRIC,
            "role": "reporting_only_not_gate", "anchor": a, "candidate": c,
            "effect": effect, "effect_pct": None if effect is None else effect * 100.0,
            "acceptance_effect": acc_effect,
            "acceptance_effect_pct": None if acc_effect is None else acc_effect * 100.0,
            "anchor_launches": [dict(row) for row in anchor],
            "candidate_launches": [dict(row) for row in candidate]}


def _target_steps_calibration(launches: Sequence[Mapping]) -> dict:
    """Legacy A/A on target steps/s from the calibration's own launches: `floor_pct` is the
    same p95 |deviation from median| statistic the tok/s legacy floor uses."""
    summary = _target_steps_summary(launches)
    return {"schema": TARGET_STEPS_SCHEMA, **summary,
            "floor_statistic": "p95_abs_dev_from_median_pct_pooled_launches",
            "floor_pct": None if summary["spread"] is None else summary["spread"]["p95_dev_pct"],
            "acceptance_floor_pct": _acceptance_floor_legacy(summary["acceptance_samples"]),
            "estimator_family": _steps_estimator_family(summary["estimators"]),
            "launches": [dict(row) for row in launches]}


def _target_steps_matched_calibration(anchor: Sequence[Mapping], candidate: Sequence[Mapping],
                                      pairs: int) -> dict:
    """Matched A/A on target steps/s: the identical paired-bootstrap scalar the matched tok/s
    floor uses (`_matched_summary`), over the SAME launches, index-aligned per arm."""
    a, c = _target_steps_summary(anchor), _target_steps_summary(candidate)
    ok = a["status"] == c["status"] == "ok" and len(a["samples"]) == len(c["samples"])
    estimators = sorted(set(a["estimators"]) | set(c["estimators"]))
    return {"schema": TARGET_STEPS_SCHEMA, "metric": TARGET_STEPS_METRIC,
            "status": "ok" if ok else "unavailable", "estimators": estimators,
            "estimator_family": _steps_estimator_family(estimators),
            "floor_statistic": MATCHED_ESTIMATOR,
            "anchor_samples": a["samples"], "candidate_samples": c["samples"],
            "floor_pct": (_matched_summary(a["samples"], c["samples"], pairs)["floor_pct"]
                          if ok else None),
            "acceptance_floor_pct": (
                _matched_summary(a["acceptance_samples"], c["acceptance_samples"], pairs)["floor_pct"]
                if a["acceptance_status"] == c["acceptance_status"] == "ok"
                and len(a["acceptance_samples"]) == len(c["acceptance_samples"])
                and all(v > 0 for v in a["acceptance_samples"] + c["acceptance_samples"])
                else None),
            "anchor_acceptance_samples": a["acceptance_samples"],
            "candidate_acceptance_samples": c["acceptance_samples"],
            "anchor_launches": [dict(row) for row in anchor],
            "candidate_launches": [dict(row) for row in candidate]}


def _acceptance_floor_legacy(samples: Sequence) -> float | None:
    """p95 |dev from median| % of per-launch accepted-per-step, or None when incomplete."""
    if (len(samples) < 2 or not all(type(v) in (int, float) and math.isfinite(v) and v > 0
                                    for v in samples)):
        return None
    return _spread(list(samples))["p95_dev_pct"]


def _steps_estimator_family(estimators: Sequence[str]) -> str | None:
    """`exact` only when EVERY launch read the server counter, `estimated` when every one
    used `predicted_n - draft_n_accepted` (or no drafting), else None. A floor of one family
    never bars an effect of the other: they are different counts."""
    found = set(estimators)
    if not found:
        return None
    if found == {TARGET_STEPS_ESTIMATOR_SERVER}:
        return "exact"
    if found <= {TARGET_STEPS_ESTIMATOR_TARGET_STEPS, TARGET_STEPS_ESTIMATOR_NO_SPEC}:
        return "estimated"
    return None


def verdict_effect(row: Mapping) -> float | None:
    """The effect `decisive` refers to: `verdict_effect` on a speculative (SL-2) row --
    the regressing effect on a regression, the steps/s effect on a keep -- else the
    tok/s `effect`. Every keep/regression reader must read the sign from here."""
    if not isinstance(row, Mapping):
        return None
    value = row.get("verdict_effect", row.get("effect"))
    if type(value) not in (int, float) and type(row.get("effect_pct")) in (int, float):
        value = row["effect_pct"] / 100.0
    return value if type(value) in (int, float) else None


def is_regression(row: Mapping) -> bool:
    """A decisive regression on the row's verdict effect (SL-2 aware)."""
    if not isinstance(row, Mapping):
        return False
    if row.get("regression") is True:
        return True
    effect = verdict_effect(row)
    return row.get("decisive") is True and effect is not None and effect < 0


def is_speculative(recipe: Recipe) -> bool:
    """True when the recipe launches with speculative decoding of any type."""
    sd = recipe.spec_decode if isinstance(recipe.spec_decode, Mapping) else {}
    return sd.get("type", "none") != "none"


# ---------------------------------------------------------------------------
# The STEPS/S floor (SL-2). Its own file, its own schema, its own key: a bar calibrated on
# tok/s carries the drafter's acceptance-trajectory variance and must never be read as a
# steps/s bar, nor the reverse. Derived ONLY from a calibration row's own sealed/recorded
# steps block (no number is supplied by the caller), and refused unless that row's
# launches all stated their target steps/s.
# ---------------------------------------------------------------------------
STEPS_FLOOR_SCHEMA = "epyc.autokernel.serving_steps_floor.v1"
STEPS_FLOOR_KEY_TAG = "steps-s-est"


def _floor_suffix(recipe: Recipe, frozen_requests, instrument, pairs) -> str:
    identity = request_digest(recipe, frozen_requests)
    suffix = "" if identity is None else f".requests-{identity}"
    if _instrument(instrument, pairs):
        suffix += f".{MATCHED_INSTRUMENT}.pairs-{pairs}"
    return suffix


def steps_floor_path(store: Path | str, recipe: Recipe, *, frozen_requests=None,
                     instrument=LEGACY_INSTRUMENT, pairs=None) -> Path:
    """Where THIS recipe's steps/s floor lives -- never the tok/s floor's file."""
    suffix = _floor_suffix(recipe, frozen_requests, instrument, pairs)
    return Path(store) / f"serving-floor.{floor_key(recipe.name)}.{STEPS_FLOOR_KEY_TAG}{suffix}.json"


def steps_floor_row(recipe: Recipe, calibration_row: Mapping, *, frozen_requests=None,
                    instrument=LEGACY_INSTRUMENT, pairs=None) -> dict:
    """The steps/s floor a calibration row supports, or raise. Never invents a number."""
    if not is_speculative(recipe):
        raise ServingFloorMismatch("a steps/s floor is only meaningful for a speculative recipe")
    matched = _instrument(instrument, pairs)
    frozen_requests = _frozen_requests(recipe, frozen_requests)
    expected_schema = ("epyc.autokernel.serving_floor.v2" if matched
                       else "epyc.autokernel.serving_floor.v1")
    if not isinstance(calibration_row, Mapping) or calibration_row.get("schema") != expected_schema:
        raise ServingFloorMismatch("steps/s floor needs the calibration row of its own instrument")
    if calibration_row.get("recipe_hash") != recipe.recipe_hash:
        raise ServingFloorMismatch("calibration row was produced by another recipe")
    if calibration_row.get("request_digest") != request_digest(recipe, frozen_requests):
        raise ServingFloorMismatch("calibration row does not identify these exact requests")
    if matched:
        _validate_matched_floor(dict(calibration_row), recipe, frozen_requests, pairs)
    block = calibration_row.get("target_sample_steps_est")
    if (not isinstance(block, Mapping) or block.get("status") != "ok"
            or block.get("metric") != TARGET_STEPS_METRIC
            or block.get("estimator_family") not in ("exact", "estimated")):
        raise ServingFloorMismatch(
            "calibration row carries no complete target steps/s A/A: recalibrate; a tok/s "
            "floor is never reused as a steps/s bar")
    floor = block.get("floor_pct")
    if type(floor) not in (int, float) or not math.isfinite(floor) or floor < 0:
        raise ServingFloorMismatch("calibration steps/s A/A has no finite non-negative floor")
    n = calibration_row.get("n")
    if type(n) is not int or n <= 0:
        raise ServingFloorMismatch("calibration row does not state its n")
    row = {"schema": STEPS_FLOOR_SCHEMA, "metric": TARGET_STEPS_METRIC,
           "headline_metric": recipe.metric, "instrument": instrument,
           "kernel_epoch": calibration_row.get("kernel_epoch"),
           "comparison_pairs": pairs if matched else None,
           "recipe": recipe.name, "recipe_hash": recipe.recipe_hash,
           "recipe_describe": recipe.describe(), "np": recipe.np,
           "request_digest": calibration_row.get("request_digest"),
           "unit": calibration_row.get("unit"), "n": n,
           "estimators": list(block.get("estimators") or ()),
           "estimator_family": block["estimator_family"],
           "floor_statistic": block.get("floor_statistic"), "floor_pct": float(floor),
           # The acceptance A/A (None when the calibration could not state it): the
           # acceptance guard's own bar. Absent -> the guard falls back to tok/s.
           "acceptance_floor_pct": (float(block["acceptance_floor_pct"])
                                    if type(block.get("acceptance_floor_pct")) in (int, float)
                                    and math.isfinite(block["acceptance_floor_pct"])
                                    and block["acceptance_floor_pct"] >= 0 else None),
           "source_calibration_sha256": _digest(json.loads(json.dumps(calibration_row))),
           "residency": _stamped_residency(calibration_row.get("residency"))}
    if matched:
        row.update(anchor_samples=block.get("anchor_samples"),
                   candidate_samples=block.get("candidate_samples"))
    else:
        row["samples"] = block.get("samples")
    check_unit(row["unit"], CALIBRATION_UNIT, what="steps/s floor")
    row["content_sha256"] = _digest(row)
    return row


def _validate_steps_floor(row: object, recipe: Recipe, frozen_requests, *,
                          instrument=LEGACY_INSTRUMENT, pairs=None) -> dict:
    """Admit a steps/s floor record for THIS recipe/requests/instrument, or raise."""
    matched = _instrument(instrument, pairs)
    if not isinstance(row, Mapping) or row.get("schema") != STEPS_FLOOR_SCHEMA:
        raise ServingFloorMismatch(
            "steps/s gate needs a steps/s floor record; a tok/s floor is never reused")
    body = {k: v for k, v in row.items() if k != "content_sha256"}
    if row.get("content_sha256") != _digest(body):
        raise ServingFloorMismatch("steps/s floor seal does not match its content")
    if (row.get("metric") != TARGET_STEPS_METRIC or row.get("recipe_hash") != recipe.recipe_hash
            or row.get("request_digest") != request_digest(recipe, frozen_requests)
            or row.get("instrument") != instrument
            or row.get("comparison_pairs") != (pairs if matched else None)
            or row.get("estimator_family") not in ("exact", "estimated")):
        raise ServingFloorMismatch("steps/s floor was calibrated under another frame")
    check_unit(row.get("unit"), COMPARE_EFFECT_UNIT, what="steps/s floor")
    floor = row.get("floor_pct")
    if type(floor) not in (int, float) or not math.isfinite(floor) or floor < 0:
        raise ServingFloorMismatch("steps/s floor has no finite non-negative floor_pct")
    return dict(row)


def write_steps_floor(store: Path | str, recipe: Recipe, calibration_row: Mapping, *,
                      frozen_requests=None, instrument=LEGACY_INSTRUMENT, pairs=None) -> Path:
    """Derive and persist the steps/s floor from a calibration row (the one writer)."""
    row = steps_floor_row(recipe, calibration_row, frozen_requests=frozen_requests,
                          instrument=instrument, pairs=pairs)
    target = steps_floor_path(store, recipe, frozen_requests=frozen_requests,
                              instrument=instrument, pairs=pairs)
    return status.write_json(target.parent, target.name, row, prefix=".sv-steps-floor-")


def load_steps_floor(store: Path | str, recipe: Recipe, *, frozen_requests=None,
                     instrument=LEGACY_INSTRUMENT, pairs=None) -> dict | None:
    """The validated steps/s floor record for `recipe`, None when absent, or raise."""
    frozen_requests = _frozen_requests(recipe, frozen_requests)
    path = steps_floor_path(store, recipe, frozen_requests=frozen_requests,
                            instrument=instrument, pairs=pairs)
    if not path.is_file():
        return None
    return _validate_steps_floor(json.loads(path.read_text(encoding="utf-8")), recipe,
                                 frozen_requests, instrument=instrument, pairs=pairs)


def _acceptance_guard(steps_view: Mapping, steps_floor: Mapping, tok_effect: float,
                      tok_floor_pct: float | None) -> dict:
    """No-acceptance-regression guard for a speculative KEEP. A kernel can be faster per
    target step yet verify fewer drafts (numeric drift moves which drafts survive), so real
    tok/s falls while steps/s says keep. Passes only when the candidate's accepted-per-step
    is not lower than the anchor's by more than the acceptance A/A floor; with no
    calibrated acceptance floor, falls back to tok/s non-regression under the tok/s floor.
    Missing counters or bars fail closed."""
    delta = steps_view.get("acceptance_effect")
    acc_floor = steps_floor.get("acceptance_floor_pct")
    out = {"acceptance_effect": delta,
           "acceptance_effect_pct": None if delta is None else delta * 100.0,
           "anchor_accepted_per_step": steps_view.get("anchor", {}).get("median_accepted_per_step"),
           "candidate_accepted_per_step": steps_view.get("candidate", {}).get("median_accepted_per_step"),
           "acceptance_floor_pct": acc_floor, "basis": None, "passed": False, "reason": None}
    if delta is None:
        out.update(basis="acceptance", reason="acceptance_unavailable: draft acceptance "
                   "counters missing on some launch")
    elif acc_floor is not None:
        out["basis"] = "acceptance_floor"
        if delta * 100.0 < -acc_floor:
            out["reason"] = (f"acceptance_regression: {delta * 100.0:+.3f}% beyond its "
                             f"{acc_floor:.3f}% A/A floor")
        else:
            out["passed"] = True
    else:
        out["basis"] = "tok_s_fallback_no_acceptance_floor"
        out["tok_s_floor_pct"] = tok_floor_pct
        if tok_floor_pct is None:
            out["reason"] = "no acceptance floor and no tok/s floor for the fallback check"
        elif tok_effect * 100.0 <= -tok_floor_pct:
            out["reason"] = (f"tok_s_regression: {tok_effect * 100.0:+.3f}% beyond the "
                             f"{tok_floor_pct:.3f}% tok/s floor")
        else:
            out["passed"] = True
    return out


def _speculative_gate(steps_view: Mapping, steps_floor: Mapping | None,
                      tok_effect: float, tok_floor_pct: float | None = None) -> dict:
    """The keep decision for a speculative comparison: steps/s effect vs its steps/s floor.
    Fails closed (`decisive: None`) with a named refusal, never by falling back to tok/s."""
    gate = {"metric": TARGET_STEPS_METRIC, "basis": "speculative_steps_s",
            "headline_metric": "aggregate_tok_s", "effect": steps_view.get("effect"),
            "effect_pct": steps_view.get("effect_pct"),
            "floor_pct": None if steps_floor is None else steps_floor["floor_pct"],
            "floor_sha256": None if steps_floor is None else steps_floor["content_sha256"],
            "estimator_family": None, "steps_decisive": None, "acceptance_guard": None,
            "decisive": None, "refusal": None}
    estimators = sorted(set(steps_view.get("anchor", {}).get("estimators") or ())
                        | set(steps_view.get("candidate", {}).get("estimators") or ()))
    family = _steps_estimator_family(estimators)
    gate["estimator_family"] = family
    effect = steps_view.get("effect")
    if steps_floor is None:
        gate["refusal"] = ("speculative_requires_steps_floor: no steps/s floor record; the "
                           "tok/s floor is not reused")
    elif effect is None:
        gate["refusal"] = "steps_unavailable: not every launch stated its target steps/s"
    elif family is None or family != steps_floor.get("estimator_family"):
        gate["refusal"] = (f"estimator_family_mismatch: comparison {family!r} vs floor "
                           f"{steps_floor.get('estimator_family')!r}")
    else:
        decisive = abs(effect) * 100.0 >= steps_floor["floor_pct"]
        gate["steps_decisive"] = decisive
        guard = _acceptance_guard(steps_view, steps_floor, tok_effect, tok_floor_pct)
        gate["acceptance_guard"] = guard
        if decisive and effect > 0 and not guard["passed"]:
            # A steps/s win is only a keep with no acceptance regression.
            gate["refusal"] = f"acceptance_guard: {guard['reason']}"
        elif decisive and (effect > 0) != (tok_effect > 0):
            gate["refusal"] = ("steps_tok_s_sign_disagreement: steps/s moved beyond its floor "
                               "but tok/s moved the other way")
        else:
            gate["decisive"] = decisive
    return gate


def _frozen_requests(recipe: Recipe, rows) -> tuple | None:
    if rows is None:
        return None
    try:
        frozen = tuple((prompt_id, body) for prompt_id, body in rows)
    except (TypeError, ValueError) as exc:
        raise RecipeError("frozen requests must be prompt-ID/body pairs") from exc
    if (len(frozen) != recipe.np or any(
            not isinstance(prompt_id, str) or not prompt_id.strip()
            or not isinstance(body, bytes) or not body for prompt_id, body in frozen)
            or len({prompt_id for prompt_id, _ in frozen}) != len(frozen)):
        raise RecipeError("frozen requests must cover every slot with unique IDs and body bytes")
    return frozen


def request_digest(recipe: Recipe, frozen_requests=None) -> str | None:
    """Identity of the exact ordered request bytes; None retains the legacy workload."""
    rows = _frozen_requests(recipe, frozen_requests)
    if rows is None:
        return None
    return hashlib.sha256(json.dumps(
        [[prompt_id, hashlib.sha256(body).hexdigest()] for prompt_id, body in rows],
        ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _resolved_launch_options(recipe, build_dir, port, resolved):
    if resolved is None:
        return {}
    from .resolved_recipe import CanonicalResolvedRecipe, ResolvedRecipe
    if type(resolved) not in (CanonicalResolvedRecipe, ResolvedRecipe):
        raise RecipeError("resolved launch must be an existing concrete recipe")
    resolved.validate_launch(recipe, build_dir, port)
    return {"resolved_recipe": resolved}


def compare(recipe: Recipe, anchor_build: Path, candidate_build: Path, *, pairs: int,
            floor_pct: float | None, port: int = 18311,
            anchor_resolved_recipe=None, candidate_resolved_recipe=None,
            frozen_requests=None, floor_request_digest: str | None = None,
            runtime_pair=None, instrument=LEGACY_INSTRUMENT, floor_record=None,
            floor_unit: str | None = None, runtime_evidence: str | None = None,
            longctx=None, steps_floor_record=None, arm_order=None,
            arm_order_seed=None, futility=None, kernel_epoch=None) -> dict:
    """Paired, alternating serving A/B: anchor vs candidate, `pairs` times, each pair a
    fresh server per side (drift control). Effect = median(candidate)/median(anchor) - 1.
    `decisive` is None when uncalibrated (no floor), so the keep gate fails closed.

    `floor_unit` is the unit of the bar in `floor_pct` and is REQUIRED whenever a bar is
    given (R23-55): the effect here is `process`-unit by construction, and a floor
    measured in another unit -- or one that cannot say -- is refused, never rescaled.

    `runtime_evidence="keep_grade"` is the ONE way a runtime pair may be judged against a
    floor: a DECLARED runtime arm (`runtime_arms`), measured with the matched instrument
    against the CURRENT recipe's own matched serving floor -- the same keep-grade A/B a
    source candidate clears. The floor is validated against the anchor arm (its recipe,
    requests and placement/environment frame); the candidate arm may differ from it only
    by the pair's single registered runtime dimension (`RuntimeArmPair.validate`).

    SL-2: when EITHER arm is speculative, `decisive` is decided on target steps/s against
    `steps_floor_record` (a `STEPS_FLOOR_SCHEMA` record, see `load_steps_floor`), and the
    decision is recorded in `gate`; `effect`/`anchor_tok_s`/`noise_floor_pct` stay the tok/s
    headline and `tok_s_decisive` reports the headline's own floor verdict. No steps/s floor
    -> `decisive: None` (fail closed). Non-speculative comparisons are unchanged and refuse
    a steps/s floor.

    SL-4: the legacy instrument runs a seeded randomized arm order (`arm_order_plan` on
    the row) whenever the workload is prefill-heavy (`longctx`, or a frozen prompt of
    >= `PREFILL_HEAVY_TOKENS`), or when `arm_order="randomized"`; otherwise it stays
    anchor-first and the row is unchanged. Matched serving keeps its own frozen order.
    """
    matched = _instrument(instrument, pairs)
    if floor_pct is not None:
        require_kernel_epoch(kernel_epoch, floor_record.get("kernel_epoch")
                             if isinstance(floor_record, Mapping) else None)
    keep_grade = runtime_evidence == "keep_grade"
    if runtime_evidence not in (None, "keep_grade"):
        raise RecipeError("unknown runtime evidence mode")
    if keep_grade and (runtime_pair is None or not matched or floor_pct is None
                       or not isinstance(floor_record, dict)):
        raise ServingFloorMismatch("keep-grade runtime evidence needs a runtime pair, the matched "
                                   "instrument and the current recipe's matched floor record")
    if matched and runtime_pair is not None and not keep_grade:
        raise ServingFloorMismatch("matched source floor cannot qualify a runtime treatment")
    candidate_recipe = recipe
    if runtime_pair is not None:
        from .unified_planner import RuntimeArmPair
        runtime_pair = RuntimeArmPair.from_dict(runtime_pair.to_dict())
        if anchor_resolved_recipe is None or candidate_resolved_recipe is None \
                or runtime_pair.anchor.backend not in {"cpu", "gpu"} \
                or runtime_pair.anchor.template.to_dict() != recipe.to_dict() \
                or runtime_pair.anchor.to_dict() != anchor_resolved_recipe.to_dict() \
                or runtime_pair.candidate.to_dict() != candidate_resolved_recipe.to_dict():
            raise RecipeError("runtime comparison differs from its original serving arm pair")
        if (floor_pct is not None or floor_request_digest is not None) and not keep_grade:
            raise ServingFloorMismatch("runtime treatment needs original strict frame admission, not a source floor")
        candidate_recipe = runtime_pair.candidate.template
    # The bar's UNIT, checked after the frame refusals above (a runtime treatment may not
    # carry a source floor at all) and before anything is launched. The effect below is
    # between-PROCESS by construction, so a bar of any other unit -- or one that cannot say
    # which it is -- REFUSES: within-session dispersion is ~13x tighter and picking the
    # wrong one under-sized an experiment 1200-fold (R23-55).
    if floor_pct is None:
        if floor_unit is not None:
            raise FloorUnitMismatch(
                "a floor unit was given with no floor: nothing is being gated, so there "
                "is no comparison for the unit to describe")
    else:
        check_unit(floor_unit, COMPARE_EFFECT_UNIT, what="serving floor")
        if isinstance(floor_record, dict) and floor_record.get("unit") != floor_unit:
            raise FloorUnitMismatch(
                f"floor record states unit {floor_record.get('unit')!r} but the caller "
                f"passed {floor_unit!r}: the record is the authority on its own unit")
    frozen_requests = _frozen_requests(recipe, frozen_requests)
    _frozen_requests(candidate_recipe, frozen_requests)
    requests_digest = request_digest(recipe, frozen_requests)
    speculative = is_speculative(recipe) or is_speculative(candidate_recipe)
    steps_floor_source = None
    if steps_floor_record is not None:
        if not speculative:
            raise ServingFloorMismatch("a steps/s floor cannot gate a non-speculative comparison")
        require_kernel_epoch(kernel_epoch, steps_floor_record.get("kernel_epoch"))
        steps_floor_record = _validate_steps_floor(steps_floor_record, recipe, frozen_requests,
                                                   instrument=instrument, pairs=pairs)
        steps_floor_source = "explicit_steps_floor_record"
    elif speculative and floor_pct is not None and isinstance(floor_record, dict):
        # The calibration row (matched: sealed) carries its own steps/s A/A over the same
        # launches; derive the steps/s bar from THAT block (never from its tok/s
        # floor_pct). A row that predates SL-2 or could not state steps fails closed.
        try:
            steps_floor_record = steps_floor_row(recipe, floor_record,
                                                 frozen_requests=frozen_requests,
                                                 instrument=instrument, pairs=pairs)
            steps_floor_source = "derived_from_floor_record_steps_aa"
        except ServingFloorMismatch:
            steps_floor_record = None
    if floor_request_digest != (requests_digest if floor_pct is not None else None):
        raise ServingFloorMismatch("serving floor does not identify these exact request bytes")
    if (anchor_resolved_recipe is None) != (candidate_resolved_recipe is None):
        raise RecipeError("resolved comparison requires both original arm launches")
    a_options = _resolved_launch_options(recipe, anchor_build, port, anchor_resolved_recipe)
    c_options = _resolved_launch_options(candidate_recipe, candidate_build, port, candidate_resolved_recipe)
    if futility is not None and not (matched and floor_pct is not None
                                     and futility.bar_pct == floor_pct):
        raise RecipeError("futility looks need the matched instrument and its own floor as the bar")
    measurement_plan = (None if not matched else _matched_plan(pairs) if futility is None
                        else _matched_plan(pairs, futility=futility.plan()))
    stop_look = [None]
    if arm_order not in (None, LEGACY_ORDER_ANCHOR_FIRST, LEGACY_ORDER_RANDOMIZED):
        raise RecipeError("unknown legacy arm order")
    if matched and (arm_order is not None or arm_order_seed is not None):
        raise RecipeError("matched serving owns its frozen order; no legacy arm order applies")
    legacy_order_plan = None
    if not matched:
        heavy = longctx is not None or prefill_heavy(frozen_requests)
        if heavy and arm_order == LEGACY_ORDER_ANCHOR_FIRST:
            raise RecipeError("a prefill-heavy legacy comparison may not fix anchor-first order")
        if heavy or arm_order == LEGACY_ORDER_RANDOMIZED:
            legacy_order_plan = _legacy_order_plan(pairs, seed=arm_order_seed)
            legacy_order_plan["reason"] = "prefill_heavy" if heavy else "requested"
        elif arm_order_seed is not None:
            raise RecipeError("an arm-order seed needs a randomized legacy order")
    if matched:
        frame = _matched_frame(recipe, anchor_resolved_recipe, frozen_requests)
        other = _matched_frame(candidate_recipe, candidate_resolved_recipe, frozen_requests)
        if keep_grade:
            # The runtime dimension legitimately moves the recipe hash, environment or
            # topology; everything else in the frame (requests, backend, model, drafter)
            # must still match. RuntimeArmPair.validate proved the sole difference.
            runtime_fields = ("recipe_hash", "environment", "topology_prefix")
            frame_rest = {k: v for k, v in frame.items() if k not in runtime_fields}
            if frame_rest != {k: v for k, v in other.items() if k not in runtime_fields}:
                raise ServingFloorMismatch("keep-grade runtime arms differ beyond their runtime dimension")
        elif frame != other:
            raise ServingFloorMismatch("matched source arms differ beyond their source/build treatment")
        if floor_pct is not None:
            if not isinstance(floor_record, dict):
                raise ServingFloorMismatch("matched comparison requires its original v2 floor, not a scalar")
            _validate_matched_floor(floor_record, recipe, frozen_requests, pairs,
                                    resolved=anchor_resolved_recipe)
            if floor_record["floor_pct"] != floor_pct:
                raise ServingFloorMismatch("matched floor scalar differs from its original record")
        elif floor_record is not None:
            raise ServingFloorMismatch("uncalibrated matched comparison cannot carry an unused floor")
    if frozen_requests is not None:
        a_options["frozen_requests"] = c_options["frozen_requests"] = frozen_requests
    if longctx is not None:
        a_options["longctx"] = c_options["longctx"] = longctx
    belief_inputs = None
    belief_error = None
    try:
        from . import serving_beliefs
        belief_inputs = serving_beliefs.prepare(
            recipe, anchor=anchor_resolved_recipe, candidate=candidate_resolved_recipe,
            anchor_build=anchor_build, candidate_build=candidate_build,
            frozen_requests=frozen_requests, pairs=pairs,
            **({"candidate_recipe": candidate_recipe, "runtime_pair": runtime_pair}
               if runtime_pair is not None else {}),
            **({"measurement_plan": measurement_plan} if matched else {}))
    except Exception as exc:
        belief_error = f"{type(exc).__name__}: {exc}"[:256]
    a_runs, c_runs = [], []
    # Per-launch residency evidence, one record per server launch, per arm. Written by
    # `_measure_once`; a launch it could not sample lands here as `unproven` and a launch
    # it sampled as non-resident never gets here at all -- it raises.
    a_residency: list[dict] = []
    c_residency: list[dict] = []
    # SL-2: per-launch estimated target steps/s, index-aligned with a_runs/c_runs. Reporting only.
    a_steps: list[dict] = []
    c_steps: list[dict] = []
    next_launch = [0]
    reschedules = [0]
    invalid_history = []
    launch_membership = []

    def resume_original():
        if reschedules[0]:
            raise RuntimeError("original comparison reschedule already consumed")
        reschedules[0] += 1
        return complete()

    def complete():
        nonlocal belief_error
        for pair_index in range(pairs):
            if (futility is not None and pair_index and len(a_runs) == len(c_runs) == pair_index
                    and (look := futility(a_runs, c_runs))["decision"] == "futile"):
                stop_look[0] = look
                break
            arms = {"anchor": (recipe, anchor_build, a_options, a_runs, a_residency, a_steps),
                    "candidate": (candidate_recipe, candidate_build, c_options, c_runs,
                                  c_residency, c_steps)}
            order = (measurement_plan["orders"][pair_index] if matched
                     else legacy_order_plan["orders"][pair_index] if legacy_order_plan
                     else ("anchor", "candidate"))
            for position, arm in enumerate(order):
                arm_recipe, build, options, runs, records, steps = arms[arm]
                ordinal = 2 * pair_index + position
                if ordinal < next_launch[0]:
                    continue
                records_before = len(records)
                try:
                    runs.append(_measure_once(arm_recipe, build, port, evidence=records,
                                              target_sample_steps=steps, **options))
                    if matched:
                        launch_membership.append({"ordinal": ordinal, "pair_index": pair_index,
                            "arm": arm, "arm_sample_index": len(runs) - 1,
                            "residency_sha256": _digest(records[records_before:])})
                    next_launch[0] += 1
                except MeasurementInvalid as exc:
                    # This attempt is invalid, never a null. Only the explicit
                    # same-tail continuation may preserve its completed valid arms.
                    exc.record = {"schema": "epyc.autokernel.serving_invalid_comparison.v1",
                        "status": "measurement_invalid", "failed_arm": arm,
                        "pair_index": pair_index, "pairs_requested": pairs,
                        "invalid_arm": exc.record, "request_digest": requests_digest,
                        "anchor_resolved_recipe": anchor_resolved_recipe.to_dict(),
                        "candidate_resolved_recipe": candidate_resolved_recipe.to_dict(),
                        "anchor_raw_samples": a_runs, "candidate_raw_samples": c_runs,
                        "anchor_residency": a_residency, "candidate_residency": c_residency,
                        "runtime_pair": None if runtime_pair is None else runtime_pair.to_dict(),
                        "reschedule": "original in-memory continuation only; no restart replay"}
                    if matched:
                        exc.record.update(schema="epyc.autokernel.serving_invalid_comparison.v2",
                            measurement_plan=measurement_plan, failed_ordinal=ordinal,
                            launch_membership=launch_membership,
                            floor_sha256=None if floor_record is None else floor_record["content_sha256"])
                    exc.record = json.loads(json.dumps(exc.record))
                    # Retained in the immutable invalid attempt above, not silently
                    # included among the final valid launch vector's evidence.
                    del records[records_before:]
                    invalid_history.append({"failed_arm": arm, "pair_index": pair_index,
                        "invalid_record_sha256": hashlib.sha256(json.dumps(
                            exc.record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()})
                    if not reschedules[0]:
                        exc.reschedule = resume_original
                    raise
                except ServerDied as exc:
                    exc.record = {"schema": "epyc.autokernel.serving_failed_comparison.v1",
                        "status": "bench_failed", "failed_arm": arm,
                        "pair_index": pair_index, "pairs_requested": pairs,
                        "failed_launch": dict(exc.record), "request_digest": requests_digest,
                        "anchor_resolved_recipe": anchor_resolved_recipe.to_dict(),
                        "candidate_resolved_recipe": candidate_resolved_recipe.to_dict(),
                        "anchor_raw_samples": a_runs, "candidate_raw_samples": c_runs,
                        "anchor_residency": a_residency, "candidate_residency": c_residency,
                        "runtime_pair": None if runtime_pair is None else runtime_pair.to_dict()}
                    if matched:
                        exc.record.update(schema="epyc.autokernel.serving_failed_comparison.v2",
                            measurement_plan=measurement_plan, failed_ordinal=ordinal,
                            launch_membership=launch_membership,
                            floor_sha256=None if floor_record is None else floor_record["content_sha256"])
                    exc.record = json.loads(json.dumps(exc.record))
                    raise
        a_med, c_med = statistics.median(a_runs), statistics.median(c_runs)
        effect = c_med / a_med - 1.0
        decisive = None if floor_pct is None else (abs(effect) * 100.0 >= floor_pct)
        steps_view = _target_steps_comparison(a_steps, c_steps)
        gate = None
        if speculative:
            tok_s_decisive = decisive
            gate = _speculative_gate(steps_view, steps_floor_record, effect, floor_pct)
            gate["steps_floor_source"] = steps_floor_source
            decisive = gate["decisive"]
            # FAIL-CLOSED ON REGRESSIONS TOO: a decisive regression on EITHER metric is a
            # decisive regression of the row, whatever the steps/s gate could or could not
            # establish (no steps floor, unavailable steps, sign disagreement). The row's
            # `verdict_effect` carries the regressing effect, so every reader that tests
            # `decisive and effect < 0` through `verdict_effect` sees it.
            steps_regressed = gate["steps_decisive"] is True and gate["effect"] < 0
            tok_regressed = tok_s_decisive is True and effect < 0
            gate["regression"] = steps_regressed or tok_regressed
            gate["regression_basis"] = [name for name, hit in (
                ("steps_s", steps_regressed), ("tok_s", tok_regressed)) if hit]
            if gate["regression"]:
                decisive = True
                verdict_effect = min(e for e, hit in ((gate["effect"], steps_regressed),
                                                      (effect, tok_regressed)) if hit)
            elif decisive is True:
                verdict_effect = gate["effect"]
            else:
                verdict_effect = effect
            gate["verdict_effect"] = verdict_effect
        out = {"schema": "epyc.autokernel.serving_ab.v1", "recipe": recipe.name,
                # The recipe is part of the artifact, so its identity travels with the number:
                # a reader (or a gate) can tell whether this row and the floor it was judged
                # against were even produced under the same launch conditions (R23-59).
                "recipe_hash": recipe.recipe_hash, "recipe_env": dict(recipe.env or {}),
                "kernel_epoch": kernel_epoch,
                "recipe_describe": recipe.describe(),
                "metric": recipe.metric, "np": recipe.np, "pairs": pairs,
                "anchor_tok_s": a_med, "candidate_tok_s": c_med,
                "effect": effect, "effect_pct": effect * 100.0,
                # The unit the EFFECT was measured in, and the unit of the bar it was
                # judged against. Written even when they agree: a reader must never have
                # to infer which dispersion a verdict was decided against (R23-55).
                "effect_unit": COMPARE_EFFECT_UNIT, "floor_unit": floor_unit,
                "noise_floor_pct": floor_pct, "decisive": decisive,
                "anchor_samples": a_runs, "candidate_samples": c_runs,
                # Reporting only -- no decision rule reads these (see `_spread`).
                "anchor_spread": _spread(a_runs), "candidate_spread": _spread(c_runs),
                # PROVENANCE, not a decision input: no gate reads these. The row states
                # whether its own launches were shown to run on the device, so a later
                # reader never has to assume it -- and cannot be handed a tuple invented
                # after the fact, which is the one thing no re-analysis can supply.
                "residency": _residency_fold(a_residency + c_residency),
                "anchor_residency": a_residency, "candidate_residency": c_residency,
                # SL-2: target steps/s BESIDE the tok/s effect. For a speculative
                # comparison `gate` (below) decides on it; otherwise reporting only.
                "target_sample_steps_est": steps_view}
        if gate is not None:
            out.update(gate=gate, gate_metric=gate["metric"], tok_s_decisive=tok_s_decisive,
                       regression=gate["regression"], verdict_effect=verdict_effect)
        if legacy_order_plan is not None:
            out["arm_order_plan"] = legacy_order_plan
        if matched:
            out.update(schema="epyc.autokernel.serving_ab.v2",
                       measurement_plan=measurement_plan, launch_membership=launch_membership,
                       floor_sha256=None if floor_record is None else floor_record["content_sha256"])
        if requests_digest is not None:
            out.update(request_digest=requests_digest, floor_request_digest=floor_request_digest)
        if futility is not None:
            out.update(pairs_run=len(a_runs), stop_reason=None)
            if stop_look[0] is not None:
                # A futile stop is a NULL: never decisive, never a regression, never a keep.
                out.update(stop_reason="futility", futility_stop=stop_look[0], decisive=False)
                if gate is not None:
                    gate.update(decisive=False, regression=False, verdict_effect=effect)
                    out.update(regression=False, verdict_effect=effect)
        if runtime_pair is not None:
            out.update(schema="epyc.autokernel.serving_runtime_ab.v1",
                       runtime_pair=runtime_pair.to_dict(),
                       candidate_recipe_hash=candidate_recipe.recipe_hash,
                       admission=("keep_grade_matched_serving_floor" if keep_grade else
                                  "observation_only_original_strict_evidence_unavailable"))
        if invalid_history:
            out["rescheduled_invalid_arms"] = list(invalid_history)
        if belief_inputs is not None:
            try:
                out["belief_capture"] = serving_beliefs.finish(out, belief_inputs)
            except Exception as exc:
                belief_error = f"{type(exc).__name__}: {exc}"[:256]
        if belief_error is not None:
            out["belief_capture_error"] = belief_error
        return out

    return complete()


# ---------------------------------------------------------------------------
# OUTLIER GUARD for the matched A/A floor (AKX-FLOOR-REMEASURE-1). `calibrate_floor`'s
# matched branch had no trimming and no degraded-host guard: one 5.5-minute degraded
# block during a 24-pair A/A inflated Q38FN's floor from ~0.65% to 6.528%, and residency
# records explicitly say ordinary load/PSI are "diagnostic, not blockers" -- so nothing
# in the per-launch serving path itself would ever refuse a degraded launch. Honest-but-
# fallible threat model: the response to a flagged pair is RE-MEASURE, bounded, never a
# silent drop -- a floor must never get SMALLER by quietly discarding inconvenient data.
#
# SELECTION BIAS (review correction, Codex Astra, 2026-10-07): the first revision of
# this guard excluded/replaced a pair because ITS OWN |effect| was a MAD outlier. That
# is backwards -- a pair's own effect being unusual is exactly the thing a floor exists
# to characterize, so replacing it on that basis alone biases the floor LOW and can
# admit real noise as if it were a kernel effect. A pair is now excluded or replaced
# ONLY on INDEPENDENT evidence that ITS OWN launch was compromised -- never on the
# magnitude of what it measured. A MAD outlier with no such evidence is KEPT in the
# floor untouched and reported as a diagnostic (`unexplained_outliers`, `suspect`),
# so an operator can choose to file a REMEASURE_REQUEST rather than have the guard
# decide FOR them from the number alone.
# ---------------------------------------------------------------------------

#: The v2, evidence-based outlier-guard schema/semantics tag (see the correction note
#: above). `run._carry_forward_floor` (B) only counts a floor as "guarded" when BOTH
#: match -- a v1 (MAD-driven) guard record is treated as unguarded.
OUTLIER_GUARD_SCHEMA_V2 = "epyc.autokernel.serving_floor_outlier_guard.v2"
OUTLIER_GUARD_EVIDENCE_BASED = "evidence_based"

#: Modified z-score threshold (Iglewicz & Hoaglin 1993) a pair's |effect| must exceed,
#: against the OTHER pairs' own median-absolute-deviation, to be flagged as a
#: DIAGNOSTIC (`unexplained_outliers`) -- never, on its own, grounds for exclusion.
OUTLIER_MAD_K = 5.0
#: At most this many EVIDENCE-BACKED pairs may be re-measured in one calibration. More
#: than this many is not "a few compromised launches"; it is refused outright,
#: unmeasured.
MAX_OUTLIER_REPLACEMENT_PAIRS = 6
#: After the bounded re-measurement pass, more than this many EVIDENCE-BACKED pairs
#: still flagged means the host did not recover DURING this calibration -- refuse
#: rather than file a floor built on it (persistence, not a point-in-time glitch, the
#: same two-sample discipline `_carry_forward_floor`'s DS41-C79 excursion check already
#: applies elsewhere).
OUTLIER_PERSISTENT_REFUSAL_LIMIT = 2

#: The per-launch evidence sources this guard actually reads, named so a reader of a
#: sealed floor row can see exactly what was checked without reading the code. ONLY
#: fields the serving harness already records about a launch's OWN window,
#: independent of the throughput number it measured:
#:   * `cpu_lifecycle_invalid` -- `measurement_validity.status == "invalid"`, the same
#:     CPU affinity/identity contradiction the per-launch serving path already treats
#:     as a hard invalidity (`residency.cpu_lifecycle_invalidity`).
#:   * `gpu_clock_unstable` -- `clock_stable is False` (`sclk_min_mhz != sclk_max_mhz`):
#:     the GPU's own clock governor moved during the launch window. Under a ratified
#:     `clock_policy` band, the same code means the request phase failed that band.
#: PSI and non-target-activity census fields exist in the residency/cpu_lifecycle
#: record but carry NO established threshold anywhere in this codebase --
#: `residency.cpu_lifecycle_invalidity`'s own docstring is explicit that "no pressure,
#: load, process name...is a veto" -- so they are deliberately NOT used here.
#: Inventing a threshold for this guard would be exactly the selection-bias defect it
#: exists to avoid, aimed at the host's ambient state instead of the measured number.
OUTLIER_EVIDENCE_SOURCES = ("cpu_lifecycle_invalid", "gpu_clock_unstable")


def _pair_effects_pct(anchor: Sequence[float], candidate: Sequence[float]) -> list[float]:
    """|effect| per pair, percent -- the per-PAIR analogue of the floor's own statistic
    (`_matched_summary`'s resampled median effect), reported as a DIAGNOSTIC only (see
    `OUTLIER_MAD_K`)."""
    return [abs(c / a - 1.0) * 100.0 for a, c in zip(anchor, candidate)]


def _mad_outlier_pairs(effects: Sequence[float], *, k: float = OUTLIER_MAD_K) -> list[int]:
    """Indices of `effects` that are robust outliers against the OTHER pairs' own
    median, via the median-absolute-deviation modified z-score: 0.6745*(x-median)/MAD,
    flagged past `k`. A degenerate MAD (every pair identical) flags nothing -- there is
    no scale to divide by, and that is a suspiciously clean host, not an outlier.

    DIAGNOSTIC ONLY: this is never, on its own, grounds to exclude or replace a pair
    (see the module-level selection-bias note above). Its callers route the result
    into `unexplained_outliers`/`suspect`, not into exclusion."""
    if len(effects) < 2:
        return []
    med = statistics.median(effects)
    mad = statistics.median([abs(e - med) for e in effects])
    if mad <= 0:
        return []
    return [i for i, e in enumerate(effects) if abs(0.6745 * (e - med) / mad) > k]


def _independent_evidence(record: Mapping,
                          policy: clock_policy.ClockPolicy | None = None) -> str | None:
    """One evidence code (`OUTLIER_EVIDENCE_SOURCES`) for a single launch's residency
    record if it carries independent proof of a compromised launch, else `None`.
    Never derived from the measured throughput value itself."""
    if not isinstance(record, Mapping):
        return None
    validity = record.get("measurement_validity")
    if isinstance(validity, Mapping) and validity.get("status") == "invalid":
        return "cpu_lifecycle_invalid"
    if clock_policy.launch_is_unstable(record, clock_policy.load() if policy is None else policy):
        return "gpu_clock_unstable"
    return None


def _evidence_pairs(anchor_windows: Sequence[Mapping], candidate_windows: Sequence[Mapping],
                    policy: clock_policy.ClockPolicy | None = None) -> dict[int, str]:
    """`{pair_index: evidence_code}` for every pair whose anchor OR candidate launch
    carries independent evidence of a compromised launch."""
    # One policy per pass, so every launch is judged by the same rule.
    policy = clock_policy.load() if policy is None else policy
    flagged: dict[int, str] = {}
    for windows in (anchor_windows, candidate_windows):
        for i, record in enumerate(windows):
            if i in flagged:
                continue
            code = _independent_evidence(record, policy)
            if code is not None:
                flagged[i] = code
    return flagged


def _apply_outlier_guard(recipe: Recipe, build_dir: Path, port: int, options: dict,
                         plan: dict, values: dict, windows: dict,
                         should_stop=None, steps: dict | None = None,
                         on_refuse=None) -> dict:
    """Exclude/bounded-remeasure ONLY the pairs with INDEPENDENT evidence of a
    compromised launch, and (if still contaminated) REFUSE the calibration. A pair
    flagged ONLY by its own |effect| (no evidence) is left completely untouched and
    reported as a diagnostic (see the module-level selection-bias note).

    Mutates `values`/`windows` IN PLACE for every successfully replaced pair, so the
    summary computed after this call sees only the surviving/replaced pairs -- never a
    trimmed-down count, so `calibration_pairs`/`process_launches` keep their existing
    meaning untouched.

    Returns the `outlier_guard` record the floor row carries (a new, optional field: a
    reader or `_validate_matched_floor` that does not know it is unaffected, and an
    older floor on disk that lacks it is simply a floor written before this guard
    existed, not a malformed one).
    """
    anchor, candidate = values["anchor"], values["candidate"]
    n = len(anchor)
    policy = clock_policy.load()

    def evaluate():
        effects = _pair_effects_pct(anchor, candidate)
        evidence = _evidence_pairs(windows["anchor"], windows["candidate"], policy)
        mad = set(_mad_outlier_pairs(effects))
        return effects, evidence, mad

    effects, evidence, mad_flagged = evaluate()
    initial_evidence = sorted(evidence)
    excluded = [{"pair_index": i, "reason": evidence[i],
                "anchor_tok_s": anchor[i], "candidate_tok_s": candidate[i],
                "effect_pct": round(effects[i], 3)} for i in initial_evidence]
    if len(initial_evidence) > MAX_OUTLIER_REPLACEMENT_PAIRS:
        if on_refuse is not None:
            on_refuse("outlier_guard_budget_exceeded", initial_evidence)
        raise HostDegradedDuringCalibration(
            f"host degraded during floor calibration: {len(initial_evidence)} of {n} A/A "
            f"pairs carry independent evidence of a compromised launch "
            f"({sorted(set(evidence.values()))}), exceeding the "
            f"{MAX_OUTLIER_REPLACEMENT_PAIRS}-pair bounded replacement budget. "
            f"Re-measure once the host is quiet; refusing rather than filing a floor "
            f"built on a degraded host.")
    replaced = []
    for i in initial_evidence:
        order = plan["orders"][i]
        fresh_values: dict[str, float] = {}
        fresh_windows: dict[str, list] = {"anchor": [], "candidate": []}
        fresh_steps: dict[str, list] = {"anchor": [], "candidate": []}
        for arm in order:
            if should_stop is not None and should_stop():
                raise ActorStopped("stop requested before serving-floor calibration launch")
            fresh_values[arm] = _measure_once(recipe, build_dir, port,
                                              evidence=fresh_windows[arm],
                                              **({"target_sample_steps": fresh_steps[arm]}
                                                 if steps is not None else {}), **options)
        # The launch being replaced is the evidence a later refusal must still show.
        windows.setdefault("superseded", []).append(
            {"pair_index": i, "reason": evidence[i],
             "anchor": windows["anchor"][i], "candidate": windows["candidate"][i],
             "anchor_tok_s": anchor[i], "candidate_tok_s": candidate[i]})
        anchor[i], candidate[i] = fresh_values["anchor"], fresh_values["candidate"]
        windows["anchor"][i] = fresh_windows["anchor"][0] if fresh_windows["anchor"] else {}
        windows["candidate"][i] = fresh_windows["candidate"][0] if fresh_windows["candidate"] else {}
        if steps is not None:
            # SL-2: the steps/s A/A must describe the SAME launches as the tok/s one.
            # A launch that stated nothing leaves the list short, so the block reports
            # `unavailable` rather than pairing a replaced tok/s with a stale steps/s.
            for arm in ("anchor", "candidate"):
                if i < len(steps[arm]):
                    steps[arm][i] = fresh_steps[arm][0] if fresh_steps[arm] else {}
        replaced.append(i)
    final_effects, final_evidence, final_mad = evaluate()
    still_flagged = sorted(final_evidence)
    if replaced and len(still_flagged) > OUTLIER_PERSISTENT_REFUSAL_LIMIT:
        if on_refuse is not None:
            on_refuse("outlier_guard_persistent_evidence", still_flagged)
        raise HostDegradedDuringCalibration(
            f"host degraded during floor calibration: {len(still_flagged)} of {n} A/A "
            f"pairs still carry independent evidence of a compromised launch after "
            f"re-measuring {len(replaced)} flagged pair(s), exceeding the "
            f"{OUTLIER_PERSISTENT_REFUSAL_LIMIT}-pair persistence bound. The host did "
            f"not recover during this calibration; re-measure once it is quiet.")
    # Diagnostics only, from the FINAL (post-remeasurement) data: a MAD outlier with no
    # corroborating evidence is NEVER excluded or replaced -- it stays in the floor
    # exactly as measured, and is surfaced so an operator can decide, not the guard.
    unexplained = sorted(final_mad - set(final_evidence))
    unexplained_outliers = [{"pair_index": i, "effect_pct": round(final_effects[i], 3),
                             "anchor_tok_s": anchor[i], "candidate_tok_s": candidate[i]}
                            for i in unexplained]
    band = {"clock_policy": policy.describe()} if policy.is_band else {}
    return {**band, "schema": OUTLIER_GUARD_SCHEMA_V2, "applied": True,
            "semantics": OUTLIER_GUARD_EVIDENCE_BASED,
            "mad_k": OUTLIER_MAD_K, "max_replacement_pairs": MAX_OUTLIER_REPLACEMENT_PAIRS,
            "persistent_refusal_limit": OUTLIER_PERSISTENT_REFUSAL_LIMIT,
            "evidence_sources": list(OUTLIER_EVIDENCE_SOURCES),
            "initial_evidence_pair_indices": initial_evidence,
            "replaced_pair_indices": replaced,
            "final_evidence_pair_indices": still_flagged,
            "excluded": excluded,
            "unexplained_outliers": unexplained_outliers,
            "suspect": bool(unexplained_outliers)}


def _persist_refused_partial(partial_store, recipe: Recipe, *, frozen_requests, instrument,
                             pairs, samples: int, plan: dict, values: dict, windows: dict,
                             steps: dict | None, started_at: float, refusal: str,
                             flagged: Mapping | Sequence = (), selfcheck=None) -> Path | None:
    """Keep the evidence of a REFUSED matched calibration. Never a floor: the file is named
    `serving-floor.<key>...refused-partial.json` (not `.json`-terminated as a floor), carries
    its own schema, and `floor_path`/`load_floor` can never resolve to it. Best-effort: a
    write failure must not mask the refusal being raised."""
    if partial_store is None:
        return None
    try:
        base = floor_path(partial_store, recipe, frozen_requests=frozen_requests,
                          instrument=instrument, pairs=pairs)
        # Stamped: a retry that is refused again must not erase the earlier evidence.
        path = base.with_name(f"{base.name[:-len('.json')]}.{time.time_ns()}.refused-partial.json")
        n = len(values["anchor"])
        record = {"schema": "epyc.autokernel.serving_floor_refused_partial.v1",
                  "is_floor": False, "refusal": refusal,
                  "recipe": recipe.name, "recipe_hash": recipe.recipe_hash,
                  "samples_requested": samples,
                  "wall_clock": {"calibration_started_at": started_at,
                                 "refused_at": time.time()},
                  "reference_pair_indices": list(range(n)),
                  "flagged_pair_indices": sorted(flagged),
                  "calibration_plan": plan,
                  "anchor_samples": list(values["anchor"]),
                  "candidate_samples": list(values["candidate"]),
                  "anchor_residency": list(windows["anchor"]),
                  "candidate_residency": list(windows["candidate"]),
                  "superseded_residency": list(windows.get("superseded", ())),
                  "residency": _residency_fold(list(windows["anchor"]) + list(windows["candidate"])),
                  "target_sample_steps": steps}
        if selfcheck is not None:
            record["selfcheck_verdict"] = str(getattr(selfcheck, "verdict", ""))
            record["selfcheck_reasons"] = list(getattr(selfcheck, "reasons", ()))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(record, indent=1, sort_keys=True, default=str))
        os.replace(tmp, path)
        return path
    except Exception as exc:
        print(f"refused-partial evidence NOT written: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def _with_calibration_stderr_log(fn):
    """Every calibration launch keeps its stderr tail for a failure record."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _calibration_stderr_log():
            return fn(*args, **kwargs)
    return wrapper


@_with_calibration_stderr_log
def calibrate_floor(recipe: Recipe, build_dir: Path, *, samples: int, port: int = 18311,
                    resolved_recipe=None, frozen_requests=None,
                    instrument=LEGACY_INSTRUMENT, pairs=None, longctx=None,
                    should_stop=None, partial_store=None, kernel_epoch=None) -> dict:
    """A/A the serving metric `samples` times on ONE build: the run-to-run spread IS the
    noise floor a keep must clear. floor = p95 of |pairwise effect| against the median,
    reported at a few sample counts so a keep at N pairs is judged against the N-pair bar."""
    if should_stop is None:
        def should_stop():
            return False
    frozen_requests = _frozen_requests(recipe, frozen_requests)
    options = _resolved_launch_options(recipe, build_dir, port, resolved_recipe)
    if frozen_requests is not None:
        options["frozen_requests"] = frozen_requests
    if longctx is not None:
        options["longctx"] = longctx
    if _instrument(instrument, pairs):
        if type(samples) is not int or not MATCHED_CALIBRATION_PAIRS <= samples <= 256:
            raise RecipeError("matched calibration requires 24–256 independent A/A pairs (two launches each)")
        frame = _matched_frame(recipe, resolved_recipe, frozen_requests)
        plan = _matched_plan(samples)
        values = {"anchor": [], "candidate": []}
        windows = {"anchor": [], "candidate": []}
        steps = {"anchor": [], "candidate": []}
        started_at = time.time()

        def on_refuse(reason, flagged, selfcheck=None):
            _persist_refused_partial(
                partial_store, recipe, frozen_requests=frozen_requests,
                instrument=instrument, pairs=pairs, samples=samples, plan=plan,
                values=values, windows=windows, steps=steps, started_at=started_at,
                refusal=reason, flagged=flagged, selfcheck=selfcheck)
        for order in plan["orders"]:
            for arm in order:
                if should_stop():
                    raise ActorStopped("stop requested before serving-floor calibration launch")
                values[arm].append(_measure_once(recipe, build_dir, port,
                                   evidence=windows[arm], target_sample_steps=steps[arm],
                                   **options))
        outlier_guard = _apply_outlier_guard(recipe, build_dir, port, options,
                                             plan, values, windows,
                                             should_stop=should_stop, steps=steps,
                                             on_refuse=on_refuse)
        # AKX-AUTO-4: a contiguous degraded block (a level shift both arms share) is
        # invisible to the per-pair evidence guard above; refuse it like any other
        # host-degraded calibration rather than file the inflated floor.
        selfcheck = floor_selfcheck.assess_floor(values["anchor"], values["candidate"])
        if selfcheck.verdict == floor_selfcheck.REJECT_DEGRADED_BLOCK:
            on_refuse("degraded_block", _evidence_pairs(windows["anchor"], windows["candidate"]),
                      selfcheck)
            raise HostDegradedDuringCalibration(
                f"host degraded during floor calibration: {selfcheck.reasons[0]}. "
                f"Re-measure once the host is quiet; refusing rather than filing a "
                f"floor built on a degraded block [AKX-AUTO-4].")
        row = {"schema": "epyc.autokernel.serving_floor.v2", "instrument": instrument,
               "kernel_epoch": kernel_epoch,
               "recipe": recipe.name, "recipe_hash": recipe.recipe_hash,
               "recipe_env": dict(recipe.env or {}), "recipe_describe": recipe.describe(),
               "metric": recipe.metric, "np": recipe.np,
               "request_digest": request_digest(recipe, frozen_requests),
               "estimator": MATCHED_ESTIMATOR, "unit": CALIBRATION_UNIT,
               # `n` is the sample count the floor was estimated from, under its own name
               # so no reader has to know which of this schema's count fields is the n.
               # A floor estimated from an extreme order statistic at n=10 carries no
               # usable precision (R23-61), so a floor that cannot state its n must not
               # gate -- `write_floor` refuses one that cannot.
               "n": samples,
               "headline_admissibility": headline_admissibility.contract(),
               "comparison_pairs": pairs, "calibration_pairs": samples,
               "process_launches": 2 * samples, "order_algorithm": MATCHED_ORDER,
               "calibration_plan": plan, "frame": frame,
               "baseline_resolved_recipe": resolved_recipe.to_dict(),
               "anchor_samples": values["anchor"], "candidate_samples": values["candidate"],
               "anchor_residency": windows["anchor"], "candidate_residency": windows["candidate"],
               "residency": _residency_fold(windows["anchor"] + windows["candidate"]),
               "outlier_guard": outlier_guard,
               # Top-level, not just nested, so a reader (and `run._carry_forward_floor`
               # (B)) never has to know the outlier_guard schema to see this: `True`
               # means an unexplained MAD-outlier A/A pair was KEPT in the floor with no
               # independent evidence it was compromised -- file a REMEASURE_REQUEST.
               "suspect": outlier_guard["suspect"],
               **_matched_summary(values["anchor"], values["candidate"], pairs),
               # SL-2: the steps/s A/A over the same launches, INSIDE the seal. A steps/s
               # floor is derived from it only by `steps_floor_row`.
               "target_sample_steps_est": _target_steps_matched_calibration(
                   steps["anchor"], steps["candidate"], pairs)}
        row["content_sha256"] = _digest(row)
        return row
    launch_residency: list[dict] = []
    launch_steps: list[dict] = []
    runs = []
    for _ in range(samples):
        if should_stop():
            raise ActorStopped("stop requested before serving-floor calibration launch")
        runs.append(_measure_once(recipe, build_dir, port, evidence=launch_residency,
                                  target_sample_steps=launch_steps, **options))
    # `floor_pct` IS this arm's p95 deviation from its own median -- taken from `_spread`
    # so the floor and the per-arm spread reported by `compare` can never drift apart.
    sp = _spread(runs)
    out = {"schema": "epyc.autokernel.serving_floor.v1", "recipe": recipe.name,
            "kernel_epoch": kernel_epoch,
            "recipe_hash": recipe.recipe_hash, "recipe_env": dict(recipe.env or {}),
            "recipe_describe": recipe.describe(),
            "metric": recipe.metric, "np": recipe.np, "samples": samples,
            # The unit is DERIVED from the harness that just ran, not configured: every
            # sample above is its own server launch, so this dispersion is between
            # PROCESSES. An arm-unit floor would be ~13x tighter and would size an
            # experiment 1200-fold wrong (R23-55).
            "unit": CALIBRATION_UNIT, "n": samples,
            "headline_admissibility": headline_admissibility.contract(),
            "median_tok_s": sp["median"], "floor_pct": sp["p95_dev_pct"],
            # How wide the bar itself is (R23-61). Descriptive; `write_floor` re-derives
            # it from `runs` and refuses a row whose stated interval disagrees.
            "floor_ci": floor_ci(runs) if len(runs) >= 2 else None,
            "runs": runs, "cv_pct": sp["cv_pct"], "spread": sp,
            # A floor is a bar every future keep is judged against, so the row records
            # whether the launches that DEFINED it were proven resident. `write_floor`
            # carries this to disk.
            "residency": _residency_fold(launch_residency),
            "launch_residency": launch_residency,
            # SL-2: the same A/A on target steps/s from the same launches.
            "target_sample_steps_est": _target_steps_calibration(launch_steps)}
    if frozen_requests is not None:
        out["request_digest"] = request_digest(recipe, frozen_requests)
    return out


# ---------------------------------------------------------------------------
# The floor FILE: keyed by recipe IDENTITY, not by recipe NAME.
#
# `serving-floor.<name>.json` is a name-keyed cache of a number that is only meaningful
# under one measured condition. Loading it by name alone is how a stale floor gets to
# judge a new condition without anyone being told. Everything below exists so that the
# recipe's identity is WRITTEN into the file and CHECKED when it is read back.
# ---------------------------------------------------------------------------

def floor_key(name: str) -> str:
    """The filesystem-safe, deterministic key `serving-floor.<key>.json` uses.

    A name that is already safe and bounded is used VERBATIM, so the shipped
    `serving-floor.qwen3.8-27b-q8-gpu-dflash2-np4.json` keeps exactly the path it has
    today. Anything else is sanitised AND suffixed with a digest OF THE ORIGINAL NAME:
    sanitising alone would map two different recipes onto one floor file, which is the
    very defect this module now refuses -- an env value like `/tmp/a b` reaches the name
    through `with_env`, and `_`-substitution on its own is not injective.
    """
    if not isinstance(name, str) or not name:
        raise RecipeError("recipe name is empty: a floor file cannot be keyed by it")
    if (len(name) <= FLOOR_KEY_MAX and not name.startswith(".")
            and all(ch in _FLOOR_SAFE_CHARS for ch in name)):
        return name
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    cleaned = "".join(ch if ch in _FLOOR_SAFE_CHARS else "_" for ch in name).lstrip(".")
    cleaned = cleaned[:FLOOR_KEY_MAX - len(digest) - 1] or "recipe"
    return f"{cleaned}-{digest}"


def floor_path(store: Path | str, recipe: Recipe, *, frozen_requests=None,
               instrument=LEGACY_INSTRUMENT, pairs=None) -> Path:
    """Where THIS recipe's serving floor lives. One place, so a reader and a writer can
    never disagree about the filename."""
    suffix = _floor_suffix(recipe, frozen_requests, instrument, pairs)
    return Path(store) / f"serving-floor.{floor_key(recipe.name)}{suffix}.json"


@dataclass(frozen=True)
class FloorReading:
    """A floor loaded FOR A GATE DECISION, with the provenance of its identity check.

    `provenance` is three-valued and every value is explicit, because "no floor" and
    "a floor whose provenance nobody checked" are different facts and only one of them
    is safe to grandfather:

      * ``verified``   -- the file carries this recipe's `recipe_hash`;
      * ``unverified`` -- the file predates identity stamping and carries no hash at all;
        it is USED (hard-failing would block the loop on every existing floor) but every
        record it touches is stamped so a reader can tell it apart. Recalibrate.
      * ``absent``     -- no floor file. Uncalibrated: both gate triggers stay blocked
        (R23-54) and `compare` returns `decisive: None`.

    A file whose hash DISAGREES is not a provenance value -- it raises.
    """
    floor_pct: float | None
    provenance: str
    path: Path
    row: dict = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        return self.provenance == "verified"

    @property
    def request_digest(self) -> str | None:
        return self.row.get("request_digest")

    @property
    def unit(self) -> str | None:
        """The unit this floor's dispersion was measured in, or None.

        None means the file cannot say -- it predates R23-55 or carries something that is
        not one of `FLOOR_UNITS`. None is NEVER filled in by inference: the two candidate
        answers differ by ~13x, so a guess is worth less than a refusal.
        """
        value = self.row.get("unit")
        return value if value in FLOOR_UNITS else None

    @property
    def legacy(self) -> bool:
        """True for a floor on disk that carries no admissible `unit`. Such a floor is
        READ (nothing on disk is rewritten) and REFUSED as a gate bar."""
        return self.provenance != "absent" and self.unit is None

    @property
    def n(self) -> int | None:
        """The sample count the floor was estimated from, or None when the file cannot
        say. `samples`/`calibration_pairs` are this schema's older names for it."""
        for key in ("n", "samples", "calibration_pairs"):
            value = self.row.get(key)
            if type(value) is int and value > 0:
                return value
        return None

    @property
    def ci(self) -> dict | None:
        """The floor's interval, or None when the file carries none (every floor written
        before R23-61a). A legacy floor states it as `floor_ci`; a matched (v2) floor as
        its sealed `interval`. Descriptive only: `gate_floor` does not read it."""
        for key in ("floor_ci", "interval"):
            value = self.row.get(key)
            if isinstance(value, Mapping) and value:
                return dict(value)
        return None

    def gate_floor(self, *, effect_unit: str) -> float | None:
        """This floor AS A GATE BAR for an effect measured in `effect_unit`, or raise.

        The ONE admission point: a legacy unit-less floor and a floor of another unit both
        refuse here, naming the file and both units. `None` (absent) passes through
        untouched -- uncalibrated already fails closed everywhere downstream.
        """
        if self.provenance == "absent" and self.floor_pct is None:
            return None
        check_unit(self.unit, effect_unit, path=self.path, what="serving floor")
        if self.n is None:
            raise FloorUnitMismatch(
                f"serving floor {self.path} does not state its `n`. A floor is an extreme "
                f"order statistic; at small n its point estimate carries no usable "
                f"precision (R23-61: the n=10 5th-95th pct spanned 4.200%-7.821%), so a "
                f"floor that cannot state its n must not gate. Recalibrate at n >= 24.")
        return self.floor_pct

    @property
    def residency_status(self) -> str:
        """`proven` only when the file says so. Absent evidence reads as `unproven`,
        never as proven -- the same fail-closed direction `provenance` takes."""
        block = self.row.get("residency") or {}
        return str(block.get("status") or RESIDENCY_UNPROVEN)


def _stamped_residency(block: object) -> dict:
    """The residency block a floor file carries, never absent and never invented."""
    if isinstance(block, Mapping) and block:
        return dict(block)
    return dict(_residency_fold(()),
                note="this floor carries no per-launch residency evidence: it was "
                     "calibrated before the serving path sampled (R23-60), or by a "
                     "harness that did not record it. Not a claim that it ran off the "
                     "device -- a statement that nothing proves it ran on one. "
                     "Recalibrate to obtain the proof; it cannot be added afterwards.")


def write_floor(store: Path | str, recipe: Recipe, row: Mapping, *,
                unit: str | None = None,
                conditions: Mapping | None = None, frozen_requests=None,
                instrument=LEGACY_INSTRUMENT, pairs=None) -> Path:
    """Persist a calibrated floor WITH the identity of the recipe it was calibrated under.

    THE ONE WRITER. `calibrate_floor` already returns `recipe_hash` / `recipe_describe` /
    `recipe`, but a returned dict proves nothing about what reached the disk -- and the
    file is the only thing a later run sees. This stamps them at top level, refuses a row
    produced by a DIFFERENT recipe (the copy-paste that would otherwise file one arm's
    A/A under another arm's name), and writes atomically so a crashed calibration cannot
    leave a half-written floor for a gate to read.

    `conditions` is free-form provenance for humans (host state, harness, timestamp); it
    is merged, never allowed to overwrite the identity keys.

    `unit` has NO default and must be stated by the caller (R23-55). It is not a formality:
    the same host on the same day reads sd 0.501% within a session and sd 2.793% between
    process launches, so a floor whose unit nobody recorded is a bar on an unknown
    question -- and the one time that was worked through end to end it under-sized an
    experiment 1200-fold. The caller states what its harness actually resampled; a row that
    already carries a unit must AGREE with it.
    """
    frozen_requests = _frozen_requests(recipe, frozen_requests)
    body = dict(row)
    canonical_headline_contract = headline_admissibility.contract()
    stated_headline_contract = body.get("headline_admissibility")
    if (stated_headline_contract is not None
            and stated_headline_contract != canonical_headline_contract):
        raise ServingFloorMismatch(
            "floor row carries a non-canonical headline admissibility contract")
    # v1 is not sealed, so the one writer supplies the required schema field for
    # callers constructed before S3-AKU-03. v2 must have carried it before sealing.
    if body.get("schema") != "epyc.autokernel.serving_floor.v2":
        body["headline_admissibility"] = canonical_headline_contract
    if unit not in FLOOR_UNITS:
        raise FloorUnitMismatch(
            f"refusing to write a floor for {recipe.name!r} with unit={unit!r}: every "
            f"floor record must state the unit its dispersion was measured in, one of "
            f"{FLOOR_UNITS}. A missing unit IS the defect (R23-55) -- `arm` and `process` "
            f"differ ~13x on this host (0.501% vs 2.793%) and picked the wrong sizing by "
            f"1200x once already. Pass the unit the harness actually resampled: "
            f"serving.calibrate_floor relaunches per sample, so its rows are "
            f"unit={CALIBRATION_UNIT!r}.")
    stamped_unit = body.get("unit")
    if stamped_unit is not None and stamped_unit != unit:
        raise FloorUnitMismatch(unit_refusal(
            stamped_unit if stamped_unit in FLOOR_UNITS else None, unit,
            path=recipe.name, what="floor row"))
    # `n` under its own name, from whichever count this schema actually recorded. A floor
    # that cannot state its n must not gate (R23-61), and the cheapest place to guarantee
    # it is the one writer -- it cannot be added after the fact.
    count = next((body[key] for key in ("n", "samples", "calibration_pairs")
                  if type(body.get(key)) is int and body[key] > 0), None)
    if count is None:
        raise FloorUnitMismatch(
            f"refusing to write a floor for {recipe.name!r} with no sample count: a floor "
            f"is an extreme order statistic and its precision is a function of `n`, so a "
            f"record that cannot state its n must not gate (R23-61). Write the row "
            f"`serving.calibrate_floor` returns, or state `n` explicitly.")
    if _instrument(instrument, pairs):
        _validate_matched_floor(body, recipe, frozen_requests, pairs)
    elif body.get("schema") == "epyc.autokernel.serving_floor.v2":
        raise ServingFloorMismatch("matched floor cannot overwrite a legacy floor")
    requests_digest = request_digest(recipe, frozen_requests)
    if body.get("request_digest") != requests_digest:
        raise ServingFloorMismatch("floor row does not identify the exact calibrated requests")
    if requests_digest is not None and body.get("recipe_hash") != recipe.recipe_hash:
        raise ServingFloorMismatch("explicit-request floor lacks its original recipe identity")
    stamped = body.get("recipe_hash")
    if stamped is not None and stamped != recipe.recipe_hash:
        raise ServingFloorMismatch(
            f"refusing to file this floor under {recipe.name!r}: the row was produced by "
            f"recipe_hash {stamped}, but the recipe writing it is {recipe.recipe_hash} "
            f"({recipe.describe()}). A floor filed under the wrong recipe is worse than "
            f"no floor -- it is a bar nobody will question.")
    if conditions:
        body["conditions"] = {**dict(body.get("conditions") or {}), **dict(conditions)}
    body["recipe"] = recipe.name
    body["recipe_hash"] = recipe.recipe_hash
    body["recipe_describe"] = recipe.describe()
    body["recipe_env"] = dict(recipe.env or {})
    # A floor whose provenance is silent reads as a floor whose provenance is fine. A row
    # with no residency block is stamped `unproven` EXPLICITLY -- it is not a claim that
    # the calibration ran on the CPU, it is a refusal to let the absence pass unremarked.
    body["residency"] = _stamped_residency(body.get("residency"))
    if body.get("schema") == "epyc.autokernel.serving_floor.v2":
        # A matched floor is SEALED by `content_sha256`, so its unit and n must already be
        # inside that digest. Stamping them here would put the two fields a gate depends on
        # OUTSIDE the seal, where an edit leaves no trace.
        if (body.get("unit") != unit or body.get("n") != count
                or body.get("headline_admissibility") != canonical_headline_contract):
            raise FloorUnitMismatch(
                f"matched floor must carry `unit` ({unit!r}), `n` ({count!r}), and the "
                f"canonical headline admissibility contract inside its sealed content; "
                f"this row carries unit={body.get('unit')!r} n={body.get('n')!r}. "
                f"Recalibrate with serving.calibrate_floor; sealed fields cannot be "
                f"added afterwards.")
    else:
        body["unit"] = unit
        body["n"] = count
        # The CI travels next to the percentage whenever the launches that defined it are
        # in the row (R23-61). Re-derived here rather than trusted from the row: the writer
        # is the one place a stated interval can be checked against its own runs.
        runs = body.get("runs")
        if (isinstance(runs, list) and len(runs) == count and count >= 2
                and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in runs)):
            derived = floor_ci(runs)
            stated = body.get("floor_ci")
            if stated is not None and stated != derived:
                raise ServingFloorMismatch(
                    f"refusing to write a floor for {recipe.name!r}: its stated floor_ci "
                    f"{stated!r} does not re-derive from its own {count} runs ({derived!r})")
            body["floor_ci"] = derived
        elif body.get("floor_ci") is not None:
            raise ServingFloorMismatch(
                f"refusing to write a floor for {recipe.name!r}: it states a floor_ci but "
                f"not the n={count} runs it would be derived from, so nothing can check it")
    target = floor_path(store, recipe, frozen_requests=frozen_requests, instrument=instrument, pairs=pairs)
    written = status.write_json(target.parent, target.name, body, prefix=".sv-floor-")
    if is_speculative(recipe):
        # SL-2 companion: the steps/s floor under its OWN key, derived from this same
        # calibration. A row that cannot support one writes none (the gate fails closed).
        try:
            write_steps_floor(store, recipe, body, frozen_requests=frozen_requests,
                              instrument=instrument, pairs=pairs)
        except ServingFloorMismatch:
            pass
    return written


def load_floor(store: Path | str, recipe: Recipe, *, frozen_requests=None,
               instrument=LEGACY_INSTRUMENT, pairs=None) -> FloorReading:
    """Load the serving floor for `recipe`, or REFUSE one calibrated under another.

    Fail-closed, and deliberately NOT by degrading to "no floor": an absent floor already
    blocks both gate triggers (R23-54), so a silent downgrade would surface as a cadence
    bug -- the gate quietly never firing -- rather than as the stale floor it is. The
    caller gets an exception naming both hashes, or a reading it can trust the provenance
    of.

    A file written before R23-55 carries no `unit`: it is returned as it is, with
    `reading.unit is None` and `reading.legacy is True`, and nothing on disk is rewritten.
    Such a floor CANNOT gate -- `FloorReading.gate_floor` refuses it, naming the file and
    the fix -- because its dispersion could be the within-session one (0.501%) or the
    between-launch one (2.793%) and the two differ by ~13x.
    """
    frozen_requests = _frozen_requests(recipe, frozen_requests)
    requests_digest = request_digest(recipe, frozen_requests)
    matched = _instrument(instrument, pairs)
    path = floor_path(store, recipe, frozen_requests=frozen_requests, instrument=instrument, pairs=pairs)
    if not path.is_file():
        return FloorReading(None, "absent", path, {})
    row = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(row, Mapping) and row.get("schema") == STEPS_FLOOR_SCHEMA:
        raise ServingFloorMismatch(f"{path.name} is a steps/s floor, not a tok/s floor")
    if matched:
        _validate_matched_floor(row, recipe, frozen_requests, pairs)
        return FloorReading(row["floor_pct"], "verified", path, row)
    if row.get("request_digest") != requests_digest:
        raise ServingFloorMismatch("stored floor request identity differs or is missing")
    if requests_digest is not None and row.get("recipe_hash") != recipe.recipe_hash:
        raise ServingFloorMismatch("explicit-request floor recipe identity differs or is missing")
    stamped = row.get("recipe_hash")
    if stamped is None:
        # Grandfathered: written before floors carried an identity. Proceed -- hard-failing
        # here would block the loop at relaunch on every floor that exists today -- but the
        # provenance travels with every record the number touches.
        return FloorReading(row.get("floor_pct"), "unverified", path, row)
    if stamped != recipe.recipe_hash:
        raise ServingFloorMismatch(
            f"serving floor {path.name} was calibrated under a DIFFERENT recipe: the file "
            f"carries recipe_hash {stamped}, the live recipe is {recipe.recipe_hash} "
            f"({recipe.describe()}). A floor is a property of the measured CONDITION, not "
            f"of the recipe's NAME -- recalibrate the floor for THIS recipe "
            f"(serving.calibrate_floor + serving.write_floor) before any gate is judged "
            f"against it. Refusing rather than falling back to 'no floor': an absent floor "
            f"merely blocks both gate triggers (R23-54) and would read as a cadence bug "
            f"instead of a stale floor.")
    return FloorReading(row.get("floor_pct"), "verified", path, row)


__all__ = ["CALIBRATION_UNIT", "COMPARE_EFFECT_UNIT", "FLOOR_KEY_MAX", "FLOOR_UNITS",
           "LOADER_OWNED_ENV", "MAX_OUTLIER_REPLACEMENT_PAIRS", "OUTLIER_EVIDENCE_SOURCES",
           "OUTLIER_GUARD_EVIDENCE_BASED", "OUTLIER_GUARD_SCHEMA_V2", "OUTLIER_MAD_K",
           "OUTLIER_PERSISTENT_REFUSAL_LIMIT", "RECIPE_SCHEMA", "RESIDENCY_PROVEN",
           "SPEC_EXACT_ENV", "SPEC_EXACT_MODES", "verify_process_environ",
           "RESIDENCY_NOT_APPLICABLE", "RESIDENCY_SCHEMA", "RESIDENCY_UNPROVEN",
           "UNIT_ARM", "UNIT_PROCESS", "UNIT_SESSION", "UNSET",
           "EnvReadbackFailed", "FloorReading", "FloorUnitMismatch",
           "HostDegradedDuringCalibration", "Recipe",
           "RecipeError", "ServerDied",
           "ServingFloorMismatch", "ServingNotResident", "calibrate_floor", "check_unit",
           "compare", "covers_request_phase", "floor_key", "floor_path", "load_floor",
           "STEPS_FLOOR_SCHEMA", "TARGET_STEPS_METRIC", "is_speculative", "load_steps_floor",
           "LEGACY_ORDER_ANCHOR_FIRST", "LEGACY_ORDER_RANDOMIZED", "PREFILL_HEAVY_TOKENS",
           "prefill_heavy", "verdict_effect", "is_regression",
           "steps_floor_path", "steps_floor_row", "write_steps_floor",
           "request_digest", "unit_refusal", "verify_env_readback", "write_floor"]
