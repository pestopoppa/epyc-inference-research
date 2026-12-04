#!/usr/bin/env python3
"""Refuse a CI run whose suites silently got smaller.

The autokernel guards workflow went 43 consecutive runs without executing a single
assertion, because `actions/setup-python` ships no pytest and the step died during
startup. That specific hole is closed by installing pytest and proving it importable
in its own named step. This guard closes the SHAPE of the hole, which is wider:

    a suite that runs FEWER assertions than it used to reports exactly the same
    green as one that runs all of them.

pytest already refuses the total collapse -- collecting nothing exits 5, so a path
that stops matching anything turns the step red. It does NOT refuse a PARTIAL
collapse. Rename one file, narrow one path filter, move the loop package one
directory, and the step collects 18 tests instead of 196, passes, and reports the
same green tick. Nothing in the log distinguishes the two, and the two-day silence
this project just lived through is what that looks like from the outside.

So the counts are declared here, as floors. They are tripwires in the same sense as
`LOOP_LOC_BUDGET`: not arithmetic anyone needs, but a number that cannot move
without a person editing this file and saying why in the commit. Adding tests must
never turn CI red, so the comparison is `>=`, never `==`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# suite name -> (floor, paths). The floor is the count observed when the suite was
# declared; raising it is a deliberate edit, and lowering it must be argued for.
SUITE_FLOORS: dict[str, tuple[int, tuple[str, ...]]] = {
    # 109 -> 133 on 2026-08-31: `P-AK-SEARCH-1-A3` epoch-scoped ranking. 22 new tests in
    # `controller/test_experiments.py`, over a fixture of 200 real rows lifted from the
    # live loop-memory store, including the byte-identity of the default recall path
    # against digests captured from the pre-amendment function. The floor sat two under
    # the observed count before this edit; it is now level with it.
    # 133 -> 144 on 2026-08-31 (run-22 prep): the -funsafe-math-optimizations CH-7
    # admission harness. 11 new tests in
    # `scripts/benchmark/test_autokernel_funsafe_math_admission.py` -- the greedy
    # divergence detector, the one-line-geometry refusal (a confounded pair must not
    # be measured) and the argparse wiring that names the prepared admission branch.
    # 144 -> 155 on 2026-09-01 (R22-3): the anchor guard's code-section digest
    # (`controller/anchor_integrity.py`). 11 new tests in
    # `controller/test_anchor_integrity.py`, proven against the REAL R21-10
    # deterministic build pair staged at /mnt/raid0/llm/tmp/r2110-build-{a,b}:
    # identical digests across a genuine RUNPATH-only difference, and a detected
    # flip in each covered section of a scratch copy. The real-pair tests skip
    # (never pass vacuously green as 0) if the fixture is unstaged, but they still
    # COLLECT, so the floor counts them.
    # 155 -> 162 on 2026-09-01 (R22-6): the hardened inbox reader
    # (`controller/inbox.py`) — one unreadable file in the live inbox used to raise
    # inside `build_context` on every iteration and trip the pool breaker, making
    # the operator's injection channel a kill switch. 7 new tests in
    # `controller/test_inbox.py`, including the historical scenario (good seed +
    # invalid UTF-8 + chmod-000 together). Mutation-tested with the loop-side
    # suite: 12 of 12 in both directions.
    # 162 -> 181 on 2026-09-01: the D1-D6 production-shaped rung, controller side
    # (§5.1). test_workload_contract 9 -> 20: the census-based production family
    # (Q8_0 accepted iff production is Q8_0-dominant, same workload refused against
    # a K-quant production -- the family FOLLOWS the reference), the loud
    # unreadable-production refusal, and both rung-parity branches (confirm mismatch
    # never waivable, screen waiver a visible record). 8 new in test_rung_confirm.py:
    # `configure`'s startup refusals (non-production-shaped confirm model, unknown /
    # empty surfaces, zero pairs, unreadable reference) and the built gate's floors
    # and waiver visibility. The gate's decision arithmetic is pinned loop-side in
    # loop/test_confirm.py.
    "the decision arithmetic": (
        181,
        (
            "scripts/kernel_rnd/autokernel/controller/test_rung_confirm.py",
            "scripts/kernel_rnd/autokernel/controller/test_inbox.py",
            "scripts/kernel_rnd/autokernel/controller/test_anchor_integrity.py",
            "scripts/benchmark/test_screen_effect_estimator.py",
            "scripts/benchmark/test_autokernel_funsafe_math_admission.py",
            "scripts/kernel_rnd/autokernel/controller/test_workload_contract.py",
            "scripts/kernel_rnd/autokernel/controller/test_build_recipe.py",
            "scripts/kernel_rnd/autokernel/controller/test_gate_parameters.py",
            "scripts/kernel_rnd/autokernel/controller/test_experiments.py",
            "scripts/kernel_rnd/autokernel/controller/test_gpu_utilization.py",
            "scripts/kernel_rnd/autokernel/controller/test_kernel_hotspots.py",
            "scripts/kernel_rnd/autokernel/test_check_regrowth_guards.py",
            "scripts/kernel_rnd/autokernel/test_check_suite_floors.py",
        ),
    ),
    # 196 -> 222 on 2026-08-30: the promotion A/A guard (`loop/anchor.py`) and the
    # rebuild-instead-of-move promotion contract. 26 new tests in `loop/test_anchor.py`,
    # mutation-tested 18 of 18 in both directions.
    # 222 -> 239 on 2026-08-31: `P-AK-SEARCH-1-A3` at the loop boundary. 17 new tests in
    # `loop/test_ranking.py` -- the opt-in defaults, and the conformance property that a
    # cross-epoch magnitude cannot reach the keep/null arithmetic. Mutation-tested 43 of
    # 43 in both directions, every one of the 39 new assertions killed by at least one.
    # 239 -> 271 on 2026-08-31: the champion-vs-production headline emitter
    # (`loop/production.py`), published at every champion advance so the dashboard's
    # cumulative number stops being a hand measurement. 32 new tests in
    # `loop/test_production.py`, over two fixtures lifted verbatim off disk -- the
    # live bundle and the real 20-pair sample vectors. Mutation-tested 41 of 41 in
    # both directions; 63 of the 67 new assertions are the first failure under one.
    # 271 -> 304 on 2026-08-31: the single-champion startup refusal
    # (`loop/champion.py`, 25 tests in `loop/test_champion.py` reconstructing the
    # actual incident geometry in temp git repos, refusal-before-claim ordering
    # asserted) and the live-resolved frozen-production baseline
    # (`loop/production.py`, 8 new tests including a real promotion driven through a
    # temp frozen tree). Both mutation-tested in both directions.
    # 304 -> 309 on 2026-08-31: the sequential CLI path deletion. FOUR tests deleted,
    # each because its subject moved into the pool rather than because it was
    # inconvenient: the two `loop.run` breaker tests (the consecutive-error breaker
    # moved to `pipeline.run_pool`, re-pinned there by five `ThePoolBreaker` tests
    # covering pool-wide counting, reset-on-success and the never-trip statuses) and
    # the two `TheTreeIsResetBeforeEachIteration` tests (the reset hook left the
    # test-only `loop.run` seam; the property lives in `pool.reset_to_champion` at
    # the top of every lane, which the pool's staleness and containment suites
    # cannot pass without). NINE added: the five above plus four drain-tier tests
    # (`AStopAbandonsFormationAtTheNextStageBoundary`) pinning that a stop abandons
    # formation before the next actor call while a lane in the serialized tail
    # still completes. Net +5, floor level with the observed count.
    # 309 -> 338 on 2026-08-31: the run-22 loop-surface extension. 29 new tests:
    # 18 in `loop/test_bench.py` (uncalibrated-refuses-decisive both directions --
    # a fake floor must yield decisive=None, the historical pp512 defect; the dec-b*
    # surface table and its `-b/-ub` argv, verified against llama-bench's own
    # source; floor_rows never defaults; bootstrap_floor reproduces the enforced D8
    # tg128 k=5 row 2.422 byte-for-byte from the archived SETTLED samples), 3 in
    # `loop/test_loop.py` (a +10%% raw effect on an uncalibrated surface records
    # measured_null/UNDECIDABLE and never draws commit) and 8 in the new
    # `loop/test_calibration.py` (run-level floor discipline, the commit path's own
    # refuse_uncalibrated_keep against a doctored decisive=True, the
    # --calibrate-surface dispatch to the one D8 campaign home, and the
    # write-calibration round trip that turns refusal into a real floor).
    # 338 -> 339 on 2026-09-01 (R21-7): the `loop.run` test seam deleted outright.
    # ZERO tests deleted — all thirteen tests that drove it (3 in test_loop, 4 in
    # test_anchor, 9 via test_production's _drive) were ported to drive
    # `pipeline.run_pool` as a one-lane pool, the shape `run.py --workers 1` builds,
    # with the same assertions (exact draw counts, abort propagation, containment).
    # ONE added: test_gates' verify-before-publish ordering check on `run.py`'s
    # promotion body, closing a mutation hole found at the port — swapping
    # `verify_anchor()`/`publish_headline()` survived every suite, because the
    # end-to-end tests compose the modules themselves and cannot see that wiring.
    # 339 -> 358 on 2026-09-01 (R22-3): the anchor-guard robustness triad, built
    # against R21-10's root cause (builds of one commit are deterministic here, so
    # an above-floor A/A on hash-identical binaries indicts the SESSION). 19 new
    # tests: 15 in `loop/test_anchor.py` reconstructing both historical scenarios
    # (run 21's +1.765% excursion on identical digests -> recorded, run continues;
    # run 18's differing digests -> abort with zero pairs spent, both digests
    # named), the heal-once backstop (recovers, never loops, failed rebuild still
    # aborts) and the Comparison-persisted-in-every-verdict contract; 2 in
    # `loop/test_gates.py` pinning run.py's wiring (the digest kwarg, and the
    # excursion note riding into the headline refresh -- each is one dropped line
    # that silently reverts the triad while every injected-double test stays
    # green); 2 in `loop/test_production.py` for the bundle's excursion note
    # (published verbatim, and ABSENT -- not null -- on a clean promotion).
    # 358 -> 369 on 2026-09-01 (R22-7): production-complete promotion builds. 11 new
    # tests in `loop/test_promotion_targets.py`: the PROMOTION_TARGETS /
    # DEFAULT_TARGETS split, provenance recording the exact tuple handed to the
    # build, and the acceptance end-to-end — one simulated keep through `run.main`'s
    # automatic pooled commit path asserting the promoted anchor built llama-server
    # while the candidate-lane and guard builds stayed narrow. Doubles as R22-6's
    # end-to-end: the same run survives a poisoned inbox with both skips noted.
    # 369 -> 385 on 2026-09-01: the D1-D6 production-shaped rung, loop side
    # (§5.2/§5.3). +5 in `loop/test_bench.py` (floors keyed by (surface, workload):
    # built-in table refuses other models, keyed store hit, recorded-model mismatch
    # refused, legacy filename honoured only when its recorded model matches -- the
    # live dec-b* artifacts, checked read-only against the real store) and +1 in
    # `loop/test_calibration.py` (the campaign writes the keyed filename). 10 new in
    # `loop/test_confirm.py`: candidate->confirm promotion, the R23-5 inversion
    # landing as keep_candidate with BOTH measurements recorded, uncalibrated
    # confirm surface fail-closed, unconfigured == single-rung bit-identical
    # (defaults OFF pinned in run.py source), and the rung (model) on every
    # comparison/status/headline record.
    # 385 -> 7978 on 2026-12-01 (LOOP-80 / C5-14, C6-13, C2-02): the floor sat 20x
    # under the suite (7,978 collected at acb28729d), so it could not see the partial
    # collapse it exists for. Reset level with the observed count. The K3 prune
    # (LOOP-60) deletes dead-cluster tests and must lower this number in the same
    # diff, naming the deleted modules -- exactly the reviewed edit this file wants.
    "the loop package": (7978, ("scripts/kernel_rnd/autokernel/loop/",)),
    # Retained standalone C6 gate and sandbox: 161 collected on 2026-12-04.
    # Autonomous loop/controller refactors are retired; this gate remains guarded.
    "the standalone C6 gate": (161, (
        "scripts/kernel_rnd/autokernel/evaluator/test_api.py",
        "scripts/kernel_rnd/autokernel/execution/test_sandbox.py",
    )),
    # New 2026-12-01 (LOOP-80 / C3-11): the resource plane (device_claim, preflight,
    # ...) is hardware-free and imported by ~17 scripts/benchmark runners, but was in
    # neither CI nor this file. 196 collected at acb28729d (195 passed, 1 xfailed).
    "the resource plane": (196, ("scripts/kernel_rnd/autokernel/resource/",)),
}

_COLLECTED = re.compile(r"(\d+) tests? collected")


def collected(paths: tuple[str, ...], *, root: Path = REPO_ROOT) -> int:
    """Number of tests pytest collects for `paths`.

    Raises rather than returning 0 when collection itself fails. A collection error
    laundered into a plausible zero is the same defect this file exists to refuse:
    it would read as "the suite shrank" when the truth is "the suite did not load".
    """
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *paths],
        cwd=root, capture_output=True, text=True,
    )
    match = _COLLECTED.search(proc.stdout)
    # The return code is checked FIRST and separately, because pytest prints a
    # perfectly plausible "93 tests collected" on the same line as ", 1 error" when
    # one module in the selection fails to import. Matching the regex alone reads
    # that as a healthy 93 and silently drops the broken module's tests from the
    # count -- an error laundered into a number, which is the family of defect this
    # whole file exists to refuse. Found the first time this guard ran against
    # itself, which is the argument for making a guard's own suite its subject.
    if proc.returncode != 0 or match is None:
        raise RuntimeError(
            f"pytest could not collect cleanly (exit {proc.returncode}).\n"
            f"{first_error_block(proc.stdout + proc.stderr)}"
        )
    return int(match.group(1))


_ERROR_HEADER = re.compile(r"^_+ ERROR .* _+$", re.M)
_SECTION_END = re.compile(r"^(?:_+ .* _+|=+ .* =+)$", re.M)


def first_error_block(output: str) -> str:
    """The FIRST collection error, in full (C5-14).

    The tail of the output is the summary of the last error; the root cause (the
    ModuleNotFoundError that broke 95 modules at once) is in the first block.
    Falls back to the last 2,000 characters when pytest printed no error block.
    """
    start = _ERROR_HEADER.search(output)
    if start is None:
        return output[-2000:]
    end = _SECTION_END.search(output, start.end())
    return output[start.start():end.start() if end else len(output)].rstrip()


def run_suite(name: str, *, root: Path = REPO_ROOT,
              floors: dict[str, tuple[int, tuple[str, ...]]] | None = None) -> int:
    """Run suite `name` ONCE and check its floor from the same run (C5-14/C6-13).

    The workflow calls `check_suite_floors.py --run <suite>` instead of repeating the
    paths, so the floored list and the executed list cannot drift apart. Exit status
    is pytest's own when pytest fails; otherwise 1 if the run counted fewer tests
    than the floor, else 0.
    """
    floor, paths = (floors or SUITE_FLOORS)[name]
    with tempfile.TemporaryDirectory() as tmp:
        junit = Path(tmp) / "junit.xml"
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
             f"--junitxml={junit}", *paths], cwd=root)
        try:
            suites = ET.parse(junit).getroot().iter("testsuite")
            count = sum(int(suite.get("tests", 0)) for suite in suites)
            first_error = next((el.text or el.get("message", "")
                                for el in ET.parse(junit).getroot().iter("error")), None)
        except (OSError, ET.ParseError):
            count, first_error = 0, None
    if proc.returncode != 0:
        if first_error:
            print(f"\n  ERROR  {name}: first error in full:\n{first_error}")
        print(f"\n  FAILED  {name}: pytest exit {proc.returncode} ({count} counted, floor {floor})")
        return proc.returncode
    verdict = "ok" if count >= floor else "SHRANK"
    print(f"\n  {verdict:>6}  {name}: {count} ran, floor {floor}")
    return 0 if count >= floor else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", metavar="SUITE", choices=sorted(SUITE_FLOORS),
                        help="run this suite once and check its floor from that run")
    args = parser.parse_args(argv or [])
    if args.run:
        return run_suite(args.run)
    violations = 0
    for name, (floor, paths) in SUITE_FLOORS.items():
        try:
            count = collected(paths)
        except RuntimeError as exc:
            print(f"  ERROR  {name}: {exc}")
            violations += 1
            continue
        verdict = "ok" if count >= floor else "SHRANK"
        print(f"  {verdict:>6}  {name}: {count} collected, floor {floor}")
        if count < floor:
            violations += 1
    print(f"\n{violations} suite floor violation(s)")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
