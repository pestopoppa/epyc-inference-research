"""R22-7: the promoted anchor is production-complete, and only the promoted anchor.

THE DEFECT. Every `anchor-gen-NNN` the loop ever produced was bench-only --
`gates.compiles`' default targets are llama-bench and the op oracle -- so the
artifact whose whole point is being trivially promotable could not serve a
request. Operator ruling (2026-09-01, verbatim): "the autokernel agent should
have built one alongside each champion. The whole point of a champion is that it
needs to be extremely easy to promote into production… If we're not compiling
llama-servers that's a problem" -- and the fix must live INSIDE the loop's own
champion-advancement step, not in any post-hoc script.

THE OTHER HALF of the contract is negative space: candidate lane builds run
hundreds of times per run and the anchor guard's fresh build runs once per keep
purely to answer "is the anchor slot the champion" -- neither may pay server link
time, so their target set must stay exactly `gates.DEFAULT_TARGETS`.

`TheKeepBuildsAProductionCompleteAnchor` is the acceptance test: a simulated keep
driven end-to-end through `run.main` -- real argparse, real startup gate, real
`pipeline.run_pool`/`pool.drive`, real `advance_champion` + `promote_anchor` +
`anchor.verify` on a real temp git repo -- with only the device-shaped edges
doubled (compiles, op oracle, bench, actors, claim, profile, headline refresh).
The property is proven on the AUTOMATIC path a real unattended keep takes, not on
a directly-called helper. It doubles as R22-6's end-to-end: the store's inbox
carries one good seed and two unreadable files, and the run must complete anyway
with both noted in the log.

Mutation notes (both directions):
  * drop "llama-server" (or "llama-cli") from PROMOTION_TARGETS -> the unit and
    e2e target assertions fail (server-target-dropped-from-promotion);
  * widen DEFAULT_TARGETS or hand PROMOTION_TARGETS to the lane/guard builds ->
    the narrowness assertions fail (server-target-LEAKED);
  * stop writing "targets" to provenance.json, or record a list other than the
    one handed to `build` -> the provenance assertions fail;
  * revert `run.py` to an inline bare inbox read -> the e2e dies (breaker) and
    the seam test loses the `read_inbox` reference.
"""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

from autokernel.loop import (gates, loop,
                             pipeline, pool)
from autokernel.loop import run as run_mod
from ..loop_test_support.promotion_targets_fixtures import CANONICAL, _sh
from ..loop_test_support import promotion_targets_fixtures as _promotion_targets

class TheTargetSets(unittest.TestCase):
    """The two tuples, and the relation between them."""

    def test_promotion_is_a_superset_of_the_iteration_set(self):
        """A promoted artifact must never lack a binary the loop measured with."""
        self.assertTrue(set(gates.PROMOTION_TARGETS) >= set(gates.DEFAULT_TARGETS))

    def test_promotion_carries_the_production_binaries(self):
        self.assertIn("llama-server", gates.PROMOTION_TARGETS)
        self.assertIn("llama-cli", gates.PROMOTION_TARGETS)

    def test_the_iteration_default_stays_narrow(self):
        """Per-iteration cost protection: `gates.compiles` called without `targets`
        -- every candidate lane build, the guard's fresh build and its heal --
        must not link a server hundreds of times per run."""
        self.assertEqual(gates.DEFAULT_TARGETS, ("llama-bench", "test-backend-ops"))
        self.assertNotIn("llama-server",
                         gates.compiles.__kwdefaults__["targets"])
        self.assertEqual(gates.compiles.__kwdefaults__["targets"],
                         gates.DEFAULT_TARGETS)


class PromoteAnchorOwnsTheWideSet(unittest.TestCase):
    """The default lives INSIDE the champion-advancement step, so no caller can
    produce a bench-only anchor by forgetting a kwarg."""

    def _promote(self, store: Path, **kwargs):
        calls = []

        def build(dest, targets):
            calls.append((Path(dest), tuple(targets)))
            (Path(dest) / "bin").mkdir(parents=True, exist_ok=True)
            (Path(dest) / "bin" / "llama-bench").write_text("elf", encoding="utf-8")
            return gates.Verdict("compile", True)

        promoted = pool.promote_anchor(store, build=build, champion_commit="5ad3e36d",
                                       recipe={"name": "house-gpu"}, **kwargs)
        return promoted, calls

    def test_the_default_build_invocation_carries_the_full_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            promoted, calls = self._promote(Path(tmp))
            self.assertEqual(calls, [(promoted, gates.PROMOTION_TARGETS)])

    def test_provenance_records_the_targets_the_build_was_handed(self):
        """One fact, one source: the recorded list IS the list passed to `build`,
        so an artifact whose record omits llama-server is detectably incomplete."""
        with tempfile.TemporaryDirectory() as tmp:
            promoted, calls = self._promote(Path(tmp))
            body = json.loads((promoted / "provenance.json").read_text())
            self.assertEqual(body["targets"], list(calls[0][1]))
            self.assertIn("llama-server", body["targets"])

    def test_an_explicit_override_is_built_AND_recorded_identically(self):
        """The one-source property must hold off the default path too, or the
        record lies exactly when someone narrows a build by hand."""
        with tempfile.TemporaryDirectory() as tmp:
            promoted, calls = self._promote(Path(tmp), targets=("llama-bench",))
            body = json.loads((promoted / "provenance.json").read_text())
            self.assertEqual(calls[0][1], ("llama-bench",))
            self.assertEqual(body["targets"], ["llama-bench"])


class PromoteAnchorPplContractObligation(unittest.TestCase):
    """2026-10-06 follow-up: `pool.promote_anchor` widens its default to
    `PROMOTION_TARGETS + PPL_CONTRACT_TOOL_TARGETS` only when the STORE carries a
    ppl_contract obligation (`gates.ppl_contract_anchor_obligated`) -- never
    unconditionally, and never for a caller that already passed `targets` explicitly.
    This is the backward-compatibility contract for resume: an existing store with no
    ppl_contract ledger (every run before this follow-up) must keep promoting the
    EXACT same `gates.PROMOTION_TARGETS` anchor it always did."""

    def _promote(self, store: Path, **kwargs):
        calls = []

        def build(dest, targets):
            calls.append((Path(dest), tuple(targets)))
            (Path(dest) / "bin").mkdir(parents=True, exist_ok=True)
            (Path(dest) / "bin" / "llama-bench").write_text("elf", encoding="utf-8")
            return gates.Verdict("compile", True)

        promoted = pool.promote_anchor(store, build=build, champion_commit="5ad3e36d",
                                       recipe={"name": "house-gpu"}, **kwargs)
        return promoted, calls

    def test_resuming_an_old_run_with_no_ppl_contract_history_stays_narrow(self):
        """A store with no ledger file at all (every run before this follow-up, and
        every run that never admitted a ppl_contract route) -- `ppl_contract_
        obligated` reads False, and the anchor is built/recorded exactly as before."""
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            self.assertFalse(gates.ppl_contract_anchor_obligated(store))
            promoted, calls = self._promote(
                store, ppl_contract_obligated=gates.ppl_contract_anchor_obligated(store))
            self.assertEqual(calls, [(promoted, gates.PROMOTION_TARGETS)])
            body = json.loads((promoted / "provenance.json").read_text())
            self.assertEqual(body["targets"], list(gates.PROMOTION_TARGETS))
            self.assertNotIn("llama-completion", body["targets"])  # perplexity is in PROMOTION_TARGETS (AK-FUSE-GRAPH-KLD-1)

    def test_a_new_run_with_an_admitted_ppl_contract_mechanism_widens(self):
        """A store carrying a ppl_contract ledger with at least one admitted mechanism
        (a NEW run that landed a low-bit CPU route keep) widens the anchor so the next
        candidate's layers (b)-(d) have a reference that can run `llama-perplexity`/
        `llama-completion` at all."""
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            gates.ppl_contract_ledger_add(store, "mech-iq3s-dequant")
            self.assertTrue(gates.ppl_contract_anchor_obligated(store))
            promoted, calls = self._promote(
                store, ppl_contract_obligated=gates.ppl_contract_anchor_obligated(store))
            expected = gates.PROMOTION_TARGETS + gates.PPL_CONTRACT_TOOL_TARGETS
            self.assertEqual(calls, [(promoted, expected)])
            body = json.loads((promoted / "provenance.json").read_text())
            self.assertEqual(body["targets"], list(expected))
            self.assertIn("llama-perplexity", body["targets"])
            self.assertIn("llama-completion", body["targets"])

    def test_an_unreadable_ledger_fails_wide_not_narrow(self):
        """A corrupt/malformed ledger file must never silently narrow the anchor."""
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            ledger = store / "ppl_contract" / "admitted_mechanisms.json"
            ledger.parent.mkdir(parents=True)
            ledger.write_text("not json", encoding="utf-8")
            self.assertIsNone(gates.ppl_contract_ledger_read(store))
            self.assertTrue(gates.ppl_contract_anchor_obligated(store))

    def test_an_explicit_targets_override_wins_regardless_of_obligation(self):
        """`ppl_contract_obligated` only governs the DEFAULT; an explicit `targets`
        kwarg is never second-guessed."""
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            gates.ppl_contract_ledger_add(store, "mech-iq3s-dequant")
            promoted, calls = self._promote(store, targets=("llama-bench",),
                                            ppl_contract_obligated=True)
            self.assertEqual(calls[0][1], ("llama-bench",))
            body = json.loads((promoted / "provenance.json").read_text())
            self.assertEqual(body["targets"], ["llama-bench"])


class TheKeepBuildsAProductionCompleteAnchor(_promotion_targets.AnchorKeepFixture):
    def test_real_pooled_refusal_records_patch_and_hypothesis_paths(self):
        rc, *_ = self._run_one_keep(refuse_first=True)
        self.assertEqual(rc, 0)
        with sqlite3.connect(self.store / "experiments.db") as db:
            rows = [json.loads(row[0]) for row in db.execute(
                "SELECT payload FROM experiments WHERE status=?", ("gate_refused",))]
        self.assertTrue(rows)
        refused = rows[0]
        self.assertIn("synthetic first refusal", refused["reason"])
        self.assertIn(b"patched", Path(refused["retained_patch"]["patch_file"]).read_bytes())
        record = json.loads(Path(refused["hypothesis_custody_record"]).read_text())
        self.assertIn("synthetic first refusal", record["reason"])
        self.assertEqual(record["hypothesis"]["mechanism_id"], refused["mechanism_id"])
        self.assertEqual(record["retained_patch"]["patch_file"],
                         refused["retained_patch"]["patch_file"])

    def test_real_pooled_no_edit_refusal_records_hypothesis_and_clears_hold(self):
        rc, *_ = self._run_one_keep(no_edit=True, refuse_all=True)
        self.assertEqual(rc, 0)
        with sqlite3.connect(self.store / "experiments.db") as db:
            rows = [json.loads(row[0]) for row in db.execute(
                "SELECT payload FROM experiments WHERE status=?", ("gate_refused",))]
        if not rows:
            with sqlite3.connect(self.store / "experiments.db") as db:
                self.fail(repr(db.execute("SELECT status, payload FROM experiments").fetchall()))
        for row in rows:
            self.assertIn("synthetic first refusal", row["reason"])
            record = json.loads(Path(row["hypothesis_custody_record"]).read_text())
            self.assertEqual(record["hypothesis"]["mechanism_id"], row["mechanism_id"])
            self.assertIsNone(record["retained_patch"])
        lane = self.root / "lane0"
        worker = pipeline.Worker("lane0", lane, self.root / "lane0-build")
        self.assertFalse(pool.custody_hold_path(worker).exists())
        self.assertEqual((lane / "ggml/src/kernel.c").read_text(), "base\n")

    def test_no_patch_with_unproven_clean_lane_stops_and_retains_data(self):
        with self.assertRaisesRegex(loop.RunAborted, "lane is not proven empty"):
            self._run_one_keep(no_edit=True, refuse_all=True, dirty_extra=True)
        lane = self.root / "lane0"
        worker = pipeline.Worker("lane0", lane, self.root / "lane0-build")
        self.assertTrue(pool.custody_hold_path(worker).is_file())
        self.assertEqual((lane / "untracked.txt").read_text(), "unretained data")

    def test_real_pooled_disposition_failure_stops_and_fences_lane(self):
        with self.assertRaisesRegex(loop.RunAborted, "synthetic disposition archive failure"):
            self._run_one_keep(refuse_first=True, fail_disposition=True)
        lane = self.root / "lane0"
        worker = pipeline.Worker("lane0", lane, self.root / "lane0-build")
        self.assertTrue(pool.custody_hold_path(worker).is_file())
        self.assertEqual((lane / "ggml/src/kernel.c").read_text(), "patched\n")
        self.assertEqual(len(list((self.store / "patches").glob("author-inflight-*.json"))), 1)
        with self.assertRaisesRegex(RuntimeError, "custody hold"):
            pool.reset_to_champion(worker)

    def test_the_automatic_keep_path_promotes_production_complete(self):
        rc, calls, planners, scratch, log = self._run_one_keep()
        self.assertEqual(rc, 0, log)

        promoted = self.store / "anchor-gen-002"
        promotion = [c for c in calls if c["dest"] == promoted]
        guard = [c for c in calls if c["dest"] == scratch]
        candidate = [c for c in calls if c["dest"] == self.root / "lane0-build"]

        # Non-vacuity: the keep really flowed through all three build classes.
        self.assertEqual((len(candidate), len(promotion), len(guard)), (1, 1, 1),
                         [str(c["dest"]) for c in calls])
        self.assertIn("kept", log)

        # THE ruling: the promoted-anchor build, on the per-keep automatic path,
        # carries the full production target set...
        self.assertEqual(promotion[0]["targets"], gates.PROMOTION_TARGETS)
        self.assertIn("llama-server", promotion[0]["targets"])
        # ...and provenance records it, so an incomplete artifact is detectable.
        body = json.loads((promoted / "provenance.json").read_text())
        self.assertEqual(body["targets"], list(gates.PROMOTION_TARGETS))
        self.assertEqual(body["champion_commit"],
                         _sh(self.repo, "rev-parse", CANONICAL))

        # Negative space: candidate and guard builds pay NO server link time.
        self.assertEqual(candidate[0]["targets"], gates.DEFAULT_TARGETS)
        self.assertEqual(guard[0]["targets"], gates.DEFAULT_TARGETS)
        # Every build was compiled AT the directory it serves (never relocated).
        self.assertEqual(promotion[0]["source"], self.repo)

    def test_synthetic_candidate_symbol_loss_still_vetoes_the_keep(self):
        rc, calls, _planners, _scratch, log = self._run_one_keep(candidate_symbols=[])
        self.assertEqual(rc, 0, log)
        # The terminal log summarizes status; inspect the durable original veto
        # rather than requiring its detail to be printed again.
        records = list((self.store / run_mod.kernel_coverage.VERDICT_DIR).glob("*.json"))
        self.assertEqual(len(records), 1)
        veto = json.loads(records[0].read_text())
        self.assertFalse(veto["passed"])
        self.assertIn("forward:ggml_compute_forward_mul_mat", veto["reason"])
        self.assertIn("keep_candidate", log)
        self.assertFalse((self.store / "anchor-gen-002").exists())
        self.assertEqual([call["dest"] for call in calls], [self.root / "lane0-build"])
        self.assertEqual(_sh(self.repo, "rev-parse", CANONICAL), self.tip)

    def test_legacy_keep_prunes_with_original_current_and_protected_anchor(self):
        """Legacy keeps must not select the intentionally disabled unified pruner.

        Exercise the real run.main keep path, but intercept cleanup before any
        deletion. The hardened legacy pruner and its safety tests stay unchanged.
        """
        with mock.patch.object(
                run_mod.pool, "prune_anchor_generations", autospec=True,
                return_value=pool.PruneReport(status="complete")) as prune:
            rc, _calls, _planners, _scratch, log = self._run_one_keep()

        self.assertEqual(rc, 0, log)
        self.assertIn("kept", log)
        prune.assert_called_once_with(
            self.store, current=self.store / "anchor-gen-002",
            protect=[self.startup_anchor])
        self.assertTrue(self.startup_anchor.is_dir())
        self.assertTrue((self.store / "anchor-gen-002").is_dir())

    def test_the_unreadable_inbox_files_could_not_kill_the_keep(self):
        """R22-6 end-to-end: same run, poisoned live-shaped inbox. BROKEN READS
        (bare reader): zero keeps, three lane_errors, breaker abort, rc != 0."""
        rc, _calls, planners, _scratch, log = self._run_one_keep()
        self.assertEqual(rc, 0, log)
        self.assertEqual(len(planners), 1)
        context = planners[0].contexts[0]
        self.assertEqual(context["inbox"], [self.GOOD_SEED])
        self.assertEqual(log.count("inbox_file_unreadable"), 2, log)
        self.assertIn("bad-utf8.md", log)
        self.assertIn("dangling.md", log)


class TheRunWiringSeams(unittest.TestCase):
    """Structural guards on the closures inside `run.main` no unit test can call."""

    def _referenced(self, code) -> set:
        names = set(code.co_names)
        for const in code.co_consts:
            if hasattr(const, "co_names"):
                names |= self._referenced(const)
        return names

    def test_build_context_reaches_the_hardened_reader(self):
        """A `build_context` quietly reverted to an inline `read_text` loop drops
        the `read_inbox` attribute reference; `inbox` alone would survive a rename,
        so both are pinned. Non-vacuity both directions, as in test_ranking."""
        self.assertIn("_build_context", self._referenced(run_mod._main.__code__))
        referenced = self._referenced(run_mod._build_context.__code__)
        self.assertIn("inbox", referenced)
        self.assertIn("read_inbox", referenced)
        self.assertNotIn("no_such_global_anywhere", referenced)

    def test_run_py_does_not_reimplement_the_bare_reader(self):
        """The bare per-file read must not creep back in beside the helper."""
        source = (Path(__file__).resolve().parent / "run.py").read_text()
        self.assertNotIn("inbox_dir.glob", source)
        self.assertIn("inbox.read_inbox(args.store", source)
