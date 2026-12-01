"""Seeding is only real if it reaches the ACTORS.

Files landing in a directory proves nothing -- the old loop measured a full per-kernel table
and read one float out of it. These tests follow the seed all the way into the rendered
context the planner and critic actually read.
"""
import json
from pathlib import Path
import tempfile
import unittest

from autokernel.loop import actors, archive, loop, seed


class Install(unittest.TestCase):

    def test_it_creates_the_inbox_that_never_existed(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            self.assertFalse((store / "inbox").exists())
            result = seed.install(store)
            self.assertTrue((store / "inbox").is_dir())
            self.assertTrue(result["inbox_files"])

    def test_running_it_twice_does_not_duplicate_the_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            first = seed.install(store)
            second = seed.install(store)
        self.assertGreater(first["negatives_added"], 0)
        self.assertEqual(second["negatives_added"], 0,
                         "re-seeding must not inflate the history the loop reads back")

    def test_the_negatives_land_under_a_DIFFERENT_epoch(self):
        """Same epoch would present a v7-era number as comparable to today's."""
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            result = seed.install(store)
            current = archive.epoch_for(anchor_commit="0" * 40,
                                        build_recipe={"name": "today"})
            self.assertNotEqual(result["historical_epoch"], current)
            recalled = archive.recall(store, epoch=current)
        self.assertTrue(recalled)
        self.assertTrue(all(row.get("stale_epoch") for row in recalled),
                        "seeded history must be marked stale against the live epoch")


class ItReachesTheActors(unittest.TestCase):
    """The seed is worthless if it stops at the filesystem."""

    def _context(self, store: Path) -> dict:
        inbox_dir = store / "inbox"
        return {
            "inbox": [p.read_text(encoding="utf-8").strip()
                      for p in sorted(inbox_dir.glob("*.md"))],
            "prior_experiments": archive.recall(
                store, epoch=archive.epoch_for(anchor_commit="0" * 40,
                                               build_recipe={"name": "today"})),
        }

    def test_the_hypotheses_reach_the_rendered_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            seed.install(store)
            text = actors.render_context(self._context(store))
        self.assertIn("Operator suggestions", text)
        for probe in ("AK-H-QL-3", "IQ1_S", "quantize_q8_1", "5.68%",
                      "iqk_gemm_legacy_quants.cpp"):
            self.assertIn(probe, text, probe)

    def test_every_hypothesis_carries_a_falsifier(self):
        """A hypothesis without one is a hunch, and §8.4.0 admits it as a prior only
        because it arrives with the thing that could kill it."""
        for path in sorted((seed.SEEDS / "hypotheses").glob("*.md")):
            body = path.read_text(encoding="utf-8")
            self.assertIn("Falsifier", body, path.name)

    def test_the_measured_negatives_reach_the_actors_marked_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            seed.install(store)
            text = actors.render_context(self._context(store))
        self.assertIn("akm-hist-q8-prefetch", text)
        self.assertIn("STALE EPOCH", text)
        self.assertIn("NUMBER is not", text)

    def test_the_prefetch_lever_and_its_refutation_are_BOTH_present(self):
        """The pairing is the whole point: seed 02 ranks async weight prefetch as a
        Tier-2 lever, and the store holds the receipt showing that exact mechanism
        measured net-negative on gfx90a. The critic must be able to see both."""
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            seed.install(store)
            text = actors.render_context(self._context(store))
        self.assertIn("async weight prefetch", text.lower())
        self.assertIn("akm-hist-q8-prefetch", text)


class TheSeedsAreFaithful(unittest.TestCase):

    def test_the_negatives_declare_a_reason_and_a_surface(self):
        body = json.loads((seed.SEEDS / "negatives.json").read_text(encoding="utf-8"))
        self.assertTrue(body["records"])
        for record in body["records"]:
            for field in ("mechanism_id", "statement", "falsifier",
                          "target_surface", "reason"):
                self.assertTrue(record.get(field), f"{record.get('mechanism_id')}: {field}")
            self.assertIn("Source:", record["reason"],
                          "a seeded negative must cite where it came from")



class NoSeededLeverContradictsASeededNegative(unittest.TestCase):
    """The supersession check, as a test.

    Seed 02 was harvested from `mi210-q8-dequant-gemv-roofline.md`, which ranks KV-quant
    at long context as an ALIVE Tier-3 lever. A DIFFERENT handoff had already run exactly
    its decisive experiment and killed it (05c gap-list L14, -16.7% / -6.9% at 64k). The
    seed shipped the dead lever as live for one commit.

    'Grep the SAME question for later supersession FIRST' is the rule; this is the
    mechanised version of it, so the next harvest cannot repeat it.
    """

    #: distinctive phrase -> the negative that closes it
    CONFLICTS = {
        "KV-quant": "akm-hist-kv-quant-long-ctx",
        "async weight prefetch": "akm-hist-q8-prefetch",
        "GGML_HIP_FA_VEC_LONGCTX_PB": "akm-c8-fa-vec-longctx-pb",
    }

    def test_a_lever_a_negative_refutes_is_marked_closed(self):
        negatives = {r["mechanism_id"] for r in json.loads(
            (seed.SEEDS / "negatives.json").read_text(encoding="utf-8"))["records"]}
        for phrase, mechanism in self.CONFLICTS.items():
            self.assertIn(mechanism, negatives, f"{mechanism} must be a seeded negative")
            for path in sorted((seed.SEEDS / "hypotheses").glob("*.md")):
                body = path.read_text(encoding="utf-8")
                if phrase.lower() not in body.lower():
                    continue
                self.assertIn(
                    mechanism, body,
                    f"{path.name} proposes '{phrase}' without pointing at the "
                    f"measured negative {mechanism} that bears on it")

    def test_the_falsified_kv_lever_is_explicitly_closed(self):
        body = (seed.SEEDS / "hypotheses" / "02-dequant-gap-tier1.md").read_text(
            encoding="utf-8")
        self.assertIn("KV-quant", body)
        self.assertIn("do not propose", body.lower())
        self.assertIn("-16.7%", body)

class TheProgramReachesTheActors(unittest.TestCase):
    """111 lines of standing constraints sat beside the loop, unread.

    `program.md` names, under "Settled -- do not re-open without new evidence", the
    exact things run 6's planner proposed for nine straight iterations: GGML_IQK, MMQ,
    HIP graphs, all already in v9. Nothing was wired to hand it to an actor. A
    constraint nobody reads is not a constraint.
    """

    def test_the_program_file_is_rendered_into_the_bundle(self):
        text = actors.render_context(
            {"program": loop.PROGRAM.read_text(encoding="utf-8")})
        self.assertIn("Standing constraints", text)
        self.assertIn("Already in v9", text)
        self.assertIn("MMQ_MFMA", text)

    def test_the_measured_gfx90a_facts_are_in_it(self):
        """A mechanism contradicting a receipt is dead on arrival; the actor must see
        the receipt to know that."""
        text = actors.render_context(
            {"program": loop.PROGRAM.read_text(encoding="utf-8")})
        for probe in ("32 banks", "8 phase cliques", "fp8_fp8", "bit-identical"):
            self.assertIn(probe, text, probe)

    def test_the_fused_iqk_route_and_its_limits_reach_the_actors(self):
        text = actors.render_context(
            {"program": loop.PROGRAM.read_text(encoding="utf-8")})
        for constraint in ("iqk_moe_fused_up_gate", "body-only edits",
                           "Q4_K and Q5_K", "0/0 CPU cases",
                           "exact candidate-DSO helper hits", "supersede older abstentions",
                           "historical nulls and abstentions"):
            self.assertIn(constraint, text)

    def test_an_absent_program_does_not_break_the_bundle(self):
        text = actors.render_context({"program": ""})
        self.assertNotIn("Standing constraints", text)
        self.assertIn("Where the device time actually goes", text)


class TheProfileMustDescribeTheMeasuredSurface(unittest.TestCase):
    """Profiling decode and then A/B-testing prefill aims every hypothesis at a route
    the instrument cannot see.

    `hotspots.profile` defaulted to `pp=0, tg=32` and `run.py` never overrode it, while
    `--surface` defaults to `pp512`. So the hotspot table the planner reasoned from
    described a workload the contracted measurement never ran. The loop's own critic
    caught it on run 8: "the 17.73% quantize_q8_1 hotspot is from the decode profile
    (-p 0 -n 32), while the contracted measurement is pp512".
    """

    def test_the_surface_is_required_not_defaulted(self):
        """A default here is a silent way to profile the wrong thing."""
        import inspect
        from autokernel.loop import hotspots
        signature = inspect.signature(hotspots.profile)
        for name in ("pp", "tg"):
            self.assertIs(signature.parameters[name].default,
                          inspect.Parameter.empty,
                          f"{name} must be required, not defaulted")

    def test_the_runner_profiles_the_surface_it_measures(self):
        source = (Path(__file__).resolve().parent / "run.py").read_text()
        self.assertIn("hotspots.profile(", source)
        profile_call = source.split("hotspots.profile(", 1)[1][:160]
        self.assertIn("pp=pp", profile_call)
        self.assertIn("tg=tg", profile_call)


if __name__ == "__main__":
    unittest.main()


class SupersededCandidatesReachThePlannerFirst(unittest.TestCase):
    """Superseded work pays for itself only if the planner sees it. The journal knows
    which champion each was formed against, so a candidate displaced by someone else's
    keep can be re-proposed against the champion that displaced it -- cheaper than
    deriving a new one."""

    ROW = {"status": "superseded", "mechanism_id": "akm-q4k-lut-scale",
           "statement": "replace the scale unpack with a LUT",
           "falsifier": "tg128 does not move outside the floor",
           "refusal_reason": "formed against 042cb2e41e38, champion advanced"}

    def test_they_are_rendered_and_labelled_as_not_refuted(self):
        text = actors.render_context({"prior_experiments": [self.ROW]})
        self.assertIn("Formed but never measured", text)
        self.assertIn("akm-q4k-lut-scale", text)
        self.assertIn("None was refuted", text)

    def test_they_come_before_the_profile_and_the_tried_list(self):
        """'Consider these first' is only true if they are actually first."""
        text = actors.render_context(
            {"prior_experiments": [self.ROW],
             "kernel_hotspots": [{"signature": "mul_mat_vec_q", "calls": 1,
                                  "total_duration_ns": 1, "share_of_device_time": 0.5}]})
        self.assertLess(text.index("Formed but never measured"),
                        text.index("Where the device time actually goes"))

    def test_the_falsifier_travels_with_it(self):
        """It must arrive re-proposable, not just named."""
        text = actors.render_context({"prior_experiments": [self.ROW]})
        self.assertIn("tg128 does not move outside the floor", text)

    def test_nothing_is_rendered_when_there_are_none(self):
        text = actors.render_context({"prior_experiments": [
            {"status": "measured_null", "mechanism_id": "akm-x"}]})
        self.assertNotIn("Formed but never measured", text)

    def test_drops_superseded_ideas_already_kept_or_queued_or_reproposed(self):
        """DS41-W-31 (DS41-C91): never recommend 'consider FIRST' for ideas already
        kept at head, queued in pending authoring, linked via superseded_by, or
        already re-proposed on the current champion, while keeping genuinely unmeasured ones."""
        still_unmeasured = {
            "attempt_id": "sup-open",
            "status": "superseded",
            "mechanism_id": "akm-genuinely-unmeasured",
            "statement": "prefetch next q4_k super-block",
            "falsifier": "tg128 does not improve",
            "refusal_reason": "formed against c0, champion advanced",
            "recorded_at": "2026-11-01T10:00:00Z",
        }
        already_kept = {
            "attempt_id": "sup-kept",
            "status": "superseded",
            "mechanism_id": "akm-already-kept",
            "statement": "already kept via accumulator",
            "recorded_at": "2026-11-01T09:00:00Z",
        }
        already_queued = {
            "attempt_id": "sup-queued",
            "status": "superseded",
            "mechanism_id": "akm-queued-pending",
            "statement": "queued for re-authoring",
            "recorded_at": "2026-11-01T09:10:00Z",
        }
        already_measured = {
            "attempt_id": "sup-measured",
            "status": "superseded",
            "mechanism_id": "akm-reproposed-null",
            "statement": "replace the scale unpack with a LUT",
            "recorded_at": "2026-11-01T09:20:00Z",
        }
        reproposed_later = {
            "attempt_id": "meas-1",
            "status": "measured_null",
            "mechanism_id": "akm-reproposed-null",
            "statement": "replace the scale unpack with a LUT",
            "same_epoch": True,
            "recorded_at": "2026-11-01T11:00:00Z",
        }
        renamed_reproposal = {
            "attempt_id": "sup-renamed",
            "status": "superseded",
            "mechanism_id": "akm-old-name",
            "canonical_title": "Unroll Q8_0 inner dot loop",
            "statement": "unroll q8_0 inner dot loop across four elements",
            "recorded_at": "2026-11-01T09:30:00Z",
        }
        renamed_queued = {
            "mechanism_id": "akm-new-name",
            "canonical_title": "Unroll Q8_0 inner dot loop",
            "target": "ggml/src/quants.c",
            "state": "pending",
        }
        linked_superseded = {
            "attempt_id": "sup-linked",
            "status": "superseded",
            "mechanism_id": "akm-explicit-link",
            "superseded_by": "meas-2",
            "recorded_at": "2026-11-01T09:40:00Z",
        }
        duplicate_open = {**still_unmeasured, "attempt_id": "sup-open-2",
                          "recorded_at": "2026-11-01T09:50:00Z"}

        text = actors.render_context({
            "accumulator_keeps": ["akm-already-kept"],
            "pending_accepted_hypotheses": [
                {"mechanism_id": "akm-queued-pending", "target": "src/a.c", "state": "pending"},
                renamed_queued,
            ],
            "prior_experiments": [
                reproposed_later,
                still_unmeasured,
                duplicate_open,
                already_kept,
                already_queued,
                already_measured,
                renamed_reproposal,
                linked_superseded,
            ],
        }, limit=1)
        block = text.split("## Formed but never measured — consider these FIRST", 1)[1].split(
            "## ", 1)[0]
        self.assertIn("akm-genuinely-unmeasured", block)
        self.assertEqual(block.count("akm-genuinely-unmeasured"), 1)
        for dropped in ("akm-already-kept", "akm-queued-pending", "akm-reproposed-null",
                        "akm-old-name", "akm-explicit-link"):
            self.assertNotIn(dropped, block)

    def test_old_epoch_null_does_not_suppress_newer_superseded_idea(self):
        """If an older epoch had a measured_null, a newer superseded attempt formed
        against the new champion remains eligible in 'consider FIRST'."""
        older_null = {
            "attempt_id": "old-null",
            "status": "measured_null",
            "mechanism_id": "akm-reopened-idea",
            "stale_epoch": True,
            "same_epoch": False,
            "recorded_at": "2026-10-20T00:00:00Z",
        }
        newer_superseded = {
            "attempt_id": "new-sup",
            "status": "superseded",
            "mechanism_id": "akm-reopened-idea",
            "same_epoch": True,
            "recorded_at": "2026-11-01T00:00:00Z",
            "statement": "reopen with new host assumptions",
        }
        text = actors.render_context({"prior_experiments": [newer_superseded, older_null]})
        block = text.split("## Formed but never measured — consider these FIRST", 1)[1].split(
            "## ", 1)[0]
        self.assertIn("akm-reopened-idea", block)


class LegacyRepeatEffectsDoNotVerifyAMechanism(unittest.TestCase):
    """Attempt history requires exploration without verifying a causal claim."""

    ROWS = [{"mechanism_id": "akm-q4k-reuse-q8-sum", "status": "measured_null",
             "effect_fraction": e / 100} for e in (0.089, 0.971, 1.060, 0.596, 0.522)]

    def test_legacy_repeats_require_escape_without_characterising_the_mechanism(self):
        text = actors.render_context({"prior_experiments": self.ROWS})
        self.assertIn("DIMINISHING-RETURNS ESCAPE", text)
        self.assertIn("5 resolved failures", text)
        self.assertNotIn("Characterised — do NOT re-measure", text)
        self.assertEqual(text.count("mechanism claim: hypothesis"), 5)

    def test_legacy_effects_are_shown_individually_and_never_pooled_as_verified(self):
        text = actors.render_context({"prior_experiments": self.ROWS})
        self.assertNotIn("5/5 positive", text)
        self.assertNotIn("median", text)
        for effect in (0.089, 0.971, 1.060, 0.596, 0.522):
            self.assertIn(f"+{effect:.3f}% [mechanism claim: hypothesis]", text)

    def test_two_measurements_are_not_yet_characterised(self):
        """Repeating once is legitimate; a mechanism is only finished once it has
        actually been pinned down."""
        text = actors.render_context({"prior_experiments": self.ROWS[:2]})
        self.assertNotIn("do NOT re-measure", text)


class FamilyDiminishingReturnsRequireAnAbstractionEscape(unittest.TestCase):
    def rows(self, count=3):
        return [{"mechanism_id": f"akm-leaf-{index}", "status": "measured_null",
                 "target_surface": "ggml/src/ggml-cpu/arch/x86/quants.c",
                 "target_symbol": "ggml_vec_dot_q8_0_q8_0",
                 # Poison would be unsafe to pool across epochs; rendering this
                 # policy must depend only on attempt identity and outcome.
                 "effect_fraction": 1000.0 + index, "stale_epoch": True,
                 "comparable_measurement": False}
                for index in range(count)]

    def test_three_distinct_family_nulls_require_an_abstraction_escape(self):
        text = actors.render_context({"prior_experiments": self.rows()})
        self.assertIn("Family-level diminishing returns", text)
        self.assertIn("caller/operator/dispatch or data-movement", text)
        self.assertIn("Critic: reject a same-family synonym", text)
        self.assertIn("materially distinct causal model", text)
        stagnation_block = text.split("## Already tried")[0]
        self.assertNotIn("+100000", stagnation_block)

    def test_two_distinct_family_nulls_do_not_trigger(self):
        text = actors.render_context({"prior_experiments": self.rows(2)})
        self.assertNotIn("Family-level diminishing returns", text)

    def test_a_newer_keep_resets_the_family_run(self):
        rows = self.rows(3)
        rows.insert(1, {**rows[0], "mechanism_id": "akm-leaf-kept", "status": "kept"})
        text = actors.render_context({"prior_experiments": rows})
        self.assertNotIn("Family-level diminishing returns", text)

    def test_an_older_keep_does_not_erase_three_newer_nulls(self):
        rows = self.rows(3) + [
            {**self.rows(1)[0], "mechanism_id": "akm-old-keep", "status": "kept"}]
        text = actors.render_context({"prior_experiments": rows})
        self.assertIn("Family-level diminishing returns", text)


class SidecarInstall(unittest.TestCase):
    def test_install_writes_the_journal_keys_sidecar_with_the_keyed_negatives(self):
        from autokernel.loop import journal_keys
        with tempfile.TemporaryDirectory() as tmp:
            seed.install(Path(tmp))
            side = json.loads((Path(tmp) / journal_keys.SIDECAR).read_text())
        keyed = {r["mechanism_id"] for r in json.loads((seed.SEEDS / "negatives.json").read_text())["records"] if journal_keys.key_of(r)}
        self.assertTrue(keyed)
        self.assertEqual(set(side), keyed)
