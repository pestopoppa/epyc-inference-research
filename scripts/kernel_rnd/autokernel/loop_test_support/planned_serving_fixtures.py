"""Planned-serving prompts, admission provider, and synthetic measurements."""

from __future__ import annotations

from contextlib import contextmanager

from .. import schemas
from ..loop import experiment_plan as ep
from ..loop import planned_serving as ps
from ..loop import serving
from . import experiment_plan_fixtures as _experiment_plan
from . import resolved_recipe_fixtures as _resolved_recipe


def _prompt(prompt_id: str, text: str, recipe: serving.Recipe) -> dict:
    body = {"prompt": text, "n_predict": recipe.n_predict,
            "temperature": recipe.temperature, "top_p": recipe.top_p,
            "top_k": recipe.top_k, "cache_prompt": False}
    import hashlib
    import json
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False).encode()).hexdigest()
    return {"prompt_id": prompt_id, **body, "request_digest": digest}


def _prompts(recipe: serving.Recipe) -> ps.FrozenPromptManifest:
    body = {"schema": ps.PROMPT_SCHEMA, "version": "prompts-v1",
            "prompts": [_prompt("p1", "first exact prompt", recipe),
                        _prompt("p2", "second exact prompt", recipe)]}
    return ps.FrozenPromptManifest.from_dict({**body, "digest": schemas.content_hash(body)})


def _recipes(*, cpu=True):
    base = serving.Recipe(temperature=0.6, name="anchor", model="/m", np=2,
                          device="none" if cpu else "ROCm0", ngl=0 if cpu else 99)
    policy = _resolved_recipe._policy("KNOB")
    anchor = _resolved_recipe._resolve(base, backend="cpu" if cpu else "gpu", policy=policy)
    candidate_template = base.with_env(name="candidate", KNOB="1")
    candidate = _resolved_recipe._resolve(candidate_template, backend="cpu" if cpu else "gpu", policy=policy)
    return base, candidate_template, anchor, candidate


def _plan(anchor_template, candidate_template, anchor, candidate):
    body = _experiment_plan.plan_dict(n=1, instrument="serving")
    body["metric"] = "aggregate_tok_s"
    body["anchor_identity"] = ps.arm_identity(anchor_template, anchor)
    body["candidate_identity"] = ps.arm_identity(candidate_template, candidate)
    body["required_witnesses"] = ["identity", "teardown"]
    return ep.ExperimentPlan.from_dict(body)


def _v2_plan(anchor_template, candidate_template, anchor, candidate):
    body = _experiment_plan._v2_plan_dict()
    body["metric"] = "aggregate_tok_s"
    instrument = body["loaded_instrument"]
    body["anchor_identity"] = ps.arm_identity(
        anchor_template, anchor, loaded_instrument=instrument)
    body["candidate_identity"] = ps.arm_identity(
        candidate_template, candidate, loaded_instrument=instrument)
    body["required_witnesses"] = ["identity", "teardown"]
    body["expected_units"] = body["expected_units"][:2]
    body["stopping"]["n_per_arm"] = 1
    return ep.ExperimentPlan.from_dict(body)


class Provider:
    def __init__(self, *, deadline=100.0, terminal=True, lineage="lineage-1"):
        self.deadline = deadline
        self.terminal = terminal
        self.lineage = lineage
        self.admitted = []

    def admit(self, plan_digest, unit, stages):
        self.admitted.append((unit.unit_id, stages))
        return ps.StageFence(f"fence-{unit.unit_id}", unit.unit_id, unit.process_id,
                             self.lineage, "grant-1", "container-1", "monotonic",
                             self.deadline)

    @contextmanager
    def guard(self, fence):
        yield ps.ExecutionGuard(fence.fence_id, fence.unit_id,
                                fence.process_generation_id, fence.lineage_id,
                                fence.grant_id, fence.container_id, True, True)

    def complete(self, fence, observation, *, native_observation=None):
        if native_observation is not None:
            assert set(native_observation) == {"locator", "sha256", "verified"}
        return ps.StageCompletion(fence.fence_id, self.terminal,
                                  {"identity": ep.Witness("pass", f"id:{fence.unit_id}"),
                                   "teardown": ep.Witness("pass", f"td:{fence.unit_id}")},
                                  "clean" if self.terminal else "rejected",
                                  None if self.terminal else "drained")


def _measure(calls, *, partial=False, terminal=True):
    def measure(template, build_dir, port, **kwargs):
        requests = kwargs["frozen_requests"]
        calls.append((template.name, build_dir, port, requests,
                      kwargs["resolved_recipe"].execution_digest))
        import hashlib
        rows = [{"phase": "measurement", "slot_index": index,
                 "prompt_id": prompt_id, "request_sha256": hashlib.sha256(body).hexdigest(),
                 "predicted_n": template.n_predict, "predicted_per_second": 10.0,
                 "terminal": terminal, "error": None}
                for index, (prompt_id, body) in enumerate(requests)]
        if partial:
            rows.pop()
        kwargs["observation"].append({
            "schema": "epyc.autokernel.serving_observation.v1", "process_pid": 123,
            "requests": rows, "residency": {"status": "not_applicable"},
            "teardown": "terminated", "failure": None})
        return 20.0
    return measure
