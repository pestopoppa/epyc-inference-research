"""Frozen GLM request and canonical launch fixtures."""

import hashlib
import json
from pathlib import Path

from .. import schemas
from ..loop import planned_serving as ps
from ..loop import resolved_recipe as rr
from ..loop import serving
from . import resolved_recipe_fixtures as _resolved_recipe


def _request():
    # Original depth3/48-thread client request, not the rejected depth2 experiment:
    # glm53-validation-20260908/artifact/run/
    # evidence-profile-fixed2029-mtp-t48-20260909T065605Z/probe/decode/request.json
    return json.loads((Path(__file__).parents[1] / "loop/fixtures/glm53-cached-decode-request.json").read_text())


def _manifest(request, *, schema=ps.PROMPT_SCHEMA_V2):
    row = {"prompt_id": "glm-fixed2029", "request": request,
           "request_digest": hashlib.sha256(ps._canonical(request)).hexdigest()}
    body = {"schema": schema, "version": "glm-fixed2029-depth3", "prompts": [row]}
    return ps.FrozenPromptManifest.from_dict({**body, "digest": schemas.content_hash(body)})


def _recipe():
    return serving.Recipe(name="glm-cpu-depth3", model="/models/GLM-5.3-Flash-00001-of-00006.gguf",
        device="none", ngl=0, threads=48, cpu_list="0-95", np=1, ctx=8192,
        n_predict=512, temperature=0.0, top_k=1,
        spec_decode={"type": "draft-mtp", "draft_n_max": 3},
        extra_flags=("--spec-draft-p-min", "0", "--reasoning", "off", "--no-mmap"))


def _canonical_launch(port):
    command = _recipe().server_argv(_resolved_recipe.BUILD, port)[3:] + ["--no-webui", "-lv", "4"]
    prefix = ["numactl", "--interleave=all", "--", "taskset", "-c", "0-95"]
    template = rr.canonical_recipe_projection(name="glm-cpu-depth3", command_argv=command,
        topology_prefix=prefix, n_predict=512, temperature=0.0, top_k=1)
    resolved = rr.resolve_canonical_launch(template, build_dir=_resolved_recipe.BUILD, command_argv=command,
        topology_prefix=prefix, launch_environment={"LD_LIBRARY_PATH": str(_resolved_recipe.BUILD / "bin")},
        artifact_identities=_resolved_recipe._artifacts(template), backend="cpu", environment_policy=_resolved_recipe._policy(),
        port=port, runtime_binary_dir=str(_resolved_recipe.BUILD / "bin"), runtime_ld_paths=(str(_resolved_recipe.BUILD / "bin"),),
        provenance={"export_sha256": "a" * 64, "instance_mode": "full", "source:fixture": "b" * 64})
    return template, resolved
