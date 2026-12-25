from __future__ import annotations

from pathlib import Path
from ..loop import resolved_recipe as rr
from ..loop import serving


BUILD = Path("/build")


def _artifact(role: str, path: str, digit: str) -> dict:
    return {"schema": rr.ARTIFACT_SCHEMA, "role": role, "path": path,
            "sha256": digit * 64}


def _artifacts(recipe: serving.Recipe, *, build: Path = BUILD) -> dict:
    drafter = recipe.spec_decode.get("drafter")
    return {
        "model": _artifact("model", recipe.model, "a"),
        "drafter": (_artifact("drafter", drafter, "b") if drafter else None),
        "executable": _artifact(
            "executable", str(build / "bin" / "llama-server"), "c"),
        "dsos": [_artifact("dso", str(build / "bin" / "libggml.so"), "d")],
    }


def _policy(*keys: str, inherit=(), witness="runtime_set") -> dict:
    return {"schema": rr.ENVIRONMENT_POLICY_SCHEMA, "version": "policy-v1",
            "measurement_keys": list(keys), "allowed_inherit_keys": list(inherit),
            "witnesses": {key: witness for key in keys}}


def _resolve(recipe: serving.Recipe, *, backend="gpu", policy=None, inherited=None,
             artifacts=None, build=BUILD, port=18311):
    return rr.resolve_recipe(
        recipe, build_dir=build,
        artifact_identities=artifacts or _artifacts(recipe, build=build), backend=backend,
        environment_policy=policy or _policy(),
        inherited_environment=inherited or {}, port=port)


def _rehash(value: rr.ResolvedRecipe) -> rr.ResolvedRecipe:
    provisional = rr.ResolvedRecipe(**{**value.__dict__, "snapshot_digest": "0" * 64,
                                      "execution_digest": "0" * 64})
    return rr.ResolvedRecipe(**{
        **provisional.__dict__,
        "snapshot_digest": rr._digest(provisional._snapshot_dict()),
        "execution_digest": rr._digest(provisional._normalized_execution_dict())})
