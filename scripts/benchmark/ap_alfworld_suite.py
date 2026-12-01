#!/usr/bin/env python3
"""AP-ALFWORLD-SUITE: Rotating EvalTower suite & deterministic offline ALFWorld runner.

Covers all 6 canonical ALFWorld household-embodied text-game task types:
  - ``pick_and_place``
  - ``pick_clean_then_place``
  - ``pick_heat_then_place``
  - ``pick_cool_then_place``
  - ``look_at_obj_in_light``
  - ``pick_two_obj_and_place``

Provides:
  * Deterministic task pool (``train_valid`` drawable split + ``new_std`` sealed split)
  * EvalTower-compatible rotating slice draw with pinned SHA-256 rotation seeds and
    R3 sealed-split enforcement (never draws from ``new_std``)
  * Stateful offline household environment with full admissibility & step-budget verifier
  * Gold-trajectory oracle verification & fail-closed negative guard verification
  * Structured score, status-split (R4), and efficiency telemetry
  * ``--dry-run`` and ``--oracle-check`` CLI modes emitting hygiene-clean JSON
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

SCHEMA_VERSION = "epyc.ap_alfworld_suite.v1"
SUITE = "alfworld"
PARTITION = "alfworld"
TRAIN_SPLIT = "train_valid"
TEST_SPLIT = "new_std"

TASK_TYPES: tuple[str, ...] = (
    "pick_and_place",
    "pick_clean_then_place",
    "pick_heat_then_place",
    "pick_cool_then_place",
    "look_at_obj_in_light",
    "pick_two_obj_and_place",
)

TASK_TYPE_ALIASES: dict[str, str] = {
    "pick_and_place": "pick_and_place",
    "pick_and_place_simple": "pick_and_place",
    "pick_clean_then_place": "pick_clean_then_place",
    "pick_heat_then_place": "pick_heat_then_place",
    "pick_cool_then_place": "pick_cool_then_place",
    "look_at_obj_in_light": "look_at_obj_in_light",
    "look_at_obj": "look_at_obj_in_light",
    "pick_two_obj_and_place": "pick_two_obj_and_place",
    "pick_two_obj": "pick_two_obj_and_place",
}

STATUSES: tuple[str, ...] = ("completed", "solver_limit", "infra_error", "candidate_error")

DEFAULT_BASE_SEED = 42
DEFAULT_ROTATION = 0
DEFAULT_SLICE_N = 5
DEFAULT_MAX_STEPS = 30
REPEAT_LIMIT = 3

TAKE_ACTION_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "take_action",
        "description": "Take an action.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "The action you would like to take",
                }
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
}

TASK_INSTRUCTION = (
    "Interact with a household to solve a task. At each turn choose exactly one "
    "admissible action via take_action. You can hold at most one object at a time."
)

_LONG_DIGIT_RE = re.compile(r"(?<!\d)\d{12,19}(?!\d)")
_STANDALONE_DIGIT_RE = re.compile(r"\b\d{12,19}\b")
_BELIEF_TAG_RE = re.compile(r"\[(?:no-)?belief\b", re.IGNORECASE)
_TMP_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/tmp/")


def _round6(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float not allowed in telemetry: {value!r}")
    return round(float(value), 6)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_json_hygiene(obj_or_text: Any) -> list[str]:
    """Validate durable receipt hygiene (/tmp/, 12-19 digit tokens, [belief:], >6-decimal floats)."""
    violations: list[str] = []
    if isinstance(obj_or_text, str):
        raw = obj_or_text
        parsed = json.loads(raw)
    else:
        parsed = obj_or_text
        raw = json.dumps(parsed, sort_keys=True)

    if _TMP_PATH_RE.search(raw):
        violations.append("forbidden_tmp_path")
    if _LONG_DIGIT_RE.search(raw) or _STANDALONE_DIGIT_RE.search(raw):
        violations.append("forbidden_12_to_19_digit_token")
    if _BELIEF_TAG_RE.search(raw):
        violations.append("forbidden_belief_tag")

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, bool):
            return
        if isinstance(node, float):
            if not math.isfinite(node):
                violations.append(f"non_finite_float:{path}")
                return
            text = f"{node:.10f}".rstrip("0").rstrip(".")
            if "." in text and len(text.split(".")[1]) > 6:
                violations.append(f"float_gt_6_decimals:{path}={node}")
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for idx, v in enumerate(node):
                _walk(v, f"{path}[{idx}]")

    _walk(parsed, "$")
    return violations


def assert_json_hygiene(obj_or_text: Any) -> None:
    """Raise ValueError if any JSON hygiene rule is violated (fail-closed)."""
    violations = check_json_hygiene(obj_or_text)
    if violations:
        raise ValueError("JSON hygiene violation(s): " + ", ".join(violations))


def canonical_kind(kind: str) -> str:
    """Normalize an ALFWorld task-type identifier to its canonical family name."""
    key = str(kind).strip().lower()
    if key not in TASK_TYPE_ALIASES:
        raise ValueError(f"Unknown ALFWorld task kind {kind!r}; expected one of {TASK_TYPES}")
    return TASK_TYPE_ALIASES[key]


def qualify(split: str, index: int | str) -> str:
    """Split-qualified qid matching EvalTower/Life-Harness: ``alfworld:<split>:<index>``."""
    return f"{SUITE}:{split}:{index}"


def split_of(qid: str) -> str | None:
    parts = str(qid).split(":")
    return parts[1] if len(parts) == 3 and parts[0] == SUITE else None


@dataclass(frozen=True)
class ReceptacleSpec:
    name: str
    rec_type: str
    openable: bool = False
    initially_open: bool = True
    is_lamp: bool = False


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    obj_type: str
    initial_receptacle: str
    is_clean: bool = False
    is_hot: bool = False
    is_cool: bool = False


@dataclass(frozen=True)
class GoalSpec:
    kind: str
    obj_type: str
    target_receptacle: str | None = None
    require_clean: bool = False
    require_hot: bool = False
    require_cool: bool = False
    require_light: bool = False
    required_count: int = 1


@dataclass(frozen=True)
class AlfworldTask:
    """Deterministic offline ALFWorld household task specification."""

    qid: str
    split: str
    index: int
    kind: str
    rel_path: str
    goal_text: str
    start_location: str
    receptacles: dict[str, ReceptacleSpec]
    objects: dict[str, ObjectSpec]
    goal: GoalSpec
    gold_trajectory: tuple[str, ...]

    @property
    def optimal_steps(self) -> int:
        return len(self.gold_trajectory)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "qid": self.qid,
            "split": self.split,
            "index": self.index,
            "kind": self.kind,
            "rel_path": self.rel_path,
            "goal_text": self.goal_text,
            "optimal_steps": self.optimal_steps,
        }


# ---------------------------------------------------------------------------
# Deterministic offline task pool covering all 6 canonical ALFWorld task types
# ---------------------------------------------------------------------------


def _make_base_receptacles(extra: Sequence[ReceptacleSpec]) -> dict[str, ReceptacleSpec]:
    base = [
        ReceptacleSpec("countertop 1", "countertop", openable=False, initially_open=True),
        ReceptacleSpec("cabinet 1", "cabinet", openable=True, initially_open=False),
        ReceptacleSpec("diningtable 1", "diningtable", openable=False, initially_open=True),
        ReceptacleSpec("drawer 1", "drawer", openable=True, initially_open=False),
        ReceptacleSpec("shelf 1", "shelf", openable=False, initially_open=True),
    ]
    merged = {r.name: r for r in base}
    for r in extra:
        merged[r.name] = r
    return merged


def _build_task_for_spec(
    *,
    split: str,
    index: int,
    kind: str,
    trial_tag: str,
    obj_type: str,
    source1: str,
    target: str | None,
    source2: str | None = None,
    distractors: Sequence[ObjectSpec] = (),
) -> AlfworldTask:
    kind = canonical_kind(kind)
    extra_recs: list[ReceptacleSpec] = []
    if kind == "pick_clean_then_place" or target == "sinkbasin 1" or source1 == "sinkbasin 1":
        extra_recs.append(ReceptacleSpec("sinkbasin 1", "sinkbasin"))
    if kind == "pick_heat_then_place" or target == "microwave 1" or source1 == "microwave 1":
        extra_recs.append(ReceptacleSpec("microwave 1", "microwave", openable=True, initially_open=False))
    if kind == "pick_cool_then_place" or target == "fridge 1" or source1 == "fridge 1":
        extra_recs.append(ReceptacleSpec("fridge 1", "fridge", openable=True, initially_open=False))
    if kind == "look_at_obj_in_light":
        extra_recs.append(ReceptacleSpec("desk 1", "desk"))
        extra_recs.append(ReceptacleSpec("desklamp 1", "desklamp", is_lamp=True))
    if target == "sofa 1" or source1 == "sofa 1" or source2 == "sofa 1":
        extra_recs.append(ReceptacleSpec("sofa 1", "sofa"))
    if target == "desk 1" or source1 == "desk 1" or source2 == "desk 1":
        extra_recs.append(ReceptacleSpec("desk 1", "desk"))

    receptacles = _make_base_receptacles(extra_recs)
    if source1 not in receptacles:
        raise ValueError(f"Unknown source1 {source1!r}")
    if target is not None and target not in receptacles:
        raise ValueError(f"Unknown target {target!r}")
    if source2 is not None and source2 not in receptacles:
        raise ValueError(f"Unknown source2 {source2!r}")

    obj1_name = f"{obj_type} 1"
    objects: dict[str, ObjectSpec] = {
        obj1_name: ObjectSpec(obj1_name, obj_type, source1),
    }
    if kind == "pick_two_obj_and_place":
        if source2 is None:
            raise ValueError("pick_two_obj_and_place requires source2")
        obj2_name = f"{obj_type} 2"
        objects[obj2_name] = ObjectSpec(obj2_name, obj_type, source2)

    for d in distractors:
        if d.name not in objects and d.initial_receptacle in receptacles:
            objects[d.name] = d

    steps: list[str] = [f"go to {source1}"]
    if receptacles[source1].openable and not receptacles[source1].initially_open:
        steps.append(f"open {source1}")
    steps.append(f"take {obj1_name} from {source1}")

    if kind == "pick_and_place":
        assert target is not None
        goal_text = f"put a {obj_type} in/on {target}."
        goal = GoalSpec(kind=kind, obj_type=obj_type, target_receptacle=target)
        steps.append(f"go to {target}")
        if receptacles[target].openable and not receptacles[target].initially_open:
            steps.append(f"open {target}")
        steps.append(f"put {obj1_name} in/on {target}")

    elif kind == "pick_clean_then_place":
        assert target is not None
        goal_text = f"put a clean {obj_type} in/on {target}."
        goal = GoalSpec(kind=kind, obj_type=obj_type, target_receptacle=target, require_clean=True)
        steps.extend([
            "go to sinkbasin 1",
            f"clean {obj1_name} with sinkbasin 1",
            f"go to {target}",
        ])
        if receptacles[target].openable and not receptacles[target].initially_open:
            steps.append(f"open {target}")
        steps.append(f"put {obj1_name} in/on {target}")

    elif kind == "pick_heat_then_place":
        assert target is not None
        goal_text = f"put a hot {obj_type} in/on {target}."
        goal = GoalSpec(kind=kind, obj_type=obj_type, target_receptacle=target, require_hot=True)
        steps.extend([
            "go to microwave 1",
            f"heat {obj1_name} with microwave 1",
            f"go to {target}",
        ])
        if receptacles[target].openable and not receptacles[target].initially_open:
            steps.append(f"open {target}")
        steps.append(f"put {obj1_name} in/on {target}")

    elif kind == "pick_cool_then_place":
        assert target is not None
        goal_text = f"put a cool {obj_type} in/on {target}."
        goal = GoalSpec(kind=kind, obj_type=obj_type, target_receptacle=target, require_cool=True)
        steps.extend([
            "go to fridge 1",
            f"cool {obj1_name} with fridge 1",
            f"go to {target}",
        ])
        if receptacles[target].openable and not receptacles[target].initially_open:
            steps.append(f"open {target}")
        steps.append(f"put {obj1_name} in/on {target}")

    elif kind == "look_at_obj_in_light":
        goal_text = f"examine the {obj_type} with the desklamp."
        goal = GoalSpec(kind=kind, obj_type=obj_type, require_light=True)
        steps.extend([
            "go to desklamp 1",
            "use desklamp 1",
        ])

    elif kind == "pick_two_obj_and_place":
        assert target is not None and source2 is not None
        obj2_name = f"{obj_type} 2"
        goal_text = f"put two {obj_type} in/on {target}."
        goal = GoalSpec(kind=kind, obj_type=obj_type, target_receptacle=target, required_count=2)
        steps.append(f"go to {target}")
        target_was_opened = False
        if receptacles[target].openable and not receptacles[target].initially_open:
            steps.append(f"open {target}")
            target_was_opened = True
        steps.append(f"put {obj1_name} in/on {target}")
        steps.append(f"go to {source2}")
        if (
            receptacles[source2].openable
            and not receptacles[source2].initially_open
            and not (source2 == source1)
            and not (source2 == target and target_was_opened)
        ):
            steps.append(f"open {source2}")
        steps.append(f"take {obj2_name} from {source2}")
        steps.append(f"go to {target}")
        steps.append(f"put {obj2_name} in/on {target}")

    else:
        raise ValueError(f"Unhandled task kind {kind!r}")

    split_dir = "train" if split == TRAIN_SPLIT else "valid_unseen"
    rel_path = f"json_2.1.1/{split_dir}/{kind}-{obj_type}-{trial_tag}/game.tw-pddl"
    return AlfworldTask(
        qid=qualify(split, index),
        split=split,
        index=index,
        kind=kind,
        rel_path=rel_path,
        goal_text=goal_text,
        start_location="middle of room",
        receptacles=receptacles,
        objects=objects,
        goal=goal,
        gold_trajectory=tuple(steps),
    )


def build_task_pool() -> tuple[list[AlfworldTask], list[AlfworldTask], str]:
    """Build deterministic offline ``train_valid`` (24 tasks) and sealed ``new_std`` (12 tasks)."""
    train_blueprints: list[dict[str, Any]] = [
        # 1. pick_and_place (4)
        {"kind": "pick_and_place", "obj_type": "mug", "source1": "countertop 1", "target": "cabinet 1", "tag": "t0",
         "distractors": [ObjectSpec("plate 1", "plate", "diningtable 1")]},
        {"kind": "pick_and_place", "obj_type": "book", "source1": "shelf 1", "target": "diningtable 1", "tag": "t1",
         "distractors": [ObjectSpec("pen 1", "pen", "drawer 1")]},
        {"kind": "pick_and_place", "obj_type": "keychain", "source1": "cabinet 1", "target": "drawer 1", "tag": "t2",
         "distractors": [ObjectSpec("mug 2", "mug", "countertop 1")]},
        {"kind": "pick_and_place", "obj_type": "plate", "source1": "drawer 1", "target": "shelf 1", "tag": "t3",
         "distractors": [ObjectSpec("bowl 1", "bowl", "cabinet 1")]},
        # 2. pick_clean_then_place (4)
        {"kind": "pick_clean_then_place", "obj_type": "apple", "source1": "countertop 1", "target": "cabinet 1", "tag": "t0",
         "distractors": [ObjectSpec("knife 1", "knife", "drawer 1")]},
        {"kind": "pick_clean_then_place", "obj_type": "plate", "source1": "diningtable 1", "target": "shelf 1", "tag": "t1",
         "distractors": [ObjectSpec("spoon 1", "spoon", "countertop 1")]},
        {"kind": "pick_clean_then_place", "obj_type": "mug", "source1": "cabinet 1", "target": "diningtable 1", "tag": "t2",
         "distractors": [ObjectSpec("fork 1", "fork", "countertop 1")]},
        {"kind": "pick_clean_then_place", "obj_type": "bowl", "source1": "shelf 1", "target": "countertop 1", "tag": "t3",
         "distractors": [ObjectSpec("cup 1", "cup", "cabinet 1")]},
        # 3. pick_heat_then_place (4)
        {"kind": "pick_heat_then_place", "obj_type": "potato", "source1": "countertop 1", "target": "diningtable 1", "tag": "t0",
         "distractors": [ObjectSpec("bread 1", "bread", "cabinet 1")]},
        {"kind": "pick_heat_then_place", "obj_type": "tomato", "source1": "cabinet 1", "target": "countertop 1", "tag": "t1",
         "distractors": [ObjectSpec("apple 2", "apple", "shelf 1")]},
        {"kind": "pick_heat_then_place", "obj_type": "egg", "source1": "drawer 1", "target": "shelf 1", "tag": "t2",
         "distractors": [ObjectSpec("mug 2", "mug", "diningtable 1")]},
        {"kind": "pick_heat_then_place", "obj_type": "mug", "source1": "shelf 1", "target": "cabinet 1", "tag": "t3",
         "distractors": [ObjectSpec("plate 2", "plate", "countertop 1")]},
        # 4. pick_cool_then_place (4)
        {"kind": "pick_cool_then_place", "obj_type": "lettuce", "source1": "countertop 1", "target": "diningtable 1", "tag": "t0",
         "distractors": [ObjectSpec("potato 2", "potato", "shelf 1")]},
        {"kind": "pick_cool_then_place", "obj_type": "apple", "source1": "diningtable 1", "target": "cabinet 1", "tag": "t1",
         "distractors": [ObjectSpec("bread 2", "bread", "countertop 1")]},
        {"kind": "pick_cool_then_place", "obj_type": "tomato", "source1": "shelf 1", "target": "countertop 1", "tag": "t2",
         "distractors": [ObjectSpec("bowl 2", "bowl", "drawer 1")]},
        {"kind": "pick_cool_then_place", "obj_type": "mug", "source1": "cabinet 1", "target": "shelf 1", "tag": "t3",
         "distractors": [ObjectSpec("spoon 2", "spoon", "countertop 1")]},
        # 5. look_at_obj_in_light (4)
        {"kind": "look_at_obj_in_light", "obj_type": "book", "source1": "shelf 1", "target": None, "tag": "t0",
         "distractors": [ObjectSpec("pen 1", "pen", "desk 1")]},
        {"kind": "look_at_obj_in_light", "obj_type": "cd", "source1": "drawer 1", "target": None, "tag": "t1",
         "distractors": [ObjectSpec("keychain 2", "keychain", "countertop 1")]},
        {"kind": "look_at_obj_in_light", "obj_type": "statue", "source1": "desk 1", "target": None, "tag": "t2",
         "distractors": [ObjectSpec("book 2", "book", "shelf 1")]},
        {"kind": "look_at_obj_in_light", "obj_type": "creditcard", "source1": "cabinet 1", "target": None, "tag": "t3",
         "distractors": [ObjectSpec("mug 2", "mug", "desk 1")]},
        # 6. pick_two_obj_and_place (4)
        {"kind": "pick_two_obj_and_place", "obj_type": "pillow", "source1": "shelf 1", "source2": "diningtable 1", "target": "sofa 1", "tag": "t0",
         "distractors": [ObjectSpec("remote 1", "remote", "countertop 1")]},
        {"kind": "pick_two_obj_and_place", "obj_type": "mug", "source1": "countertop 1", "source2": "shelf 1", "target": "cabinet 1", "tag": "t1",
         "distractors": [ObjectSpec("plate 2", "plate", "diningtable 1")]},
        {"kind": "pick_two_obj_and_place", "obj_type": "cd", "source1": "desk 1", "source2": "cabinet 1", "target": "drawer 1", "tag": "t2",
         "distractors": [ObjectSpec("pen 2", "pen", "shelf 1")]},
        {"kind": "pick_two_obj_and_place", "obj_type": "pencil", "source1": "drawer 1", "source2": "countertop 1", "target": "desk 1", "tag": "t3",
         "distractors": [ObjectSpec("book 2", "book", "sofa 1")]},
    ]

    test_blueprints: list[dict[str, Any]] = [
        {"kind": "pick_and_place", "obj_type": "saltshaker", "source1": "countertop 1", "target": "cabinet 1", "tag": "s0"},
        {"kind": "pick_and_place", "obj_type": "watch", "source1": "drawer 1", "target": "shelf 1", "tag": "s1"},
        {"kind": "pick_clean_then_place", "obj_type": "fork", "source1": "diningtable 1", "target": "drawer 1", "tag": "s0"},
        {"kind": "pick_clean_then_place", "obj_type": "ladle", "source1": "countertop 1", "target": "cabinet 1", "tag": "s1"},
        {"kind": "pick_heat_then_place", "obj_type": "bread", "source1": "cabinet 1", "target": "diningtable 1", "tag": "s0"},
        {"kind": "pick_heat_then_place", "obj_type": "potato", "source1": "shelf 1", "target": "countertop 1", "tag": "s1"},
        {"kind": "pick_cool_then_place", "obj_type": "winebottle", "source1": "countertop 1", "target": "diningtable 1", "tag": "s0"},
        {"kind": "pick_cool_then_place", "obj_type": "cup", "source1": "cabinet 1", "target": "shelf 1", "tag": "s1"},
        {"kind": "look_at_obj_in_light", "obj_type": "alarmclock", "source1": "shelf 1", "target": None, "tag": "s0"},
        {"kind": "look_at_obj_in_light", "obj_type": "newspaper", "source1": "desk 1", "target": None, "tag": "s1"},
        {"kind": "pick_two_obj_and_place", "obj_type": "candle", "source1": "shelf 1", "source2": "cabinet 1", "target": "diningtable 1", "tag": "s0"},
        {"kind": "pick_two_obj_and_place", "obj_type": "bowl", "source1": "countertop 1", "source2": "drawer 1", "target": "cabinet 1", "tag": "s1"},
    ]

    train_tasks = [
        _build_task_for_spec(
            split=TRAIN_SPLIT,
            index=idx,
            kind=bp["kind"],
            trial_tag=bp["tag"],
            obj_type=bp["obj_type"],
            source1=bp["source1"],
            target=bp.get("target"),
            source2=bp.get("source2"),
            distractors=bp.get("distractors", ()),
        )
        for idx, bp in enumerate(train_blueprints)
    ]
    test_tasks = [
        _build_task_for_spec(
            split=TEST_SPLIT,
            index=idx,
            kind=bp["kind"],
            trial_tag=bp["tag"],
            obj_type=bp["obj_type"],
            source1=bp["source1"],
            target=bp.get("target"),
            source2=bp.get("source2"),
            distractors=bp.get("distractors", ()),
        )
        for idx, bp in enumerate(test_blueprints)
    ]

    split_index: dict[str, list[str]] = {}
    for task in train_tasks:
        split_index.setdefault(task.kind, []).append(task.rel_path)
    pool_sha = _sha256_text(_canonical_json(split_index))
    return train_tasks, test_tasks, pool_sha


# ---------------------------------------------------------------------------
# Deterministic EvalTower slice rotation & seed pinning (R1/R3 compatible)
# ---------------------------------------------------------------------------


def slice_seed(base_seed: int, rotation: int) -> int:
    """Deterministic 32-bit rotation seed from ``(base_seed, rotation)`` (<= 10 decimal digits)."""
    payload = f"alfworld-slice-v1\x00{int(base_seed)}\x00{int(rotation)}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16)


def sealed_qids(tasks: Sequence[AlfworldTask]) -> list[str]:
    """R3: every qid of the sealed ``new_std`` TEST split (used only for exclusion/sealing)."""
    return [t.qid for t in tasks if t.split == TEST_SPLIT]


def draw_slice(
    tasks: Sequence[AlfworldTask],
    n: int = DEFAULT_SLICE_N,
    seed: int = DEFAULT_BASE_SEED,
    *,
    exclude_qids: Iterable[str] | None = None,
) -> list[AlfworldTask]:
    """Seeded stratified round-robin draw of up to ``n`` TRAIN tasks.

    Raises ``ValueError`` if ``n <= 0`` or if any candidate is outside ``train_valid`` (R3).
    """
    if n <= 0:
        raise ValueError(f"Slice size n must be positive, got {n}")
    excluded = {str(q) for q in (exclude_qids or ())}
    for task in tasks:
        if task.split != TRAIN_SPLIT:
            raise ValueError(
                f"R3: refusing to draw from split {task.split!r}; only {TRAIN_SPLIT!r} is drawable"
            )

    rng = random.Random(seed)
    by_kind: dict[str, list[AlfworldTask]] = {}
    for task in tasks:
        if task.qid not in excluded:
            by_kind.setdefault(task.kind, []).append(task)
    kinds = sorted(by_kind)
    rng.shuffle(kinds)
    for kind in kinds:
        rng.shuffle(by_kind[kind])

    picked: list[AlfworldTask] = []
    while len(picked) < n and any(by_kind.values()):
        for kind in kinds:
            if by_kind[kind] and len(picked) < n:
                picked.append(by_kind[kind].pop())
    return picked


def slice_identity(picked: Sequence[AlfworldTask], data_sha: str) -> str:
    h = hashlib.sha256(data_sha.encode("utf-8"))
    for task in picked:
        h.update(b"\x00" + task.qid.encode("utf-8"))
    return h.hexdigest()


def core_id_suffix(picked: Sequence[AlfworldTask], data_sha: str) -> str:
    """Deterministic EvalTower ``core_id`` suffix for a drawn slice."""
    return f"_alfw{len(picked)}_{slice_identity(picked, data_sha)[:8]}"


def slice_questions(
    picked: Sequence[AlfworldTask],
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    data_sha: str = "",
) -> list[dict[str, Any]]:
    """Question-shaped identity rows matching ``eval_tower.py`` / ``alfworld_suite.py``."""
    return [
        {
            "suite": SUITE,
            "id": task.qid,
            "qid": task.qid,
            "prompt": f"alfworld:{task.rel_path}",
            "expected": "won",
            "scoring_method": "episode_success",
            "scoring_config": {
                "split": task.split,
                "kind": task.kind,
                "max_steps": max_steps,
                "data_sha256": data_sha,
            },
        }
        for task in picked
    ]


# ---------------------------------------------------------------------------
# Stateful offline ALFWorld environment + admissibility & step verifier
# ---------------------------------------------------------------------------


def verify_action_admissible(action: Any, admissible: Sequence[str]) -> tuple[bool, str]:
    """Normalize an action string and verify exact membership in ``admissible``."""
    if not isinstance(action, str):
        return False, ""
    normalized = " ".join(action.strip().split())
    if not normalized:
        return False, ""
    return (normalized in admissible), normalized


def verify_step_budget(steps: int, max_steps: int) -> None:
    """Validate step budget invariants (fail closed on invalid max_steps or budget overrun)."""
    if max_steps <= 0:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if steps > max_steps:
        raise ValueError(f"steps ({steps}) exceeded max_steps ({max_steps})")


@dataclass
class _ObjState:
    name: str
    obj_type: str
    location: str
    is_clean: bool = False
    is_hot: bool = False
    is_cool: bool = False
    examined_in_light: bool = False


class OfflineAlfworldEnv:
    """Deterministic stateful household text-game environment for all 6 ALFWorld task types."""

    def __init__(self, task: AlfworldTask):
        self.task = task
        self.location: str = task.start_location
        self.receptacle_open: dict[str, bool] = {}
        self.lamp_on: dict[str, bool] = {}
        self.objects: dict[str, _ObjState] = {}
        self.inventory: str | None = None
        self._reset_done = False

    def reset(self) -> tuple[str, list[str]]:
        self.location = self.task.start_location
        self.receptacle_open = {
            name: spec.initially_open for name, spec in self.task.receptacles.items()
        }
        self.lamp_on = {
            name: False for name, spec in self.task.receptacles.items() if spec.is_lamp
        }
        self.objects = {
            name: _ObjState(
                name=spec.name,
                obj_type=spec.obj_type,
                location=spec.initial_receptacle,
                is_clean=spec.is_clean,
                is_hot=spec.is_hot,
                is_cool=spec.is_cool,
                examined_in_light=False,
            )
            for name, spec in self.task.objects.items()
        }
        self.inventory = None
        self._reset_done = True
        obs = (
            f"You are in the {self.location}. "
            f"You see: {', '.join(sorted(self.task.receptacles))}. "
            f"Your task is to: {self.task.goal_text}"
        )
        return obs, self.admissible_commands()

    def _objects_at(self, receptacle: str) -> list[str]:
        return sorted(
            name for name, st in self.objects.items() if st.location == receptacle
        )

    def _describe_location(self) -> str:
        if self.location not in self.task.receptacles:
            return f"You are in the {self.location}."
        spec = self.task.receptacles[self.location]
        if spec.openable and not self.receptacle_open[self.location]:
            return f"The {self.location} is closed."
        items = self._objects_at(self.location)
        if spec.is_lamp:
            state = "on" if self.lamp_on.get(self.location, False) else "off"
            return f"At {self.location} (turned {state}), you see: {', '.join(items) or 'nothing'}."
        if items:
            return f"On/in the {self.location}, you see {', '.join(items)}."
        return f"On/in the {self.location}, you see nothing."

    def admissible_commands(self) -> list[str]:
        if not self._reset_done:
            raise RuntimeError("Environment must be reset() before querying admissible commands")
        cmds: list[str] = ["inventory", "look"]
        for rec in sorted(self.task.receptacles):
            if rec != self.location:
                cmds.append(f"go to {rec}")
        if self.location in self.task.receptacles:
            spec = self.task.receptacles[self.location]
            is_open = self.receptacle_open[self.location]
            if spec.openable:
                cmds.append(f"close {self.location}" if is_open else f"open {self.location}")
            if not spec.openable or is_open:
                if self.inventory is None:
                    for obj_name in self._objects_at(self.location):
                        cmds.append(f"take {obj_name} from {self.location}")
                else:
                    cmds.append(f"put {self.inventory} in/on {self.location}")
            if self.inventory is not None:
                if spec.rec_type == "sinkbasin":
                    cmds.append(f"clean {self.inventory} with {self.location}")
                elif spec.rec_type == "microwave":
                    cmds.append(f"heat {self.inventory} with {self.location}")
                elif spec.rec_type == "fridge":
                    cmds.append(f"cool {self.inventory} with {self.location}")
            if spec.is_lamp:
                cmds.append(f"use {self.location}")
            cmds.append(f"examine {self.location}")
        if self.inventory is not None:
            cmds.append(f"examine {self.inventory}")
        return sorted(cmds)

    def _check_won(self) -> bool:
        goal = self.task.goal
        candidates = [st for st in self.objects.values() if st.obj_type == goal.obj_type]
        if not candidates:
            return False
        if goal.kind == "look_at_obj_in_light":
            return any(st.examined_in_light for st in candidates)

        assert goal.target_receptacle is not None
        matching = 0
        for st in candidates:
            if st.location != goal.target_receptacle:
                continue
            if goal.require_clean and not st.is_clean:
                continue
            if goal.require_hot and not st.is_hot:
                continue
            if goal.require_cool and not st.is_cool:
                continue
            matching += 1
        return matching >= goal.required_count

    def step(self, action: str) -> tuple[str, bool, bool, list[str], bool]:
        """Execute one action. Returns ``(observation, won, done, admissible, valid)``."""
        if not self._reset_done:
            raise RuntimeError("Environment must be reset() before step()")
        admissible = self.admissible_commands()
        valid, norm = verify_action_admissible(action, admissible)
        if not valid:
            return "Nothing happens.", False, False, admissible, False

        obs = "Nothing happens."
        if norm == "look":
            obs = self._describe_location()
        elif norm == "inventory":
            obs = f"You are carrying: {self.inventory}." if self.inventory else "You are not carrying anything."
        elif norm.startswith("go to "):
            rec = norm[len("go to "):]
            self.location = rec
            obs = self._describe_location()
        elif norm.startswith("open "):
            rec = norm[len("open "):]
            self.receptacle_open[rec] = True
            items = self._objects_at(rec)
            obs = f"You open the {rec}. In it, you see {', '.join(items) or 'nothing'}."
        elif norm.startswith("close "):
            rec = norm[len("close "):]
            self.receptacle_open[rec] = False
            obs = f"You close the {rec}."
        elif norm.startswith("take ") and " from " in norm:
            obj_name, rec = norm[len("take "):].split(" from ", 1)
            self.objects[obj_name].location = "inventory"
            self.inventory = obj_name
            obs = f"You pick up the {obj_name} from the {rec}."
        elif norm.startswith("put ") and " in/on " in norm:
            obj_name, rec = norm[len("put "):].split(" in/on ", 1)
            self.objects[obj_name].location = rec
            self.inventory = None
            obs = f"You put the {obj_name} in/on the {rec}."
        elif norm.startswith("clean ") and " with " in norm:
            obj_name, rec = norm[len("clean "):].split(" with ", 1)
            self.objects[obj_name].is_clean = True
            obs = f"You clean the {obj_name} using the {rec}."
        elif norm.startswith("heat ") and " with " in norm:
            obj_name, rec = norm[len("heat "):].split(" with ", 1)
            st = self.objects[obj_name]
            st.is_hot = True
            st.is_cool = False
            obs = f"You heat the {obj_name} using the {rec}."
        elif norm.startswith("cool ") and " with " in norm:
            obj_name, rec = norm[len("cool "):].split(" with ", 1)
            st = self.objects[obj_name]
            st.is_cool = True
            st.is_hot = False
            obs = f"You cool the {obj_name} using the {rec}."
        elif norm.startswith("use "):
            rec = norm[len("use "):]
            self.lamp_on[rec] = True
            if self.inventory is not None:
                self.objects[self.inventory].examined_in_light = True
                obs = f"You turn on the {rec} and examine the {self.inventory} under the light."
            else:
                obs = f"You turn on the {rec}."
        elif norm.startswith("examine "):
            target = norm[len("examine "):]
            if target == self.inventory:
                st = self.objects[target]
                obs = (
                    f"Examining {target}: clean={st.is_clean}, hot={st.is_hot}, "
                    f"cool={st.is_cool}, lit={st.examined_in_light}."
                )
            else:
                obs = self._describe_location()

        won = self._check_won()
        done = won
        return obs, won, done, self.admissible_commands(), True


# ---------------------------------------------------------------------------
# Policies, Runner, EvalTower Projection, and Telemetry
# ---------------------------------------------------------------------------


PolicyFn = Callable[[str, list[str], int, AlfworldTask], str]


def gold_oracle_policy(
    observation: str, admissible: list[str], step: int, task: AlfworldTask
) -> str:
    """Deterministic gold-trajectory policy for oracle verification."""
    del observation, admissible
    idx = step - 1
    if 0 <= idx < len(task.gold_trajectory):
        return task.gold_trajectory[idx]
    return "look"


def run_episode(
    task: AlfworldTask,
    policy: PolicyFn,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    strict_admissibility: bool = True,
    repeat_limit: int = REPEAT_LIMIT,
) -> dict[str, Any]:
    """Run one deterministic offline episode with step-budget & admissibility verification."""
    verify_step_budget(0, max_steps)
    if repeat_limit <= 0:
        raise ValueError(f"repeat_limit must be >= 1, got {repeat_limit}")

    env = OfflineAlfworldEnv(task)
    observation, admissible = env.reset()

    prompt_chars = len(TASK_INSTRUCTION) + len(observation) + sum(len(a) for a in admissible)
    completion_chars = 0
    steps_taken = 0
    admissible_steps = 0
    invalid_actions = 0
    recent_actions: list[str] = []
    status = "solver_limit"
    detail = "step_cap"
    won = False
    trace: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        steps_taken = step
        action = policy(observation, list(admissible), step, task)
        completion_chars += len(str(action))
        is_valid, norm_action = verify_action_admissible(action, admissible)
        if not is_valid:
            invalid_actions += 1
            trace.append(
                {
                    "step": step,
                    "action": str(action),
                    "admissible": False,
                    "won": False,
                }
            )
            if strict_admissibility:
                status = "candidate_error"
                detail = f"inadmissible_action:{norm_action or 'empty'}"[:120]
                break
            recent_actions.append(norm_action or "<invalid>")
            if len(recent_actions) >= repeat_limit and len(set(recent_actions[-repeat_limit:])) == 1:
                status = "candidate_error"
                detail = "repeated_action"
                break
            observation = "Nothing happens."
            prompt_chars += len(observation)
            continue

        obs_next, won, done, admissible_next, step_valid = env.step(norm_action)
        assert step_valid is True
        admissible_steps += 1
        recent_actions.append(norm_action)
        trace.append(
            {
                "step": step,
                "action": norm_action,
                "admissible": True,
                "won": won,
            }
        )
        observation = obs_next
        admissible = admissible_next
        prompt_chars += len(observation) + sum(len(a) for a in admissible)

        if won:
            status = "completed"
            detail = "won"
            break
        if done:
            status = "completed"
            detail = "done_without_win"
            break
        if len(recent_actions) >= repeat_limit and len(set(recent_actions[-repeat_limit:])) == 1:
            status = "candidate_error"
            detail = "repeated_action"
            break

    total_actions = admissible_steps + invalid_actions
    step_efficiency = _round6(task.optimal_steps / steps_taken) if (won and steps_taken > 0) else 0.0
    admissible_rate = _round6(admissible_steps / total_actions) if total_actions > 0 else 0.0
    tokens_prompt = max(1, prompt_chars // 4)
    tokens_completion = max(1, completion_chars // 4) if completion_chars > 0 else 0

    return {
        "qid": task.qid,
        "split": task.split,
        "index": task.index,
        "kind": task.kind,
        "game": task.rel_path,
        "success": 1 if won else 0,
        "won": won,
        "status": status,
        "detail": detail,
        "steps": steps_taken,
        "optimal_steps": task.optimal_steps,
        "step_efficiency": step_efficiency,
        "admissible_steps": admissible_steps,
        "invalid_actions": invalid_actions,
        "admissible_action_rate": admissible_rate,
        "model_calls": steps_taken,
        "tokens_prompt": tokens_prompt,
        "tokens_completion": tokens_completion,
        "elapsed_s": _round6(0.001 * steps_taken),
        "trace": trace,
    }


def verify_trajectory(
    task: AlfworldTask,
    actions: Sequence[str],
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    strict_admissibility: bool = True,
) -> dict[str, Any]:
    """Replay a fixed action sequence through ``run_episode`` and return its verdict."""
    action_list = list(actions)

    def _scripted_policy(
        observation: str, admissible: list[str], step: int, _task: AlfworldTask
    ) -> str:
        del observation, admissible
        idx = step - 1
        if 0 <= idx < len(action_list):
            return action_list[idx]
        return "look"

    return run_episode(
        task,
        _scripted_policy,
        max_steps=max_steps,
        strict_admissibility=strict_admissibility,
    )


def to_eval_tower_question_result(
    row: Mapping[str, Any],
    task: AlfworldTask | None = None,
    *,
    route_used: str = "offline_oracle",
    eval_batch_id: str = "alfworld_offline_v1",
) -> dict[str, Any]:
    """Project an episode row into the ``eval_tower._alfworld_question_results`` schema."""
    status = str(row.get("status") or "candidate_error")
    if status not in STATUSES:
        status = "candidate_error"
    detail = str(row.get("detail") or "")
    success = bool(int(row.get("success") or 0))
    if status == "infra_error":
        disposition, error, infra_reason = (
            "infra_failed",
            f"alfworld_infra: {detail}"[:200],
            detail.split(":", 1)[0],
        )
    elif status == "candidate_error":
        disposition, error, infra_reason = (
            "task_failed",
            f"alfworld_candidate_error: {detail}"[:200],
            "",
        )
    else:
        disposition, error, infra_reason = "scored", None, ""

    qid = str(row.get("qid") or (task.qid if task else ""))
    rel_path = task.rel_path if task else str(row.get("game") or "")
    return {
        "question_id": qid,
        "qid": qid,
        "suite": SUITE,
        "prompt": f"alfworld:{rel_path}",
        "expected": "won",
        "answer": detail,
        "correct": success,
        "error": error,
        "disposition": disposition,
        "infra_reason": infra_reason,
        "tokens_generated": int(row.get("tokens_completion") or 0),
        "elapsed_s": _round6(float(row.get("elapsed_s") or 0.0)),
        "route_used": route_used,
        "scoring_method": "episode_success",
        "eval_partition": PARTITION,
        "eval_batch_id": eval_batch_id,
        "tools_used": int(row.get("model_calls") or 0),
        "tools_called": [TAKE_ACTION_TOOL["function"]["name"]] if row.get("model_calls") else [],
        "details": {
            "rigor_status": status,
            "alfworld": {
                "split": task.split if task else str(row.get("split") or ""),
                "index": row.get("index"),
                "kind": task.kind if task else str(row.get("kind") or ""),
                "steps": int(row.get("steps") or 0),
                "optimal_steps": int(row.get("optimal_steps") or 0),
                "step_efficiency": _round6(float(row.get("step_efficiency") or 0.0)),
                "outcome": detail[:120],
                "tokens_prompt": int(row.get("tokens_prompt") or 0),
            },
        },
    }


def status_split(rows: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    split = {s: 0 for s in STATUSES}
    for r in rows:
        s = str(r.get("status") or "")
        split[s if s in split else "candidate_error"] += 1
    return split


def summarize_runs(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute structured score, R4 status split, and efficiency telemetry."""
    n = len(rows)
    scored = [r for r in rows if r.get("status") != "infra_error"]
    won_rows = [r for r in rows if int(r.get("success") or 0) == 1]
    successes = len(won_rows)
    total_steps = sum(int(r.get("steps") or 0) for r in rows)
    total_optimal = sum(int(r.get("optimal_steps") or 0) for r in rows)
    won_steps = sum(int(r.get("steps") or 0) for r in won_rows)
    won_optimal = sum(int(r.get("optimal_steps") or 0) for r in won_rows)
    total_adm = sum(int(r.get("admissible_steps") or 0) for r in rows)
    total_acts = total_adm + sum(int(r.get("invalid_actions") or 0) for r in rows)
    tokens_prompt = sum(int(r.get("tokens_prompt") or 0) for r in rows)
    tokens_completion = sum(int(r.get("tokens_completion") or 0) for r in rows)

    by_kind: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_kind.setdefault(str(r.get("kind") or "unknown"), []).append(r)

    per_family: dict[str, Any] = {}
    for kind in sorted(by_kind):
        sub = by_kind[kind]
        sub_won = [r for r in sub if int(r.get("success") or 0) == 1]
        sub_steps = sum(int(r.get("steps") or 0) for r in sub)
        sub_won_steps = sum(int(r.get("steps") or 0) for r in sub_won)
        sub_won_opt = sum(int(r.get("optimal_steps") or 0) for r in sub_won)
        per_family[kind] = {
            "n": len(sub),
            "successes": len(sub_won),
            "success_rate": _round6(len(sub_won) / len(sub)) if sub else 0.0,
            "mean_steps": _round6(sub_steps / len(sub)) if sub else 0.0,
            "mean_optimal_steps": _round6(
                sum(int(r.get("optimal_steps") or 0) for r in sub) / len(sub)
            )
            if sub
            else 0.0,
            "step_efficiency": _round6(sub_won_opt / sub_won_steps) if sub_won_steps > 0 else 0.0,
        }

    return {
        "n": n,
        "scored_n": len(scored),
        "successes": successes,
        "success_rate": _round6(successes / len(scored)) if scored else 0.0,
        "status_split": status_split(rows),
        "total_steps": total_steps,
        "total_optimal_steps": total_optimal,
        "mean_steps": _round6(total_steps / n) if n else 0.0,
        "mean_optimal_steps": _round6(total_optimal / n) if n else 0.0,
        "step_efficiency": _round6(won_optimal / won_steps) if won_steps > 0 else 0.0,
        "admissible_action_rate": _round6(total_adm / total_acts) if total_acts > 0 else 0.0,
        "tokens_prompt": tokens_prompt,
        "tokens_completion": tokens_completion,
        "total_tokens": tokens_prompt + tokens_completion,
        "elapsed_s": _round6(sum(float(r.get("elapsed_s") or 0.0) for r in rows)),
        "per_family": per_family,
    }


# ---------------------------------------------------------------------------
# Fail-closed guard checks & CLI modes
# ---------------------------------------------------------------------------


def verify_fail_closed_guards(
    train_tasks: Sequence[AlfworldTask],
    test_tasks: Sequence[AlfworldTask],
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> dict[str, Any]:
    """Exercise all fail-closed verifier guards: invalid action, repeat limit, step cap, R3 seal."""
    sample = train_tasks[0]

    # 1. Inadmissible action must fail closed as candidate_error
    bad_action_row = verify_trajectory(
        sample,
        ["teleport to moon"],
        max_steps=max_steps,
        strict_admissibility=True,
    )
    assert bad_action_row["success"] == 0
    assert bad_action_row["status"] == "candidate_error"
    assert bad_action_row["detail"].startswith("inadmissible_action")

    # 2. Repeated admissible action (3x) must fail closed as candidate_error
    repeat_row = verify_trajectory(
        sample,
        ["look", "look", "look", "look"],
        max_steps=max_steps,
        strict_admissibility=True,
    )
    assert repeat_row["success"] == 0
    assert repeat_row["status"] == "candidate_error"
    assert repeat_row["detail"] == "repeated_action"
    assert repeat_row["steps"] == REPEAT_LIMIT

    # 3. Step-cap exhaustion with alternating valid actions must fail closed as solver_limit
    step_cap_row = verify_trajectory(
        sample,
        ["look", "inventory", "look", "inventory"],
        max_steps=4,
        strict_admissibility=True,
    )
    assert step_cap_row["success"] == 0
    assert step_cap_row["status"] == "solver_limit"
    assert step_cap_row["detail"] == "step_cap"
    assert step_cap_row["steps"] == 4

    # 4. R3 sealed split draw must raise ValueError
    sealed_refused = False
    try:
        draw_slice(test_tasks, n=3, seed=slice_seed(DEFAULT_BASE_SEED, 0))
    except ValueError as exc:
        sealed_refused = "R3:" in str(exc)
    assert sealed_refused, "R3 failed to refuse drawing from sealed new_std split"

    return {
        "all_passed": True,
        "invalid_action_rejected": {
            "passed": True,
            "status": bad_action_row["status"],
            "detail": bad_action_row["detail"],
        },
        "repeated_action_rejected": {
            "passed": True,
            "status": repeat_row["status"],
            "detail": repeat_row["detail"],
            "steps": repeat_row["steps"],
        },
        "step_cap_rejected": {
            "passed": True,
            "status": step_cap_row["status"],
            "detail": step_cap_row["detail"],
            "steps": step_cap_row["steps"],
        },
        "sealed_split_refused": {
            "passed": True,
            "sealed_split": TEST_SPLIT,
            "sealed_count": len(test_tasks),
        },
    }


def _strip_trace(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k != "trace"}


def run_dry_run(
    *,
    base_seed: int = DEFAULT_BASE_SEED,
    rotation: int = DEFAULT_ROTATION,
    n: int = DEFAULT_SLICE_N,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> dict[str, Any]:
    """Dry-run mode: verify rotating EvalTower slice stability & offline slice oracle."""
    train_tasks, test_tasks, pool_sha = build_task_pool()
    sealed = sealed_qids(test_tasks)
    rotations_preview: list[dict[str, Any]] = []
    for offset in range(3):
        rot_idx = rotation + offset
        rot_seed = slice_seed(base_seed, rot_idx)
        picked = draw_slice(train_tasks, n=n, seed=rot_seed, exclude_qids=sealed)
        rotations_preview.append(
            {
                "rotation": rot_idx,
                "slice_seed": rot_seed,
                "core_id_suffix": core_id_suffix(picked, pool_sha),
                "qids": [t.qid for t in picked],
                "kinds": [t.kind for t in picked],
            }
        )

    primary_seed = slice_seed(base_seed, rotation)
    primary_slice = draw_slice(train_tasks, n=n, seed=primary_seed, exclude_qids=sealed)
    primary_rows = [run_episode(t, gold_oracle_policy, max_steps=max_steps) for t in primary_slice]
    question_results = [
        to_eval_tower_question_result(r, t) for r, t in zip(primary_rows, primary_slice)
    ]

    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "dry_run",
        "suite": SUITE,
        "partition": PARTITION,
        "train_split": TRAIN_SPLIT,
        "sealed_split": TEST_SPLIT,
        "pool_sha256": pool_sha,
        "train_pool_size": len(train_tasks),
        "sealed_pool_size": len(test_tasks),
        "task_types": list(TASK_TYPES),
        "base_seed": base_seed,
        "rotation": rotation,
        "slice_n": n,
        "max_steps": max_steps,
        "core_id_suffix": core_id_suffix(primary_slice, pool_sha),
        "slice_questions": slice_questions(primary_slice, max_steps=max_steps, data_sha=pool_sha),
        "slice_summary": summarize_runs(primary_rows),
        "eval_tower_question_results": question_results,
        "rotations_preview": rotations_preview,
        "hygiene_passed": True,
    }
    assert_json_hygiene(report)
    return report


def run_oracle_check(
    *,
    base_seed: int = DEFAULT_BASE_SEED,
    rotation: int = DEFAULT_ROTATION,
    n: int = DEFAULT_SLICE_N,
    max_steps: int = DEFAULT_MAX_STEPS,
) -> dict[str, Any]:
    """Oracle-check mode: run gold oracle across all 24 tasks (all 6 types) + rotating slice + negative guards."""
    train_tasks, test_tasks, pool_sha = build_task_pool()
    sealed = sealed_qids(test_tasks)

    all_rows = [run_episode(t, gold_oracle_policy, max_steps=max_steps) for t in train_tasks]
    pool_summary = summarize_runs(all_rows)

    rot_seed = slice_seed(base_seed, rotation)
    slice_tasks = draw_slice(train_tasks, n=n, seed=rot_seed, exclude_qids=sealed)
    slice_rows = [run_episode(t, gold_oracle_policy, max_steps=max_steps) for t in slice_tasks]
    slice_summary = summarize_runs(slice_rows)
    eval_tower_results = [
        to_eval_tower_question_result(r, t) for r, t in zip(slice_rows, slice_tasks)
    ]

    guards = verify_fail_closed_guards(train_tasks, test_tasks, max_steps=max_steps)
    family_counts = dict(sorted(Counter(t.kind for t in train_tasks).items()))

    report = {
        "schema_version": SCHEMA_VERSION,
        "mode": "oracle_check",
        "suite": SUITE,
        "partition": PARTITION,
        "train_split": TRAIN_SPLIT,
        "sealed_split": TEST_SPLIT,
        "pool_sha256": pool_sha,
        "task_types": list(TASK_TYPES),
        "family_counts": family_counts,
        "base_seed": base_seed,
        "rotation": rotation,
        "slice_seed": rot_seed,
        "slice_n": n,
        "max_steps": max_steps,
        "core_id_suffix": core_id_suffix(slice_tasks, pool_sha),
        "oracle_score": pool_summary["success_rate"],
        "oracle_passed": pool_summary["successes"],
        "oracle_total": pool_summary["n"],
        "pool_summary": pool_summary,
        "slice_qids": [t.qid for t in slice_tasks],
        "slice_summary": slice_summary,
        "eval_tower_question_results": eval_tower_results,
        "episode_rows": [_strip_trace(r) for r in all_rows],
        "negative_guards": guards,
        "hygiene_passed": True,
    }
    assert_json_hygiene(report)
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AP-ALFWORLD-SUITE rotating EvalTower suite & deterministic offline runner."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Run rotating slice preview & offline slice oracle.")
    mode.add_argument(
        "--oracle-check",
        action="store_true",
        help="Run full 6-family gold-trajectory oracle check, EvalTower slice check, and fail-closed guards.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED, help="Base rotation seed.")
    parser.add_argument("--rotation", type=int, default=DEFAULT_ROTATION, help="Rotation index.")
    parser.add_argument("--n", type=int, default=DEFAULT_SLICE_N, help="Rotating slice size.")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Per-episode step budget.")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        report = run_dry_run(
            base_seed=args.seed,
            rotation=args.rotation,
            n=args.n,
            max_steps=args.max_steps,
        )
    else:
        report = run_oracle_check(
            base_seed=args.seed,
            rotation=args.rotation,
            n=args.n,
            max_steps=args.max_steps,
        )

    rendered = json.dumps(report, indent=2, sort_keys=True)
    assert_json_hygiene(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    sys.stdout.write(rendered + "\n")

    if args.oracle_check:
        ok = (
            report["oracle_passed"] == report["oracle_total"]
            and report["oracle_score"] == 1.0
            and report["negative_guards"]["all_passed"] is True
        )
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
