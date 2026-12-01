"""Freshness gate on seeded numeric ceilings in `store/inbox/` (DS41-W-23 / DS41-C48).

A stale seeded ceiling (e.g. a pre-change "~220 GB/s" CPU read ceiling before the
2026-09-21 BIOS change or 2026-11-29 E22 DDR5-5600 / DF-interleave reset) must not
drive repeated planner abstentions. Every hard numeric ceiling seeded into
`store/inbox/` must carry structured freshness metadata (`measured_at_utc`,
`host_config_id`, `metric`, `value`, `era`), failing closed as stale when missing.

When a planner abstention cites a stale seeded ceiling (older than
`last_host_config_change_utc`, taken under a different `host_config_id` or `era`,
or lacking required freshness metadata), a second repeated abstention on that same
ground is intercepted and routed cleanly to the typed `REMEASURE_STALE_CEILING`
disposition instead of parking or accepting another abstention.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

import yaml

from . import production

REMEASURE_STALE_CEILING = "remeasure_stale_ceiling"

E22_ERA_ID = "E22-cpu-membw-ddr5-5600-20261129"
E22_HOST_CONFIG_CHANGE_UTC = "2026-11-29T00:00:00Z"

REQUIRED_CEILING_FIELDS = ("measured_at_utc", "host_config_id", "metric", "value", "era")

_CEILING_CONTEXT_TERMS = (
    "ceiling", "roofline", "limit", "cap", "saturated", "saturation",
    "bandwidth", "membw", "read_bw", "read bw", "bw", "gb/s", "gbps",
    "tb/s", "tbps", "tok/s", "tps",
)
_UNIT_ALIASES: dict[str, tuple[str, ...]] = {
    "gb/s": ("gb/s", "gbps", "gb per s", "gb/sec"),
    "gbps": ("gb/s", "gbps", "gb per s", "gb/sec"),
    "tb/s": ("tb/s", "tbps", "tb per s", "tb/sec"),
    "tbps": ("tb/s", "tbps", "tb per s", "tb/sec"),
    "tok/s": ("tok/s", "tps", "tokens/s", "tok/sec"),
    "tps": ("tok/s", "tps", "tokens/s", "tok/sec"),
    "ms": ("ms", "msec"),
    "us": ("us", "usec"),
    "%": ("%", "pct", "percent"),
}

_HTML_META_RE = re.compile(r"<!--\s*ceiling(?:-meta)?\s*:\s*(\{.*?\})\s*-->", re.S | re.I)
_HEADER_KV_RE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?([a-z_][a-z0-9_]*)(?:\*\*)?\s*:\s*(.+?)\s*$",
    re.I,
)
_PROSE_CEILING_RE = re.compile(
    r"(?:(?P<label>(?:read[\s_-]*)?(?:bandwidth|bw|membw|memory|stream|roofline)?[\s_-]*"
    r"(?:ceiling|cap|limit))\s*(?:[:=]|is|of|at|near|around)?\s*)?"
    r"~?\s*(?P<val>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>GB/s|GBps|TB/s|TBps|tok/s)\b"
    r"(?:\s*(?P<tail>(?:read[\s_-]*)?(?:ceiling|cap|limit|saturation|roofline|bandwidth|bw)))?",
    re.I,
)
_PROSE_LABEL_ONLY_RE = re.compile(
    r"(?:read[\s_-]*)?(?:bandwidth|bw|membw|memory|stream|roofline)?[\s_-]*"
    r"(?:ceiling|cap|limit)\s*(?:[:=]|is|of|at|near|around)?\s*~?\s*(?P<val>\d+(?:\.\d+)?)\b",
    re.I,
)


@dataclass(frozen=True)
class HostConfig:
    """Authoritative active host configuration used to evaluate ceiling freshness."""

    host_config_id: str
    last_host_config_change_utc: str
    era: str = E22_ERA_ID

    def to_dict(self) -> dict[str, str]:
        return {
            "host_config_id": self.host_config_id,
            "last_host_config_change_utc": self.last_host_config_change_utc,
            "era": self.era,
        }


def default_host_config() -> HostConfig:
    """Current host config anchored on the post-2026-11-29 E22 reset and `HOST_CHANGES`."""
    latest = _parse_utc(E22_HOST_CONFIG_CHANGE_UTC)
    for row in getattr(production, "HOST_CHANGES", ()) or ():
        applied = row.get("applied") if isinstance(row, Mapping) else None
        parsed = _parse_utc(applied)
        if parsed is not None and (latest is None or parsed > latest):
            latest = parsed
    change_utc = (
        latest.strftime("%Y-%m-%dT%H:%M:%SZ")
        if latest is not None
        else E22_HOST_CONFIG_CHANGE_UTC
    )
    return HostConfig(
        host_config_id=E22_ERA_ID,
        last_host_config_change_utc=change_utc,
        era=E22_ERA_ID,
    )


def _parse_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        text = text + "T00:00:00+00:00"
    elif text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _coerce_number(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    if isinstance(raw, str):
        cleaned = raw.strip().lstrip("~≈").strip()
        match = re.match(r"^([+-]?\d+(?:\.\d+)?)\s*([A-Za-z/%]+)?$", cleaned)
        if not match:
            return None
        val = float(match.group(1))
        return val if math.isfinite(val) else None
    return None


def _coerce_unit(raw_value: Any, explicit_unit: Any, metric: str | None) -> str | None:
    if isinstance(explicit_unit, str) and explicit_unit.strip():
        return explicit_unit.strip()
    if isinstance(raw_value, str):
        match = re.search(r"(GB/s|GBps|TB/s|TBps|tok/s|tps|ms|us|%)", raw_value, re.I)
        if match:
            return match.group(1)
    if isinstance(metric, str):
        low = metric.lower()
        if "gbps" in low or "gb_s" in low:
            return "GB/s"
        if "tbps" in low or "tb_s" in low:
            return "TB/s"
        if "tps" in low or "tok" in low:
            return "tok/s"
    return None


def _clean_text(val: Any) -> str | None:
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if isinstance(val, date):
        return f"{val.isoformat()}T00:00:00Z"
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    return stripped or None


@dataclass(frozen=True)
class SeededCeiling:
    """One hard numeric ceiling seeded in `store/inbox/` with its freshness metadata."""

    source: str
    metric: str | None
    value: float | None
    measured_at_utc: str | None
    host_config_id: str | None
    era: str | None
    unit: str | None = None
    ceiling_id: str | None = None
    from_prose_fallback: bool = False

    def ground_key(self) -> str:
        """Stable identifier for the ceiling ground cited by an abstention."""
        payload = json.dumps(
            {
                "source": self.source,
                "metric": self.metric,
                "value": self.value,
                "unit": self.unit,
                "measured_at_utc": self.measured_at_utc,
                "host_config_id": self.host_config_id,
                "era": self.era,
                "ceiling_id": self.ceiling_id,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CeilingFreshness:
    """Freshness verdict for a `SeededCeiling` against the active `HostConfig`."""

    ceiling: SeededCeiling
    is_stale: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ceiling": self.ceiling.to_dict(),
            "is_stale": self.is_stale,
            "reasons": list(self.reasons),
            "ground_key": self.ceiling.ground_key(),
        }


class RemeasureStaleCeiling(Exception):
    """Typed control disposition when an abstention repeats on a stale inbox ceiling."""

    def __init__(
        self,
        *,
        lane: str,
        stale_ceilings: Iterable[Mapping[str, Any]],
        host_config: HostConfig,
        prior_abstention_id: str | None = None,
        reason: str | None = None,
    ) -> None:
        self.lane = lane
        self.stale_ceilings = tuple(dict(item) for item in stale_ceilings)
        self.host_config = host_config
        self.prior_abstention_id = prior_abstention_id
        summary = ", ".join(
            f"{item['ceiling'].get('metric') or 'ceiling'}="
            f"{item['ceiling'].get('value')} "
            f"({'; '.join(item.get('reasons') or ['stale'])})"
            for item in self.stale_ceilings
        ) or "stale seeded inbox ceiling"
        self.reason = reason or (
            f"{REMEASURE_STALE_CEILING}: lane {lane} abstained citing stale seeded "
            f"ceiling(s) [{summary}] under host_config {host_config.host_config_id}; "
            "remeasure before accepting a second abstention on the same ground"
        )
        super().__init__(self.reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": "REMEASURE_STALE_CEILING",
            "disposition": REMEASURE_STALE_CEILING,
            "lane": self.lane,
            "reason": self.reason,
            "prior_abstention_id": self.prior_abstention_id,
            "host_config": self.host_config.to_dict(),
            "stale_ceilings": [dict(item) for item in self.stale_ceilings],
        }


def _ceiling_from_mapping(
    raw: Mapping[str, Any], *, source: str, from_prose_fallback: bool = False
) -> SeededCeiling | None:
    metric = _clean_text(raw.get("metric"))
    raw_value = raw.get("value")
    value = _coerce_number(raw_value)
    measured_at = _clean_text(raw.get("measured_at_utc"))
    host_config_id = _clean_text(raw.get("host_config_id"))
    era = _clean_text(raw.get("era"))
    ceiling_id = _clean_text(raw.get("ceiling_id") or raw.get("id"))
    unit = _coerce_unit(raw_value, raw.get("unit"), metric)
    has_ceiling_marker = any(
        k in raw
        for k in ("metric", "value", "measured_at_utc", "host_config_id", "era", "ceiling_id")
    )
    if not has_ceiling_marker:
        return None
    if value is None and metric is None and measured_at is None and host_config_id is None:
        return None
    return SeededCeiling(
        source=source,
        metric=metric,
        value=value,
        measured_at_utc=measured_at,
        host_config_id=host_config_id,
        era=era,
        unit=unit,
        ceiling_id=ceiling_id,
        from_prose_fallback=from_prose_fallback,
    )


def _extract_from_mapping(raw: Any, *, source: str) -> list[SeededCeiling]:
    if isinstance(raw, list):
        out: list[SeededCeiling] = []
        for item in raw:
            if isinstance(item, Mapping):
                parsed = _ceiling_from_mapping(item, source=source)
                if parsed is not None:
                    out.append(parsed)
        return out
    if not isinstance(raw, Mapping):
        return []
    out = []
    if isinstance(raw.get("ceilings"), list):
        for item in raw["ceilings"]:
            if isinstance(item, Mapping):
                parsed = _ceiling_from_mapping(item, source=source)
                if parsed is not None:
                    out.append(parsed)
    if isinstance(raw.get("ceiling"), Mapping):
        parsed = _ceiling_from_mapping(raw["ceiling"], source=source)
        if parsed is not None:
            out.append(parsed)
    direct = _ceiling_from_mapping(raw, source=source)
    if direct is not None and (direct.value is not None or direct.metric is not None or not out):
        out.append(direct)
    return out


def _split_frontmatter(text: str) -> tuple[str | None, str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            return "\n".join(lines[1:idx]), "\n".join(lines[idx + 1 :])
    return None, text


def _parse_header_kv_block(body: str) -> dict[str, Any]:
    """Parse structured markdown header lines (`key: value` / `- **key**: value`)."""
    parsed: dict[str, Any] = {}
    keys_of_interest = set(REQUIRED_CEILING_FIELDS) | {"unit", "ceiling_id", "id"}
    for line in body.splitlines()[:40]:
        match = _HEADER_KV_RE.match(line)
        if not match:
            continue
        key = match.group(1).lower()
        if key in keys_of_interest:
            val = match.group(2).strip().strip("`")
            parsed[key] = val
    return parsed


def _parse_prose_ceilings(text: str, *, source: str) -> list[SeededCeiling]:
    """Extract un-metadata'd numeric ceiling declarations so they fail closed as stale."""
    found: list[SeededCeiling] = []
    seen: set[tuple[float, str | None]] = set()
    for match in _PROSE_CEILING_RE.finditer(text):
        if not (match.group("label") or match.group("tail")):
            # Require nearby ceiling context when only `<num> <unit>` matched.
            window = text[max(0, match.start() - 48) : min(len(text), match.end() + 48)].lower()
            if not any(term in window for term in ("ceiling", "cap", "limit", "roofline", "saturated")):
                continue
        val = _coerce_number(match.group("val"))
        unit = match.group("unit")
        if val is not None and (val, unit.lower()) not in seen:
            seen.add((val, unit.lower()))
            found.append(
                SeededCeiling(
                    source=source,
                    metric=None,
                    value=val,
                    measured_at_utc=None,
                    host_config_id=None,
                    era=None,
                    unit=unit,
                    from_prose_fallback=True,
                )
            )
    for match in _PROSE_LABEL_ONLY_RE.finditer(text):
        val = _coerce_number(match.group("val"))
        if val is not None and not any(item[0] == val for item in seen):
            seen.add((val, None))
            found.append(
                SeededCeiling(
                    source=source,
                    metric=None,
                    value=val,
                    measured_at_utc=None,
                    host_config_id=None,
                    era=None,
                    unit=None,
                    from_prose_fallback=True,
                )
            )
    return found


def parse_markdown_ceilings(
    text: str, *, source: str = "inbox.md", sidecar_covered: bool = False
) -> list[SeededCeiling]:
    """Parse ceilings from markdown YAML frontmatter, structured headers, HTML comments, or prose."""
    ceilings: list[SeededCeiling] = []
    frontmatter, body = _split_frontmatter(text)
    if frontmatter is not None:
        try:
            loaded = yaml.safe_load(frontmatter)
        except yaml.YAMLError:
            loaded = None
        if loaded is not None:
            ceilings.extend(_extract_from_mapping(loaded, source=source))

    for match in _HTML_META_RE.finditer(body):
        try:
            loaded = json.loads(match.group(1))
        except ValueError:
            loaded = None
        if loaded is not None:
            ceilings.extend(_extract_from_mapping(loaded, source=source))

    header_kv = _parse_header_kv_block(body)
    if header_kv and not ceilings:
        ceilings.extend(_extract_from_mapping(header_kv, source=source))

    if not ceilings and not sidecar_covered:
        ceilings.extend(_parse_prose_ceilings(body, source=source))
    return ceilings


def _sidecar_stem_for_json(name: str) -> str | None:
    if name.endswith(".md.json"):
        return name[: -len(".md.json")]
    for suffix in (".ceilings.json", ".ceiling.json", ".meta.json"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    if name.endswith(".json") and not name.endswith(".serving-knob.json"):
        return name[: -len(".json")]
    return None


def load_inbox_ceilings(inbox_dir: Path | str) -> list[SeededCeiling]:
    """Load every seeded numeric ceiling declaration from `store/inbox/` (`*.md` + JSON sidecars)."""
    root = Path(inbox_dir)
    if not root.is_dir():
        return []

    ceilings: list[SeededCeiling] = []
    covered_stems: set[str] = set()
    entries = sorted(root.iterdir())

    for path in entries:
        if path.name.startswith(".") or path.suffix != ".json" or not path.is_file():
            continue
        if path.name.endswith(".serving-knob.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not (isinstance(raw, Mapping) and ("ceilings" in raw or "measured_at_utc" in raw)):
                continue
        else:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                ceilings.append(
                    SeededCeiling(
                        source=path.name,
                        metric=None,
                        value=None,
                        measured_at_utc=None,
                        host_config_id=None,
                        era=None,
                        from_prose_fallback=True,
                    )
                )
                continue
        extracted = _extract_from_mapping(raw, source=path.name)
        if extracted:
            ceilings.extend(extracted)
            stem = _sidecar_stem_for_json(path.name)
            if stem:
                covered_stems.add(stem)

    for path in entries:
        if path.name.startswith(".") or path.suffix != ".md" or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        ceilings.extend(
            parse_markdown_ceilings(
                text,
                source=path.name,
                sidecar_covered=(path.stem in covered_stems),
            )
        )
    return ceilings


def evaluate_ceiling(ceiling: SeededCeiling, host_config: HostConfig) -> CeilingFreshness:
    """Evaluate freshness of one seeded ceiling; missing metadata fails closed as stale."""
    reasons: list[str] = []
    if ceiling.metric is None:
        reasons.append("missing_metric")
    if ceiling.value is None:
        reasons.append("missing_value")

    if ceiling.measured_at_utc is None:
        reasons.append("missing_measured_at_utc")
    else:
        measured_dt = _parse_utc(ceiling.measured_at_utc)
        change_dt = _parse_utc(host_config.last_host_config_change_utc)
        if measured_dt is None:
            reasons.append("invalid_measured_at_utc")
        elif change_dt is not None and measured_dt < change_dt:
            reasons.append("older_than_host_config_change")

    if ceiling.host_config_id is None:
        reasons.append("missing_host_config_id")
    elif ceiling.host_config_id != host_config.host_config_id:
        reasons.append("host_config_mismatch")

    if ceiling.era is None:
        reasons.append("missing_era")
    elif host_config.era and ceiling.era != host_config.era:
        reasons.append("era_mismatch")

    return CeilingFreshness(
        ceiling=ceiling,
        is_stale=bool(reasons),
        reasons=tuple(reasons),
    )


def resolve_host_config(
    *,
    inbox_dir: Path | str | None = None,
    context: Mapping[str, Any] | None = None,
    host_config: HostConfig | Mapping[str, Any] | None = None,
) -> HostConfig:
    """Resolve active `HostConfig` from explicit arg, context, store file, or E22 default."""
    candidate = host_config
    if candidate is None and isinstance(context, Mapping):
        candidate = context.get("host_config")
    if candidate is None and inbox_dir is not None:
        store_cfg = Path(inbox_dir).parent / "host_config.json"
        if store_cfg.is_file():
            try:
                loaded = json.loads(store_cfg.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    candidate = loaded
            except (OSError, ValueError):
                candidate = None
    if isinstance(candidate, HostConfig):
        return candidate
    if isinstance(candidate, Mapping):
        base = default_host_config()
        return HostConfig(
            host_config_id=str(candidate.get("host_config_id") or base.host_config_id),
            last_host_config_change_utc=str(
                candidate.get("last_host_config_change_utc") or base.last_host_config_change_utc
            ),
            era=str(candidate.get("era") or base.era),
        )
    return default_host_config()


def _collect_ceilings(
    *, inbox_dir: Path | str | None = None, context: Mapping[str, Any] | None = None
) -> list[SeededCeiling]:
    ceilings: list[SeededCeiling] = []
    seen_sources: set[str] = set()
    if inbox_dir is not None:
        for item in load_inbox_ceilings(inbox_dir):
            ceilings.append(item)
            seen_sources.add(item.source)

    if isinstance(context, Mapping):
        raw_ceilings = context.get("inbox_ceilings")
        if isinstance(raw_ceilings, list):
            for idx, entry in enumerate(raw_ceilings):
                if isinstance(entry, SeededCeiling):
                    ceilings.append(entry)
                elif isinstance(entry, Mapping):
                    ceilings.extend(
                        _extract_from_mapping(entry, source=str(entry.get("source") or f"ctx:{idx}"))
                    )
        # Only parse `context["inbox"]` markdown strings when `inbox_dir` did not already
        # supply parsed ceilings, or when context carries additional strings not from disk.
        raw_inbox = context.get("inbox")
        if isinstance(raw_inbox, list) and not seen_sources:
            for idx, item in enumerate(raw_inbox):
                if isinstance(item, str):
                    ceilings.extend(parse_markdown_ceilings(item, source=f"context_inbox[{idx}]"))
                elif isinstance(item, Mapping):
                    text = item.get("text") or item.get("content") or item.get("body")
                    if isinstance(text, str):
                        ceilings.extend(
                            parse_markdown_ceilings(
                                text, source=str(item.get("name") or f"context_inbox[{idx}]")
                            )
                        )
                    else:
                        ceilings.extend(
                            _extract_from_mapping(
                                item, source=str(item.get("name") or f"context_inbox[{idx}]")
                            )
                        )
    return ceilings


def _number_variants(value: float) -> tuple[str, ...]:
    if value.is_integer():
        return (str(int(value)), f"{value:.1f}")
    text = f"{value:g}"
    return tuple(dict.fromkeys((text, f"{value:.1f}", f"{value:.2f}")))


def _abstention_cites_ceiling(abstain_text: str, ceiling: SeededCeiling) -> bool:
    low = abstain_text.lower()
    if ceiling.ceiling_id and ceiling.ceiling_id.lower() in low:
        return True

    metric_hit = bool(ceiling.metric and ceiling.metric.lower() in low)
    if ceiling.value is None:
        return metric_hit or (
            ceiling.from_prose_fallback
            and any(term in low for term in ("ceiling", "roofline", "bandwidth", "bw"))
        )

    num_matched = False
    for num_str in _number_variants(ceiling.value):
        if re.search(rf"(?<![0-9.]){re.escape(num_str)}(?![0-9.])", low):
            num_matched = True
            break
    if not num_matched:
        return False

    if metric_hit:
        return True

    if ceiling.unit:
        aliases = _UNIT_ALIASES.get(ceiling.unit.lower(), (ceiling.unit.lower(),))
        for num_str in _number_variants(ceiling.value):
            for alias in aliases:
                if re.search(
                    rf"(?<![0-9.])~?\s*{re.escape(num_str)}\s*{re.escape(alias)}",
                    low,
                ):
                    return True

    return any(term in low for term in _CEILING_CONTEXT_TERMS)


def check_abstention_against_inbox(
    abstain: Any,
    *,
    inbox_dir: Path | str | None = None,
    context: Mapping[str, Any] | None = None,
    host_config: HostConfig | Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Return freshness dicts for all STALE seeded ceilings cited by `abstain`."""
    parts = [
        str(getattr(abstain, "reason", "") or ""),
        str(getattr(abstain, "mechanism_id", "") or ""),
        str(getattr(abstain, "target_surface", "") or ""),
    ]
    abstain_text = " ".join(p for p in parts if p).strip()
    if not abstain_text:
        return ()

    effective_cfg = resolve_host_config(
        inbox_dir=inbox_dir, context=context, host_config=host_config
    )
    ceilings = _collect_ceilings(inbox_dir=inbox_dir, context=context)
    stale_hits: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for ceiling in ceilings:
        verdict = evaluate_ceiling(ceiling, effective_cfg)
        if not verdict.is_stale:
            continue
        if _abstention_cites_ceiling(abstain_text, ceiling):
            d = verdict.to_dict()
            gk = d["ground_key"]
            if gk not in seen_keys:
                seen_keys.add(gk)
                stale_hits.append(d)
    return tuple(stale_hits)


def still_stale(
    prior_stale: Iterable[Mapping[str, Any]],
    *,
    inbox_dir: Path | str | None = None,
    context: Mapping[str, Any] | None = None,
    host_config: HostConfig | Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], ...]:
    """Re-evaluate previously cited stale ceilings against the current inbox & host config."""
    prior = list(prior_stale)
    if not prior:
        return ()

    effective_cfg = resolve_host_config(
        inbox_dir=inbox_dir, context=context, host_config=host_config
    )
    current = _collect_ceilings(inbox_dir=inbox_dir, context=context)
    current_evals = [evaluate_ceiling(c, effective_cfg) for c in current]
    current_by_key = {ev.ceiling.ground_key(): ev for ev in current_evals}
    current_by_source_metric: dict[tuple[str, str | None], list[CeilingFreshness]] = {}
    for ev in current_evals:
        current_by_source_metric.setdefault((ev.ceiling.source, ev.ceiling.metric), []).append(ev)

    remaining: list[dict[str, Any]] = []
    for item in prior:
        gk = item.get("ground_key")
        cdict = item.get("ceiling") if isinstance(item.get("ceiling"), Mapping) else {}
        if isinstance(gk, str) and gk in current_by_key:
            ev = current_by_key[gk]
            if ev.is_stale:
                remaining.append(ev.to_dict())
            continue
        # If the same source/metric was replaced with a fresh post-change measurement, it is cleared.
        src = cdict.get("source")
        metric = cdict.get("metric")
        siblings = current_by_source_metric.get((src, metric), []) if src is not None else []
        if siblings:
            for ev in siblings:
                if ev.is_stale:
                    remaining.append(ev.to_dict())
            continue
        # Fallback: re-evaluate the prior ceiling object under the current host_config.
        if cdict:
            re_eval = evaluate_ceiling(
                SeededCeiling(
                    source=str(cdict.get("source") or "unknown"),
                    metric=cdict.get("metric"),
                    value=cdict.get("value"),
                    measured_at_utc=cdict.get("measured_at_utc"),
                    host_config_id=cdict.get("host_config_id"),
                    era=cdict.get("era"),
                    unit=cdict.get("unit"),
                    ceiling_id=cdict.get("ceiling_id"),
                    from_prose_fallback=bool(cdict.get("from_prose_fallback")),
                ),
                effective_cfg,
            )
            if re_eval.is_stale:
                remaining.append(re_eval.to_dict())
    return tuple(remaining)


__all__ = [
    "CeilingFreshness",
    "E22_ERA_ID",
    "E22_HOST_CONFIG_CHANGE_UTC",
    "HostConfig",
    "REMEASURE_STALE_CEILING",
    "REQUIRED_CEILING_FIELDS",
    "RemeasureStaleCeiling",
    "SeededCeiling",
    "check_abstention_against_inbox",
    "default_host_config",
    "evaluate_ceiling",
    "load_inbox_ceilings",
    "parse_markdown_ceilings",
    "resolve_host_config",
    "still_stale",
]
