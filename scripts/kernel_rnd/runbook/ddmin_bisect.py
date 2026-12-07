"""Zero-rebuild lever localization and leave-one-out attribution."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LeverSpec:
    id: str
    substrate: str
    depends_on: tuple = ()
    conflicts_with: tuple = ()
    default_enabled: bool = True


def check_witness(enabled_levers, witness_json):
    """Return unengaged IDs and conflict pairs; missing witness data is unengaged."""
    if isinstance(witness_json, (str, Path)):
        try:
            witness_json = json.loads(str(witness_json))
        except json.JSONDecodeError:
            witness_json = json.loads(Path(witness_json).read_text())
    entries = witness_json.get("levers", witness_json)
    if isinstance(entries, list):
        # epyc.ggml.lever_witness.v1: "id" is an integer enum index, "key" is the lever name.
        indexed = {}
        for entry in entries:
            key = entry.get("key")
            k = key if isinstance(key, str) and key else entry.get("id", entry.get("name"))
            indexed[k] = entry
        entries = indexed
    specs = {x.id: x for x in enabled_levers if isinstance(x, LeverSpec)}
    ids = {x.id if isinstance(x, LeverSpec) else x for x in enabled_levers}
    invalid = []
    for lever in sorted(ids):
        entry = entries.get(lever, {}) if isinstance(entries, dict) else {}
        count = entry.get("fired_count", 0) if isinstance(entry, dict) else 0
        if not isinstance(count, (int, float)) or isinstance(count, bool) or count <= 0:
            invalid.append(lever)
    conflicts = sorted({tuple(sorted((name, other))) for name, spec in specs.items()
                        for other in spec.conflicts_with if other in ids and other != name})
    return invalid, conflicts


def format_lever_override(all_levers, active_subset):
    specs = {x.id: x for x in all_levers}
    active = {x.id if isinstance(x, LeverSpec) else x for x in active_subset}
    if active - specs.keys():
        raise ValueError("unknown active lever")
    disabled = set(specs) - active
    while True:
        extra = {name for name, spec in specs.items() if set(spec.depends_on) & disabled}
        if extra <= disabled:
            break
        disabled |= extra
    return "disable=" + ",".join(name for name in specs if name in disabled)


def ddmin_localize(active_levers, test_fn, lever_specs=None):
    """Return a 1-minimal failing subset, number of evaluations, and cache."""
    items = list(active_levers)
    if len(set(items)) != len(items):
        raise ValueError("duplicate levers")
    cache = {}

    def test(subset):
        key = frozenset(subset)
        if key not in cache:
            cache[key] = bool(test_fn(list(subset)))
        return cache[key]

    if not test(items):
        raise ValueError("initial set does not fail")
    n = 2
    while len(items) >= 2:
        chunks = [items[i * len(items) // n:(i + 1) * len(items) // n] for i in range(n)]
        reduced = False
        for chunk in chunks:
            if test(chunk):
                items, n, reduced = chunk, 2, True
                break
        if reduced:
            continue
        for chunk in chunks:
            complement = [x for x in items if x not in chunk]
            if test(complement):
                items, n, reduced = complement, max(n - 1, 2), True
                break
        if not reduced:
            if n >= len(items):
                break
            n = min(len(items), n * 2)
    if items and test([]):
        items = []
    return items, len(cache), cache


def loo_performance_screen(active_levers, target_regime, measure_fn, baseline_score,
                           stacked_score, predicted_sum_pct):
    """Measure removals; scores may be scalar or regime-to-score mappings."""
    def score(value):
        return value[target_regime] if isinstance(value, dict) else value

    base, stacked = score(baseline_score), score(stacked_score)
    if base <= 0 or stacked <= 0:
        raise ValueError("scores must be positive")
    gain = (stacked / base - 1) * 100
    ratios = ([stacked_score[k] / baseline_score[k] for k in baseline_score]
              if isinstance(baseline_score, dict) and isinstance(stacked_score, dict)
              else [stacked / base])
    triggered = gain < 0.7 * predicted_sum_pct or min(ratios) < 0.995
    marginal, culprits = {}, []
    if triggered:
        for lever in active_levers:
            without = score(measure_fn([x for x in active_levers if x != lever]))
            marginal[lever] = (stacked - without) / base * 100
            if marginal[lever] < 0:
                culprits.append(lever)
    residual = {"schema": "reflexion.v1", "expected_outcome": predicted_sum_pct,
                "actual_outcome": gain,
                "predicted_vs_actual_ratio": gain / predicted_sum_pct if predicted_sum_pct else None,
                "interaction_residual_pct": gain - predicted_sum_pct}
    return marginal, culprits, residual


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--witness-check", metavar="JSON")
    group.add_argument("--simulate-ddmin", metavar="FAULTS", help="comma-separated fault IDs")
    parser.add_argument("--levers", required=True, help="comma-separated lever IDs")
    args = parser.parse_args()
    levers = args.levers.split(",")
    if args.witness_check:
        invalid, conflicts = check_witness(levers, Path(args.witness_check))
        print(json.dumps({"INVALID_UNENGAGED": invalid, "conflict_violations": conflicts}))
        return 2 if invalid or conflicts else 0
    faults = set(args.simulate_ddmin.split(","))
    subset, count, _ = ddmin_localize(levers, lambda xs: faults <= set(xs))
    print(json.dumps({"minimal_failing_subset": subset, "call_count": count}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
