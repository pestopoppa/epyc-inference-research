#!/usr/bin/env python3
"""Offline, advisory AKX receipt and bounded gfx90a ordering checks."""
import argparse
import json
import re
from pathlib import Path

HARD_HELD = "HARD_HELD"
ARMS = ("stock", "final", "final_minus_kernel")
HEX = re.compile(r"[0-9a-f]{64}\Z")


def validate_receipt(receipt):
    """Return validation errors; attribution requires independently identified arms."""
    errors = []
    if not isinstance(receipt, dict):
        return ["receipt must be an object"]
    if receipt.get("autonomous_search_loop_status") != HARD_HELD:
        errors.append("autonomous_search_loop_status must be HARD_HELD")
    arms = receipt.get("hyperloom_arms")
    if not isinstance(arms, dict) or set(arms) != set(ARMS):
        errors.append("hyperloom_arms must contain exactly stock, final, final_minus_kernel")
    else:
        for name in ARMS:
            arm = arms[name]
            if not isinstance(arm, dict):
                errors.append(f"{name} must be an object")
                continue
            for key in ("artifact_sha256", "configuration_sha256", "measurement_id"):
                value = arm.get(key)
                if not isinstance(value, str) or not value.strip():
                    errors.append(f"{name}.{key} is required")
                elif key.endswith("sha256") and not HEX.fullmatch(value):
                    errors.append(f"{name}.{key} must be lowercase SHA-256")
        if all(isinstance(arms[n], dict) for n in ARMS):
            for key in ("artifact_sha256", "configuration_sha256", "measurement_id"):
                values = [arms[n].get(key) for n in ARMS]
                if len(set(v for v in values if isinstance(v, str))) != 3:
                    errors.append(f"arms must not alias {key}")
    metadata = receipt.get("lachesis")
    if not isinstance(metadata, dict):
        errors.append("lachesis must be an object")
    else:
        for key in ("compiled_artifact_sha256", "theorem_or_model_revision",
                    "modified_vs_original_status", "numeric_domain"):
            value = metadata.get(key)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"lachesis.{key} is required")
        digest = metadata.get("compiled_artifact_sha256")
        if not isinstance(digest, str) or not HEX.fullmatch(digest):
            errors.append("lachesis.compiled_artifact_sha256 must be lowercase SHA-256")
        if metadata.get("modified_vs_original_status") not in ("original", "modified"):
            errors.append("lachesis.modified_vs_original_status must be original or modified")
    return errors


# Ordered event sequences are a bounded pattern contract, not an ISA execution model.
FIXTURES = {
    "publication": {
        "producer": ["payload_store_sc0_sc1", "s_waitcnt_vmcnt_0", "flag_store_release_sc0_sc1"],
        "consumer": ["flag_load_acquire_sc0_sc1", "s_waitcnt_vmcnt_0", "buffer_wbinvl1_vol", "payload_load_sc0_sc1", "s_waitcnt_vmcnt_0"],
    },
    "lds_reuse": {
        "producer": ["lds_write", "s_waitcnt_lgkmcnt_0", "s_barrier", "lds_reuse"],
        "consumer": ["lds_read", "s_waitcnt_lgkmcnt_0", "s_barrier", "lds_reuse"],
    },
}


def verify_litmus(kind, threads):
    """Check only the exact bounded fixture language; reject unknown programs."""
    expected = FIXTURES.get(kind)
    if expected is None:
        return {"status": "UNSUPPORTED", "reason": "unknown_litmus"}
    if not isinstance(threads, dict) or set(threads) != set(expected):
        return {"status": "FAIL", "reason": "invalid_threads"}
    if threads != expected:
        return {"status": "FAIL", "reason": "ordering_or_event_mismatch"}
    return {"status": "PASS", "reason": "bounded_pattern_matched"}


EVENT_MAP = {
    "async_copy_complete": ("s_waitcnt", "vmcnt(0)"),
    "shared_memory_complete": ("s_waitcnt", "lgkmcnt(0)"),
    "workgroup_barrier": ("s_barrier", "workgroup"),
    "issue_spacing": ("issue_spacing", "explicit_cycles"),
}


def adapt_event(event, autonomous_search_loop_status):
    """Map an advisory concept or return a structured, non-passing outcome."""
    if autonomous_search_loop_status != HARD_HELD:
        return {"status": "REJECTED", "reason": "search_loop_not_hard_held"}
    if not isinstance(event, dict) or not isinstance(event.get("concept"), str):
        return {"status": "UNSUPPORTED", "reason": "malformed_event"}
    concept = event["concept"]
    if concept not in EVENT_MAP:
        return {"status": "UNSUPPORTED", "reason": "unmapped_ptx_construct", "concept": concept}
    if concept == "issue_spacing" and (type(event.get("cycles")) is not int or event["cycles"] < 0):
        return {"status": "UNSUPPORTED", "reason": "invalid_issue_spacing", "concept": concept}
    op, detail = EVENT_MAP[concept]
    result = {"status": "MAPPED_ADVISORY", "concept": concept, "gfx90a_event": op, "detail": detail}
    if concept == "issue_spacing":
        result["cycles"] = event["cycles"]
    return result


def make_report():
    negative = {name: {thread: events[:] for thread, events in fixture.items()}
                for name, fixture in FIXTURES.items()}
    negative["publication"]["producer"].remove("s_waitcnt_vmcnt_0")
    negative["lds_reuse"]["consumer"].remove("s_waitcnt_lgkmcnt_0")
    return {
        "schema": "akx-lachesis-litmus-sentryward-report/v1",
        "autonomous_search_loop_status": HARD_HELD,
        "scope": "synthetic bounded fixtures; no hardware execution or proof",
        "litmus": {name: {"positive": verify_litmus(name, fixture),
                          "weakened": verify_litmus(name, negative[name])}
                   for name, fixture in FIXTURES.items()},
        "adapter_examples": [adapt_event({"concept": c}, HARD_HELD)
                             for c in ("async_copy_complete", "shared_memory_complete",
                                       "workgroup_barrier", "unknown_ptx")],
        "receipt_validation": "available; no real experiment receipt supplied",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-receipt", type=Path, required=True)
    args = parser.parse_args()
    report = make_report()
    args.write_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.write_receipt.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {args.write_receipt} (search loop {HARD_HELD})")


if __name__ == "__main__":
    main()
