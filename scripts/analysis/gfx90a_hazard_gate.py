#!/usr/bin/env python3
"""AKX-GFX90A-HAZARD-AND-RECEIPT-GATE-1: advisory offline CDNA2 (gfx90a) ISA hazard audit.

Offline text-ISA audit; no GPU, no inference. Findings are advisory, not proofs.
Rules are grounded in LLVM GCNHazardRecognizer.cpp (hasGFX90AInsts paths):
  * MFMA/MAI result read by VALU: checkMAIVALUHazards (wait states by pass count 2/4/8/16).
  * VMEM reading an SGPR written by VALU: 5 wait states (checkVMEMHazards).
  * gfx90a-only bug: DGEMM between a VALU write and a VMEM read makes SQ skip two wait
    states (DMFMABetweenVALUWriteVMEMRead = 2; gfx90a, not gfx940).
Completion (s_waitcnt vmcnt/lgkmcnt) is modeled separately from fixed issue spacing
(wait states, advanced by every instruction, s_nop N counting N+1).
MFMA table values are a transcription approximation (passes + 3 for XDL); verify upstream.
MegaVerify-HIP stays a separate contract; the AutoKernel autonomous loop is HARD-HELD.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

TASK = "AKX-GFX90A-HAZARD-AND-RECEIPT-GATE-1"
REPO = Path(__file__).resolve().parents[2]
RECEIPT = REPO / "data" / "2026-12-16" / f"{TASK}.json"

LOOP_HELD = True  # AutoKernel autonomous loop: HARD-HELD
VALU_SGPR_VMEM_WS = 5
DGEMM_VALU_VMEM_WS = 2
# XDL/SMFMA result -> VALU read wait states by pass count; DGEMM (v_mfma_f64) separate.
MFMA_VALU_RAW_WS = {2: 5, 4: 7, 8: 11, 16: 19}
DGEMM_VALU_RAW_WS = {4: 9, 16: 18}
UNSUPPORTED_OPS = re.compile(r"^(s_waitcnt_vscnt|v_wmma_\w+|v_dot2c_\w+|s_sendmsg_rtn\w*|v_mfma_\w*_xf32|buffer_atomic_pk_add_bf16)\b")
UNSUPPORTED_TARGET = re.compile(r"gfx(?!90a\b)\d+")


def _regs(tok: str) -> set[str]:
    """'s[4:7]' -> {s4..s7}; 'v3' -> {v3}; others -> {}."""
    m = re.fullmatch(r"([sv])\[(\d+):(\d+)\]", tok)
    if m:
        return {f"{m[1]}{i}" for i in range(int(m[2]), int(m[3]) + 1)}
    m = re.fullmatch(r"([sv])(\d+)", tok)
    return {tok} if m else set()


def parse(text: str) -> list[dict]:
    ins = []
    for raw in text.splitlines():
        line = re.sub(r"(//|;|#).*", "", raw).strip()
        if not line:
            continue
        if line.endswith(":") and " " not in line:
            ins.append({"op": None, "label": line[:-1], "line": len(ins)})
            continue
        if line.startswith("."):
            ins.append({"op": line.split()[0], "ops": line.split()[1:], "raw": line, "line": len(ins)})
            continue
        op, _, rest = line.partition(" ")
        ops = [t.strip() for t in re.split(r",\s*(?![^\[]*\])", rest) if t.strip()]
        ins.append({"op": op, "ops": ops, "raw": line, "line": len(ins)})
    return ins


def _kind(op: str) -> str:
    if op.startswith("s_load") or op.startswith("s_buffer_load"):
        return "smem"
    if op.startswith(("global_", "buffer_", "flat_", "scratch_")):
        return "vmem"
    if op.startswith("v_mfma"):
        return "mfma"
    if op.startswith("v_"):
        return "valu"
    return "other"


def _dests_srcs(i: dict) -> tuple[set[str], set[str]]:
    ops = i["ops"]
    if not ops:
        return set(), set()
    kind = _kind(i["op"])
    if kind == "vmem" and ("store" in i["op"] or "atomic" in i["op"]):
        d, s = set(), set().union(*(_regs(t) for t in ops))
        return d, s
    d = _regs(ops[0])
    s = set().union(*(_regs(t) for t in ops[1:])) if len(ops) > 1 else set()
    if kind == "valu" and re.match(r"v_cmp|v_readlane|v_.*_co_", i["op"]):
        pass  # dest is an SGPR pair (ops[0]) or sgpr; handled by _regs
    if i["op"].startswith("v_mfma"):
        s |= d  # accumulate reads dest when srcC==dest; conservative for RAW
    return d, s


def _passes(op: str) -> int:
    m = re.search(r"(\d+)x(\d+)x(\d+)", op)
    if not m:
        return 4
    mn = int(m[1])
    return 16 if mn >= 32 else 8 if mn == 16 else 2


def blocks_of(ins: list[dict]) -> tuple[list[dict], dict[int, list[int]]]:
    """Return basic blocks and successor map (fallthrough, branch, backedge)."""
    leaders = {0}
    labels = {}
    for k, i in enumerate(ins):
        if i["op"] is None:
            labels[i["label"]] = k
            leaders.add(k)
        elif i["op"].startswith("s_branch") or i["op"].startswith("s_cbranch") or i["op"] == "s_endpgm":
            leaders.add(k + 1)
    order = sorted(x for x in leaders if x < len(ins))
    blocks = [{"id": b, "start": s, "end": (order[b + 1] if b + 1 < len(order) else len(ins))} for b, s in enumerate(order)]
    start_to_block = {b["start"]: b["id"] for b in blocks}
    succ: dict[int, list[int]] = {b["id"]: [] for b in blocks}
    for b in blocks:
        last = next((ins[k] for k in range(b["end"] - 1, b["start"] - 1, -1) if ins[k]["op"]), None)
        fall = start_to_block.get(b["end"])
        if last and last["op"] == "s_endpgm":
            continue
        if last and last["op"].startswith(("s_branch", "s_cbranch")):
            tgt = labels.get(last["ops"][0]) if last["ops"] else None
            if tgt is not None:
                succ[b["id"]].append(start_to_block[tgt])
            if last["op"] != "s_branch" and fall is not None:
                succ[b["id"]].append(fall)
        elif fall is not None:
            succ[b["id"]].append(fall)
    return blocks, succ


# state: lgkm = {reg: load line}; vm = {reg: line}; sg = {sgpr: remaining ws} (VALU->SGPR);
# vw = {vgpr: remaining ws} (VALU vgpr write); dg = {vgpr: remaining ws} (DGEMM after VALU write);
# mf = {vgpr: (remaining ws, line)}
def _empty():
    return {"lgkm": {}, "vm": {}, "sg": {}, "vw": {}, "dg": {}, "mf": {}}


def _join(a: dict, b: dict) -> dict:
    out = _empty()
    for k in ("lgkm", "vm"):
        out[k] = {**a[k], **b[k]}
    for k in ("sg", "vw", "dg"):
        out[k] = {r: max(a[k].get(r, 0), b[k].get(r, 0)) for r in set(a[k]) | set(b[k])}
    out["mf"] = {r: max(a["mf"].get(r, (0, 0)), b["mf"].get(r, (0, 0))) for r in set(a["mf"]) | set(b["mf"])}
    return out


def _age(st: dict, n: int) -> None:
    for k in ("sg", "vw", "dg"):
        st[k] = {r: v - n for r, v in st[k].items() if v - n > 0}
    st["mf"] = {r: (v - n, ln) for r, (v, ln) in st["mf"].items() if v - n > 0}


def _step(st: dict, i: dict, findings: list[dict] | None) -> None:
    op = i["op"]
    if op is None or op.startswith("."):
        return

    def flag(rule: str, why: str):
        if findings is not None:
            findings.append({"rule": rule, "line": i["line"], "op": op, "detail": why})

    if op == "s_nop":
        n = int(i["ops"][0], 0) + 1 if i["ops"] else 1
        _age(st, n)
        return
    if op == "s_waitcnt":
        txt = " ".join(i["ops"])
        # completion, not spacing: only a zero count guarantees SMEM (out of order) / VMEM drain
        if re.search(r"lgkmcnt\(0\)", txt) or txt.strip() in ("0", "0x0"):
            st["lgkm"].clear()
        if re.search(r"vmcnt\(0\)", txt) or txt.strip() in ("0", "0x0"):
            st["vm"].clear()
        _age(st, 1)
        return
    dests, srcs = _dests_srcs(i)
    kind = _kind(op)
    for r in (srcs | dests) & set(st["lgkm"]):
        flag("SMEM_DEST_OUTSTANDING", f"{r} used before s_waitcnt lgkmcnt(0) (load at {st['lgkm'][r]})")
    for r in dests & set(st["vm"]):
        flag("VMEM_DEST_OUTSTANDING", f"{r} overwritten before s_waitcnt vmcnt(0)")
    if kind == "vmem":
        for r in srcs & set(st["sg"]):
            flag("VALU_SGPR_VMEM_5WS", f"{r} written by VALU <{VALU_SGPR_VMEM_WS} wait states before VMEM read ({st['sg'][r]} ws left)")
        for r in srcs & set(st["dg"]):
            flag("DGEMM_VALU_VMEM_2WS", f"gfx90a DGEMM between VALU write and VMEM read of {r} ({st['dg'][r]} ws left)")
    if kind in ("valu", "vmem", "other"):
        for r in srcs & set(st["mf"]):
            ws, ln = st["mf"][r]
            flag("MFMA_RESULT_RAW", f"{r} read {ws} wait states early after MFMA at {ln}")
    if kind == "smem":
        _age(st, 1)
        st["lgkm"].update({r: i["line"] for r in dests})
        return
    if kind == "vmem":
        _age(st, 1)
        if "load" in op:
            st["vm"].update({r: i["line"] for r in dests})
        return
    if kind == "mfma":
        _age(st, 1)
        if op.startswith("v_mfma_f64"):
            for r in list(st["vw"]):
                st["dg"][r] = DGEMM_VALU_VMEM_WS
            table = DGEMM_VALU_RAW_WS
        else:
            table = MFMA_VALU_RAW_WS
        p = _passes(op)
        ws = table.get(p, table[min(table, key=lambda x: abs(x - p))])
        for r in dests:
            st["mf"][r] = (ws, i["line"])
        return
    _age(st, 1)
    if kind == "valu":
        for r in dests:
            if r.startswith("s"):
                st["sg"][r] = VALU_SGPR_VMEM_WS
            else:
                st["vw"][r] = DGEMM_VALU_VMEM_WS + 8
                st["dg"].pop(r, None)
    for r in dests:
        st["lgkm"].pop(r, None)


def audit(text: str) -> dict:
    """CFG dataflow audit. Returns {status, findings}; unsupported ISA is rejected, not audited."""
    ins = parse(text)
    rejects = []
    for i in ins:
        if i["op"] and i["op"].startswith(".amdgcn_target") and UNSUPPORTED_TARGET.search(i["raw"]):
            rejects.append(f"unsupported target: {i['raw']}")
        elif i["op"] and UNSUPPORTED_OPS.match(i["op"]):
            rejects.append(f"unsupported on gfx90a: {i['op']}")
    if rejects:
        return {"status": "REJECTED_UNSUPPORTED_ISA", "findings": [], "reasons": rejects}
    blocks, succ = blocks_of(ins)
    if not blocks:
        return {"status": "OK", "findings": [], "reasons": []}
    ins_state = {b["id"]: None for b in blocks}
    ins_state[0] = _empty()
    work = [0]
    budget = 50 * len(blocks) + 50
    while work and budget:
        budget -= 1
        bid = work.pop(0)
        st = json.loads(json.dumps(ins_state[bid]))
        blk = blocks[bid]
        for k in range(blk["start"], blk["end"]):
            _step(st, ins[k], None)
        for s in succ[bid]:
            new = st if ins_state[s] is None else _join(ins_state[s], st)
            if new != ins_state[s]:
                ins_state[s] = new
                work.append(s)
    findings: list[dict] = []
    for b in blocks:
        if ins_state[b["id"]] is None:
            continue
        st = json.loads(json.dumps(ins_state[b["id"]]))
        for k in range(b["start"], b["end"]):
            _step(st, ins[k], findings)
    seen, uniq = set(), []
    for f in findings:
        key = (f["rule"], f["line"], f["detail"])
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return {
        "status": "HAZARDS" if uniq else "OK",
        "findings": uniq,
        "reasons": [],
        "cfg": {"blocks": len(blocks), "edges": sum(len(v) for v in succ.values())},
    }


# ---- non-ISA negative checks -------------------------------------------------
def compare_descriptor_bytes(expected: bytes, actual: bytes) -> dict:
    diff = [k for k in range(max(len(expected), len(actual))) if expected[k : k + 1] != actual[k : k + 1]]
    return {"ok": not diff, "first_diff": diff[0] if diff else None, "n_diff": len(diff)}


def check_outputs_finite(vals: list[float]) -> dict:
    bad = [k for k, v in enumerate(vals) if not math.isfinite(v)]
    return {"ok": not bad, "nan_or_inf_indices": bad}


# ---- fixtures ----------------------------------------------------------------
ISA_FIXTURES = [
    {"id": "neg-sload-dest-overwrite", "expect": "HAZARDS", "rule": "SMEM_DEST_OUTSTANDING",
     "isa": ".amdgcn_target \"amdgcn-amd-amdhsa--gfx90a\"\ns_load_dwordx2 s[4:5], s[0:1], 0x0\ns_mov_b32 s4, 1\ns_endpgm"},
    {"id": "neg-sload-loop-backedge", "expect": "HAZARDS", "rule": "SMEM_DEST_OUTSTANDING",
     "isa": "s_load_dword s6, s[0:1], 0x0\nloop:\ns_add_u32 s7, s6, 1\ns_cbranch_scc1 loop\ns_endpgm"},
    {"id": "neg-valu-sgpr-vmem-5ws", "expect": "HAZARDS", "rule": "VALU_SGPR_VMEM_5WS",
     "isa": "v_readlane_b32 s8, v0, 0\ns_nop 1\nglobal_load_dword v1, v2, s[8:9]\ns_endpgm"},
    {"id": "neg-dgemm-valu-vmem-2ws", "expect": "HAZARDS", "rule": "DGEMM_VALU_VMEM_2WS",
     "isa": "v_add_u32 v10, v1, v2\nv_mfma_f64_16x16x4f64 v[20:23], v[0:1], v[2:3], v[20:23]\nglobal_load_dword v5, v10, s[0:1]\ns_endpgm"},
    {"id": "neg-mfma-raw-valu", "expect": "HAZARDS", "rule": "MFMA_RESULT_RAW",
     "isa": "v_mfma_f32_16x16x16f16 v[0:3], v[4:5], v[6:7], v[0:3]\nv_add_f32 v8, v0, v1\ns_endpgm"},
    {"id": "neg-unsupported-isa-target", "expect": "REJECTED_UNSUPPORTED_ISA", "rule": None,
     "isa": ".amdgcn_target \"amdgcn-amd-amdhsa--gfx942\"\ns_endpgm"},
    {"id": "neg-unsupported-isa-op", "expect": "REJECTED_UNSUPPORTED_ISA", "rule": None,
     "isa": "s_waitcnt_vscnt null, 0x0\ns_endpgm"},
    {"id": "pos-sload-waited", "expect": "OK", "rule": None,
     "isa": "s_load_dwordx2 s[4:5], s[0:1], 0x0\ns_waitcnt lgkmcnt(0)\ns_mov_b32 s4, 1\ns_endpgm"},
    {"id": "pos-valu-sgpr-spaced", "expect": "OK", "rule": None,
     "isa": "v_readlane_b32 s8, v0, 0\ns_nop 4\nglobal_load_dword v1, v2, s[8:9]\ns_endpgm"},
    {"id": "pos-dgemm-spaced", "expect": "OK", "rule": None,
     "isa": "v_add_u32 v10, v1, v2\nv_mfma_f64_16x16x4f64 v[20:23], v[0:1], v[2:3], v[20:23]\ns_nop 1\nglobal_load_dword v5, v10, s[0:1]\ns_endpgm"},
    {"id": "pos-vmcnt-not-spacing", "expect": "OK", "rule": None,
     "isa": "global_load_dword v1, v2, s[0:1]\ns_waitcnt vmcnt(0)\nv_add_f32 v1, v1, v1\ns_endpgm"},
    {"id": "neg-spacing-is-not-completion", "expect": "HAZARDS", "rule": "SMEM_DEST_OUTSTANDING",
     "isa": "s_load_dword s6, s[0:1], 0x0\ns_nop 15\ns_mov_b32 s7, s6\ns_endpgm"},
]


def run_fixtures() -> list[dict]:
    out = []
    for f in ISA_FIXTURES:
        r = audit(f["isa"])
        rules = sorted({x["rule"] for x in r["findings"]})
        ok = r["status"] == f["expect"] and (f["rule"] is None or f["rule"] in rules)
        out.append({"id": f["id"], "expect": f["expect"], "status": r["status"], "rules": rules, "pass": ok})
    desc = compare_descriptor_bytes(b"\x01\x02\x03\x04", b"\x01\x02\xff\x04")
    nan = check_outputs_finite([1.0, float("nan"), 2.0])
    out.append({"id": "neg-descriptor-byte-mismatch", "expect": "FAIL", "status": "FAIL" if not desc["ok"] else "OK", "detail": desc, "pass": not desc["ok"]})
    out.append({"id": "neg-nan-output", "expect": "FAIL", "status": "FAIL" if not nan["ok"] else "OK", "detail": nan, "pass": not nan["ok"]})
    return out


# ---- MEAKO structured receipt (manual bounded kernel experiments) ------------
MEAKO_REQUIRED = ("direction", "parent_rev", "measured_bottleneck", "counter_availability", "falsifier")
MEAKO_SCHEMA = {
    "type": "object",
    "required": list(MEAKO_REQUIRED) + ["loop_held"],
    "properties": {
        "direction": {"type": "string", "minLength": 1},
        "parent_rev": {"type": "string", "pattern": "^[0-9a-f]{7,40}$"},
        "measured_bottleneck": {"type": "string", "minLength": 1},
        "counter_availability": {"type": "object", "description": "counter name -> bool|'missing'"},
        "falsifier": {"type": "string", "minLength": 1},
        "loop_held": {"const": True},
    },
}


def validate_meako_receipt(r: dict) -> dict:
    """Structural validation only. MegaVerify-HIP stays separate; autonomous loop must be held."""
    errs = [f"missing:{k}" for k in MEAKO_REQUIRED if k not in r]
    for k in ("direction", "measured_bottleneck", "falsifier"):
        if k in r and not (isinstance(r[k], str) and r[k].strip()):
            errs.append(f"empty:{k}")
    if "parent_rev" in r and not re.fullmatch(r"[0-9a-f]{7,40}", str(r["parent_rev"])):
        errs.append("bad:parent_rev")
    ca = r.get("counter_availability")
    if "counter_availability" in r and not (isinstance(ca, dict) and ca):
        errs.append("bad:counter_availability")
    if r.get("loop_held") is not True:
        errs.append("loop_not_held")
    if "megaverify_hip" in r:
        errs.append("megaverify_hip_must_stay_separate")
    return {"ok": not errs, "errors": errs}


def build_receipt() -> dict:
    fixtures = run_fixtures()
    good = {"direction": "tile-k-unroll", "parent_rev": "7db23f000", "measured_bottleneck": "VALU-bound (SQ_INSTS_VALU)",
            "counter_availability": {"SQ_INSTS_VALU": True, "SQ_BUSY_CYCLES": "missing"}, "falsifier": "no >2% dispatch-duration gain",
            "loop_held": True}
    bad = {k: v for k, v in good.items() if k != "falsifier"}
    assert LOOP_HELD is True
    return {
        "task": TASK,
        "mode": "advisory_offline",
        "loop_held": LOOP_HELD,
        "megaverify_hip": "separate_contract_not_modified",
        "rules": {"VALU_SGPR_VMEM_WS": VALU_SGPR_VMEM_WS, "DGEMM_VALU_VMEM_WS": DGEMM_VALU_VMEM_WS,
                  "MFMA_VALU_RAW_WS": MFMA_VALU_RAW_WS, "DGEMM_VALU_RAW_WS": DGEMM_VALU_RAW_WS},
        "fixtures": fixtures,
        "all_fixtures_pass": all(f["pass"] for f in fixtures),
        "meako_schema": MEAKO_SCHEMA,
        "meako_selftest": {"valid": validate_meako_receipt(good), "missing_falsifier": validate_meako_receipt(bad)},
        "limitations": [
            "Text-level ISA parse; not a compiler pass and not run on gfx90a hardware.",
            "MFMA wait-state values are an approximation of LLVM tables; verify against GCNHazardRecognizer.cpp.",
            "SMEM treated as out-of-order: only lgkmcnt(0) counts as completion.",
        ],
    }


def main() -> int:
    r = build_receipt()
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(r, indent=2) + "\n")
    print("fixtures_pass", r["all_fixtures_pass"])
    return 0 if r["all_fixtures_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
