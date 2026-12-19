import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("b4", ROOT / "scripts/analysis/ufh14_b4_cache_policy_audit.py")
b4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b4)


def reg():
    return {
        "roles": {"architect_general": {"cache_prompt": False}},
        "server_mode": {
            "architect_general": {"port": 8074, "model_role": "deepseek_v41_flash_mxfp4", "cache_ram": 0, "ctx_checkpoints": 0},
            "frontdoor": {"port": 8070, "model_role": "qwen4_35b", "cache_ram": 32768, "ctx_checkpoints": 32},
            "architect_critic": {"port": 8083, "model_role": "qwen38_flash_next", "cache_ram": 65536, "ctx_checkpoints": 32},
            "dec1": {"port": 8197, "model_role": "dense_x", "cache_ram": 0},
            "dec2": {"port": 8198, "model_role": "dense_y", "cache_ram": 0},
        },
    }


def rules(r):
    return {v["rule"] for v in b4.audit_registry_cache_policy(r)["violations"]}


def test_pass():
    assert b4.audit_registry_cache_policy(reg())["verdict"] == "PASS"


def test_ds41f_unsafe():
    for k, val in (("cache_ram", 32768), ("ctx_checkpoints", 32)):
        r = reg()
        r["server_mode"]["architect_general"][k] = val
        assert "UNSAFE_DS41F_CROSS_SLOT_CACHE_CORRUPTION" in rules(r)
    r = reg()
    r["roles"]["architect_general"]["cache_prompt"] = True
    assert "UNSAFE_DS41F_CROSS_SLOT_CACHE_CORRUPTION" in rules(r)


def test_ds41f_patched():
    r = reg()
    e = r["server_mode"]["architect_general"]
    e.update(cache_ram=32768, dsv4_pr26756_patched=True)
    assert b4.audit_registry_cache_policy(r)["verdict"] == "PASS"


def test_hybrid_ckpt():
    r = reg()
    r["server_mode"]["frontdoor"]["ctx_checkpoints"] = 2
    assert "HYBRID_CTX_CHECKPOINTS_MIN_4" in rules(r)


def test_bounded():
    r = reg()
    r["server_mode"]["frontdoor"]["cache_ram"] = -1
    assert "CACHE_RAM_BOUNDED" in rules(r)
    r = reg()
    r["server_mode"]["frontdoor"]["cache_ram"] = 300 * 1024
    assert "CACHE_RAM_BOUNDED" in rules(r)


def test_alias_conflict():
    r = reg()
    r["server_mode"]["worker"] = {"port": 8070, "alias_of": "frontdoor", "model_role": "qwen4_35b", "cache_ram": 1}
    assert "ALIAS_CONSISTENCY" in rules(r)


def test_pin_slots():
    r = reg()
    r["server_mode"]["frontdoor"]["prefix_router_pin_slots"] = True
    assert "NO_UNSAFE_SLOT_PINNING" in rules(r)


def test_receipt():
    p = ROOT / "data/s2-dec19-pack2-20261219"
    j = json.loads((p / "UFH14-B4-CACHE-POLICY-AUDIT.json").read_text())
    assert {"verdict", "servers", "violations", "source"} <= set(j)
    for f in ("UFH14-B4-CACHE-POLICY-AUDIT.json", "UFH14-B4-CACHE-POLICY-AUDIT.md"):
        assert not re.search(r"\d{12,19}", (p / f).read_text())
