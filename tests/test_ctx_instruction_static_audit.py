import importlib.util
import json
from pathlib import Path

SCRIPT = Path('scripts/benchmark/ctx_instruction_static_audit.py')
SPEC = importlib.util.spec_from_file_location('ctx_audit', SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_inventory_exact_and_read_only(tmp_path):
    root = tmp_path / 'root'
    skill = root / '.claude/skills/demo/SKILL.md'
    rule = root / '.claude/rules/policy.md'
    skill.parent.mkdir(parents=True)
    rule.parent.mkdir(parents=True)
    inputs = {root / 'CLAUDE.md': b'Never edit\nDefined in code\nLint formatting\n',
              root / 'AGENTS.md': b'guardrail', skill: b'manual\n', rule: b'Do not mutate\n'}
    for path, data in inputs.items():
        path.write_bytes(data)
    before = {p: p.read_bytes() for p in inputs}
    files, totals = audit.inventory(root)
    assert {p: p.read_bytes() for p in inputs} == before
    assert sum(totals.values()) == sum(map(len, inputs.values()))
    assert set(totals) == set(audit.BUCKETS)
    assert all(totals.values())
    for file in files:
        data = (root / file['path']).read_bytes()
        assert file['bytes'] == len(data) == sum(file['bucket_bytes'].values())
        assert file['bytes'] == sum(s['bytes'] for s in file['segments'])
        assert file['lines'] == data.count(b'\n')
        assert file['sha256'] == audit.hashlib.sha256(data).hexdigest()


def test_artifact_protocol_and_reconciliation():
    artifact = json.loads(audit.OUTPUT.read_text())
    assert artifact['governance']['item'] == 'AGENTFILE-INJECT-DEPLOY'
    assert artifact['governance']['status'] == 'open'
    assert 'relaunch' in artifact['governance']['reconciliation']
    protocol = artifact['protocol']
    assert set(protocol['arms']) == {'arm_a_control_full', 'arm_b_lint_extracted',
                                      'arm_c_ondemand_trimmed'}
    assert 'Zero guardrail regressions' in protocol['guardrail_preservation']
    assert 'opened-file' in protocol['opened_file_trace']
    assert protocol['cache_aware_cost']['formula'] == (
        'effective_cost = uncached_in + cache_read_discount * cached_in + out_weight * out')
    assert sum(artifact['bucket_bytes'].values()) == artifact['total_bytes']
    assert sum(f['bytes'] for f in artifact['files']) == artifact['total_bytes']


def test_real_source_unchanged():
    before, _ = audit.inventory(audit.ROOT)
    artifact = audit.report(audit.ROOT)
    after, _ = audit.inventory(audit.ROOT)
    assert before == after == artifact['files']
