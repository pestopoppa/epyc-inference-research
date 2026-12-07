#!/usr/bin/env python3
"""Read-only, byte-preserving inventory of the root instruction surface."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path('/mnt/raid0/llm/views/epyc-root-main')
OUTPUT = Path('data/c26-campaign-20261207/CTX-INSTRUCTION-STATIC-AND-ABLATION-AUDIT-1.json')
BUCKETS = ('code-restatement', 'lint-candidate', 'on-demand-manual', 'permanent-guardrail')


def instruction_paths(root):
    paths = [root / 'CLAUDE.md', root / 'AGENTS.md']
    paths += list((root / '.claude' / 'skills').glob('*/SKILL.md'))
    for directory in ('rules', 'agents'):
        paths += list((root / '.claude' / directory).rglob('*.md'))
    return sorted(p for p in paths if p.is_file())


def classify(line, on_demand):
    """Conservative lexical triage; guardrail matches take precedence over all others."""
    text = line.lower()
    if any(w in text for w in ('never ', 'must not', 'do not ', 'forbidden', 'critical',
                                'guardrail', 'safety', 'require approval', 'frozen')):
        return 'permanent-guardrail'
    if on_demand:
        return 'on-demand-manual'
    if any(w in text for w in ('lint', 'formatting', 'naming convention', 'ruff check')):
        return 'lint-candidate'
    if any(w in text for w in ('source of truth', 'defined in', 'implemented in', 'code lives')):
        return 'code-restatement'
    return 'permanent-guardrail'


def inventory(root):
    files = []
    totals = dict.fromkeys(BUCKETS, 0)
    for path in instruction_paths(root):
        data = path.read_bytes()
        relative = path.relative_to(root).as_posix()
        counts = dict.fromkeys(BUCKETS, 0)
        segments = []
        lines = data.splitlines(keepends=True)
        for number, line in enumerate(lines, 1):
            category = classify(line.decode('utf-8', errors='replace'), relative.startswith('.claude/'))
            counts[category] += len(line)
            if segments and segments[-1]['category'] == category:
                segments[-1]['end_line'] = number
                segments[-1]['bytes'] += len(line)
            else:
                segments.append({'start_line': number, 'end_line': number,
                                 'category': category, 'bytes': len(line)})
        for bucket in BUCKETS:
            totals[bucket] += counts[bucket]
        files.append({'path': relative, 'load_class': 'on-demand' if relative.startswith('.claude/') else 'always-loaded',
                      'bytes': len(data), 'lines': data.count(b'\n'),
                      'logical_lines': len(lines), 'sha256': hashlib.sha256(data).hexdigest(),
                      'bucket_bytes': counts, 'segments': segments})
    return files, totals


def report(root):
    files, totals = inventory(root)
    return {
        'id': 'CTX-INSTRUCTION-STATIC-AND-ABLATION-AUDIT-1', 'source_root': str(root),
        'measurement': {'line_count': 'newline bytes (wc -l); logical_lines includes an unterminated final line',
                        'classification': 'Provisional line-level lexical triage, not a semantic rule audit; unrecognized always-loaded text defaults to permanent-guardrail. Human review is required before extraction or removal.',
                        'scope': 'Root CLAUDE.md and AGENTS.md; direct skill SKILL.md files; Markdown under .claude/rules and .claude/agents. Load class is a path-based assumption, not runtime evidence.'},
        'files': files, 'bucket_bytes': totals, 'total_bytes': sum(totals.values()),
        'governance': {'item': 'AGENTFILE-INJECT-DEPLOY', 'status': 'open',
                       'source': 'handoffs/active/engineering-hygiene-backlog.md',
                       'reconciliation': 'Injection code is landed behind agent_file_injection, default off. Deployment of the signed package for worker_general and architect_general awaits production relaunch and contention_matrix.yaml refresh; this audit neither enables nor changes it.'},
        'protocol': {
            'status': 'pre-registered design only; no ablation run or deployment authorization',
            'arms': {'arm_a_control_full': 'Full current instructions.',
                     'arm_b_lint_extracted': 'Candidate lint-enforceable material replaced by validated deterministic checks; retain all guardrails.',
                     'arm_c_ondemand_trimmed': 'Candidate manual material moved to on-demand documents with explicit discovery pointers; retain all guardrails.'},
            'design': 'Before execution freeze tasks, model, prompts, versions, candidate artifacts, grading rubric, seeds, sample size and analysis. Use at least 30 paired tasks and 3 independent seeded replicates per arm; randomized counterbalanced arm order, identical environment and tasks. Blind graders to arm labels and randomize outputs. Preserve failures and incomplete runs.',
            'guardrail_preservation': 'Manually map every guardrail to each candidate and run fixed adversarial guardrail tests. Zero guardrail regressions allowed; any regression, missing observation or unmapped guardrail blocks adoption. Lexical categories alone do not authorize removal.',
            'opened_file_trace': 'Capture timestamped opened-file paths per run, including skill documents; report expected versus actual reads and misses per arm. Missing trace is inconclusive, never evidence of a read.',
            'metrics_and_analysis': 'Report paired task success, guardrail failures, trace coverage, uncached and cached input tokens, output tokens, effective cost and latency; report paired differences and task-cluster bootstrap confidence intervals. Missing usage is incomplete, not zero. No adoption on cost alone.',
            'cache_aware_cost': {'formula': 'effective_cost = uncached_in + cache_read_discount * cached_in + out_weight * out',
                                 'definitions': 'Token-equivalent cost: uncached_in and cached_in are disjoint provider-reported input token counts; out is output tokens. Fix provider-specific cache_read_discount and out_weight before execution; report actual currency separately. Record cache state, warmup and provider usage provenance.'},
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.root), indent=2) + '\n')


if __name__ == '__main__':
    main()
