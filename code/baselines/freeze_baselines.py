"""Build the staged v2 frozen baselines directory (final move to canonical done separately)."""
from __future__ import annotations
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STAGE = Path(os.environ.get('BASELINES_V2_STAGE', str(ROOT / 'stage_frozen_baselines')))
MET = ROOT / 'metrics'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    for sub in ['code', 'scores', 'metrics', 'meta']:
        (STAGE / sub).mkdir(parents=True, exist_ok=True)
    jobs = [
        (ROOT / 'code' / 'run_all_baselines.py', STAGE / 'code' / 'run_all_baselines.py'),
        (ROOT / 'code' / 'evaluate_baselines.py', STAGE / 'code' / 'evaluate_baselines.py'),
        (ROOT / 'code' / 'baselines_core.py', STAGE / 'code' / 'baselines_core.py'),
        (ROOT / 'code' / 'build_manifest.py', STAGE / 'code' / 'build_manifest.py'),
        (ROOT / 'code' / 'smoke_check.py', STAGE / 'code' / 'smoke_check.py'),
        (ROOT / 'code' / 'make_baselines_report.py', STAGE / 'code' / 'make_baselines_report.py'),
        (ROOT / 'code' / 'freeze_baselines.py', STAGE / 'code' / 'freeze_baselines.py'),
        (ROOT / 'code' / 'correct_scores_v2.py', STAGE / 'code' / 'correct_scores_v2.py'),
        (ROOT / 'results' / 'dev_static_baselines.csv', STAGE / 'scores' / 'dev_static_baselines.csv'),
        (ROOT / 'results' / 'dev_4a_baselines.csv', STAGE / 'scores' / 'dev_4a_baselines.csv'),
        (ROOT / 'results' / 'external_5820_baselines.csv', STAGE / 'scores' / 'external_5820_baselines.csv'),
        (MET / 'baselines_summary_all_cohorts.csv', STAGE / 'metrics' / 'baselines_summary_all_cohorts.csv'),
        (MET / 'baselines_per_target_metrics.csv', STAGE / 'metrics' / 'baselines_per_target_metrics.csv'),
        (MET / 'baselines_quantitative_corr.csv', STAGE / 'metrics' / 'baselines_quantitative_corr.csv'),
        (MET / 'baselines_4a_robustness.csv', STAGE / 'metrics' / 'baselines_4a_robustness.csv'),
        (MET / 'baselines_4a_robustness_summary.csv', STAGE / 'metrics' / 'baselines_4a_robustness_summary.csv'),
        (MET / 'baselines_4a_robustness_by_cohort.csv', STAGE / 'metrics' / 'baselines_4a_robustness_by_cohort.csv'),
        (MET / 'baselines_coverage_qa.csv', STAGE / 'metrics' / 'baselines_coverage_qa.csv'),
        (MET / 'baselines_v1_v2_metric_diffs.csv', STAGE / 'metrics' / 'baselines_v1_v2_metric_diffs.csv'),
        (ROOT / 'ranking_confidence_recomputed.csv', STAGE / 'metrics' / 'ranking_confidence_recomputed.csv'),
        (ROOT / 'baselines_manifest.csv', STAGE / 'meta' / 'baselines_manifest.csv'),
        (ROOT / 'smoke_gate.json', STAGE / 'meta' / 'smoke_gate.json'),
        (ROOT / 'audit_evidence.json', STAGE / 'meta' / 'audit_evidence.json'),
        (ROOT / 'BASELINE_AUDIT_AND_CORRECTIONS.md', STAGE / 'BASELINE_AUDIT_AND_CORRECTIONS.md'),
        (ROOT / 'CHANGELOG.md', STAGE / 'CHANGELOG.md'),
    ]
    for src, dst in jobs:
        if not src.exists():
            raise SystemExit(f'missing {src}')
        shutil.copy2(src, dst)
    (STAGE / 'VERSION.txt').write_text(
        'version=2\ndate=2026-12-18\nsupersedes=frozen_baselines_v1_superseded\n'
        'ranking_confidence=0.8*ipTM+0.2*pTM\ntie_policy=expected_random_tie_break\n', encoding='utf-8')
    # report (uses v2 metrics in ROOT)
    env = dict(os.environ, BASELINES_V2_BASE=str(ROOT), BASELINES_OUT=str(STAGE))
    r = subprocess.run([sys.executable, str(ROOT / 'code' / 'make_baselines_report.py')], env=env,
                       cwd=str(ROOT), capture_output=True, text=True)
    print(r.stdout[-1000:])
    if r.returncode != 0:
        raise SystemExit(r.stderr[-3000:])
    # counts gate
    n1 = len(pd.read_csv(STAGE / 'scores' / 'dev_static_baselines.csv'))
    n2 = len(pd.read_csv(STAGE / 'scores' / 'dev_4a_baselines.csv'))
    n3 = len(pd.read_csv(STAGE / 'scores' / 'external_5820_baselines.csv'))
    assert (n1, n2, n3) == (5350, 5350, 5820)
    files = sorted([p for p in STAGE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt'])
    lines = [f'{sha(p)}  {p.relative_to(STAGE).as_posix()}' for p in files]
    (STAGE / 'SHA256SUMS.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('staged', STAGE, 'files', len(files) + 1, 'rows', n1, n2, n3)


if __name__ == '__main__':
    main()
