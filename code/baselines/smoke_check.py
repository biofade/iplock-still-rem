"""50-row smoke gate for the baselines plan."""
import json, sys, math
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parent.parent
p = BASE / 'results' / 'baselines_partial_smoke50.csv'
if not p.exists():
    raise SystemExit(f'missing {p}')
d = pd.read_csv(p)
out = {}
out['n_rows'] = int(len(d))
out['n_errors'] = int(d['_err'].notna().sum()) if '_err' in d else 0
out['n_cohorts'] = int(d['cohort'].nunique())
out['by_subset'] = {str(k): int(v) for k, v in d.groupby('subset').size().items()}
out['by_cohort_mode'] = {str(k): int(v) for k, v in d.groupby(['cohort', 'mode']).size().items()}
out['time_mean_s'] = float(pd.to_numeric(d['_sec'], errors='coerce').mean())
out['time_max_s'] = float(pd.to_numeric(d['_sec'], errors='coerce').max())
out['rss_max_mb'] = float(pd.to_numeric(d['_rss_mb'], errors='coerce').max()) if '_rss_mb' in d else None
if '_ipsae_absdiff' in d:
    out['ipsae_absdiff_max'] = float(pd.to_numeric(d['_ipsae_absdiff'], errors='coerce').max())
    out['ipsae_gate_pass'] = bool(out['ipsae_absdiff_max'] < 1e-6)
ds = pd.to_numeric(d['dSASA'], errors='coerce')
out['dsasa_min'] = float(ds.min()); out['dsasa_negative_count'] = int((ds < -1e-6).sum())
out['iplddt_min'] = float(pd.to_numeric(d['interface_pLDDT'], errors='coerce').min())
out['iplddt_max'] = float(pd.to_numeric(d['interface_pLDDT'], errors='coerce').max())
out['pass_all'] = bool(out['n_errors'] == 0 and out['ipsae_gate_pass'] and out['dsasa_negative_count'] == 0 and
                       (out['rss_max_mb'] is None or out['rss_max_mb'] < 1500))
(BASE / 'smoke_gate.json').write_text(json.dumps(out, indent=2, default=str), encoding='utf-8')
print(json.dumps(out, indent=2, default=str))
