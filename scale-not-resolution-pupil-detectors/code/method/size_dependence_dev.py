"""EXPLORATORY, post hoc, development data only (2026-11-11): does detector correctness depend on the GT pupil size WITHIN a device?
Uses the frozen Phase-1 per-frame predictions (research/v2_phase1_20261104/mh/<model>/*.npz) and the GT sizes that exist
(OpenEDS pupil_area, neepu radius, MEYE masks). Quintile bins of GT diameter; C5 (OpenEDS native px, neepu native px,
MEYE canonical px). Output: research/paper_v2_plan_20261104/size_dependence_dev.json"""
import sys, json
sys.path.insert(0, r'<workstation>\双目近红外\experiments\v2_geometry_consistency')
import numpy as np
import phase0_eval as E
import mh_eval as ME
from pathlib import Path

ROOT = Path(r'<workstation>\双目近红外\research\v2_phase1_20261104\mh')
out = {}


def table(name, diam, ok_by, valid, nb=5):
    d = diam[valid]; qs = np.quantile(d, np.linspace(0, 1, nb + 1)); b = np.clip(np.searchsorted(qs, d, side='right') - 1, 0, nb - 1)
    rows = []
    for k in range(nb):
        m = b == k; r = dict(bin=k, d_lo=float(qs[k]), d_hi=float(qs[k + 1]), n=int(m.sum()))
        for meth, ok in ok_by.items(): r[meth] = round(float(ok[valid][m].mean()) * 100, 1)
        rows.append(r)
    rho = {}
    for meth, ok in ok_by.items():
        x = d; y = ok[valid].astype(float); rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y + 1e-9 * np.arange(len(y))))
        rho[meth] = round(float(np.corrcoef(x, y)[0, 1]), 3)
    out[name] = dict(rows=rows, pointbiserial_r=rho, d_ratio_p95_p5=float(np.percentile(d, 95) / np.percentile(d, 5)))
    print(f'\n== {name}  (n={valid.sum()}, diameter p5-p95 ratio {out[name]["d_ratio_p95_p5"]:.2f})')
    print('bin  d_range        n    ' + '  '.join(f'{m:>7}' for m in ok_by))
    for r in rows: print(f"{r['bin']}   {r['d_lo']:6.1f}-{r['d_hi']:6.1f}  {r['n']:5d}  " + '  '.join(f'{r[m]:7.1f}' for m in ok_by))
    print('r(diam, correct): ', rho)


for model in ['original', 'replay_s0']:
    print(f'\n######## model {model}')
    z = dict(np.load(ROOT / model / 'openeds.npz')); ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers']; valid = ref['pupil_area'] > 0
    diam = 2 * np.sqrt(np.maximum(ref['pupil_area'], 0) / np.pi)
    ms = ME.methods(z); ok = {k: ME.err(*ms[k], g) <= 5 for k in ['H0', 'H1', 'MH']}
    table(f'{model}:openeds C5', diam, ok, valid)
    z = dict(np.load(ROOT / model / 'neepu_halves.npz')); rows = E.neepu_rows(); g = np.array([r['center'] for r in rows]); diam = 2 * np.array([r['radius'] for r in rows], float)
    ms = ME.methods(z); ok = {k: ME.err(*ms[k], g) <= 5 for k in ['H0', 'H1', 'MH']}
    table(f'{model}:neepu C5(native)', diam, ok, np.isfinite(diam) & (diam > 0))
    z = dict(np.load(ROOT / model / 'meye.npz')); ref, sub, sensor = E.R.V.cohort('meye'); idx = z['idx'] if 'idx' in z else np.arange(len(sub))
    area = ref['masks'][idx].reshape(len(idx), -1).astype(bool).sum(1); diam = 2 * np.sqrt(area / np.pi); v = ref['valid'][idx] & (area > 0)
    ms = ME.methods(z); ok = {}
    for k in ['H0', 'H1', 'MH']:
        f, c = ms[k]; cc = E.to_canonical(np.where(f[:, None], c, np.nan), z['shapes']); e = np.linalg.norm(cc - ref['centers'][idx], axis=1); e[~np.isfinite(e)] = 1e9; ok[k] = e <= 5
    table(f'{model}:meye C5(canonical)', diam, ok, v)
Path(r'<workstation>\双目近红外\research\paper_v2_plan_20261104\size_dependence_dev.json').write_text(json.dumps(out, indent=1))
