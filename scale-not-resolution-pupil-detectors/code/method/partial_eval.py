"""Interim look (no MRL needed): OpenEDS, neepu, NIR5 per model under MH-Canon v1.0, for whatever files exist."""
import common
import sys
import numpy as np
import mh_eval as ME, phase0_eval as E, mh_run as MR, geo_adapt as G


def one(folder, m):
    out = {}
    ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers']; valid = ref['pupil_area'] > 0
    p = folder / m / 'openeds.npz'
    if p.exists():
        z = dict(np.load(p)); out['openeds'] = {k: ((ME.err(f, c, g)[valid] <= 5).mean() * 100) for k, (f, c) in ME.methods(z).items() if k in ('H0', 'MH')}
    nir = {}
    for ds in E.NIR5:
        p = folder / m / f'{ds}.npz'
        if not p.exists(): continue
        z = dict(np.load(p)); ref2, sub, _ = E.R.V.cohort(ds)
        for k in ('H0', 'MH'):
            f, c = ME.methods(z)[k]; cc = E.to_canonical(np.where(f[:, None], c, np.nan), z['shapes']); e = np.linalg.norm(cc - ref2['centers'], axis=1); e[~np.isfinite(e)] = 1e9
            nir.setdefault(k, {})[ds] = E.macro(e <= 5, sub, ref2['valid']) * 100
    out['nir'] = nir
    return out


if __name__ == '__main__':
    rows = [(MR.OUT1 / 'mh', m) for m in ['original', 'half_s0', 'replay_s0', 'replay_s1', 'replay_s2']] + [(G.OUT / 'mh', f'{a}_s{s}') for a in G.ARMS for s in G.SEEDS]
    for folder, m in rows:
        r = one(folder, m); n = r['nir']
        s = f"{m:14s} OpenEDS H0/MH " + ('/'.join(f'{v:.2f}' for v in r['openeds'].values()) if 'openeds' in r else '-')
        if 'MH' in n:
            s += ' | NIR5 MH ' + ' '.join(f'{d}:{v:.1f}' for d, v in n['MH'].items())
            if len(n['MH']) == 5: s += f" mean {np.mean(list(n['MH'].values())):.2f} (H0 {np.mean(list(n['H0'].values())):.2f})"
        print(s)
