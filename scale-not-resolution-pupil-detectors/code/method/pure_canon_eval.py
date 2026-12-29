"""Score PuRe inside the canonicalization framework (protocol research/third_detector_pure_20261128/试验协议.md). Labels are read only here.

Members are built from the raw candidates stored by pure_canon.py: H0 (if valid) plus the member's valid views, highest PuRe
confidence wins (ties keep H0); found = H0 valid (primary rule). Before scoring, H0 of this run must equal the 2026-11-05
baseline 'pure_any' image by image. Runs once: refuses to overwrite results.json.
  python pure_canon_eval.py
"""
import common
import json, sys
import numpy as np
import pure_eval as PV
import pure_baseline as PB
import pure_canon as PC
import scale_sweep as SS

MEMBERS = {'L': [0, 1, 2, 3], 'G': [4, 5], 'F3': [6]}
CALLS = dict(H0=1, L=5, G=3, F3=2)
CLOSED = ['popeye', 'closed_mrl01', 'closed_mrl02', 'closed_mrl03']


def member(z, views):
    """-> found (primary rule), centre, confidence of the selected candidate, index of the selection (0 = H0)."""
    ok0 = z['h0_ok'].astype(bool); conf = np.concatenate([np.where(ok0, z['h0_conf'], -np.inf)[..., None], np.where(z['v_ok'][..., views].astype(bool), z['v_conf'][..., views], -np.inf)], -1)
    cen = np.concatenate([z['h0_centre'][..., None, :], z['v_centre'][..., views, :]], -2); pick = conf.argmax(-1)
    c = np.take_along_axis(cen, pick[..., None, None], -2)[..., 0, :]; best = np.take_along_axis(conf, pick[..., None], -1)[..., 0]
    return ok0, np.where(ok0[..., None], c, np.nan), best, pick


def methods(z):
    out = {'H0': (z['h0_ok'].astype(bool), np.where(z['h0_ok'].astype(bool)[..., None], z['h0_centre'], np.nan))}
    for name, views in MEMBERS.items():
        f, c, best, _ = member(z, views); out[name] = (f, c); f66 = f & (best > .66); out[name + '_066'] = (f66, np.where(f66[..., None], c, np.nan))
    f66 = out['H0'][0] & (z['h0_conf'] > .66); out['H0_066'] = (f66, np.where(f66[..., None], z['h0_centre'], np.nan))
    return out


def reproduce():
    """H0 of this run against the frozen 2026-11-05 baseline (acceptance any, fix coordinates)."""
    rep = {}
    for kind, names in [('pred', PC.DATASETS), ('sweep', SS.DATASETS)]:
        for ds in names:
            new = dict(np.load(PC.OUT / ('dev' if kind == 'pred' else 'sweep') / f'{ds}.npz')); old = dict(np.load(PB.OUT / kind / f'{ds}.npz'))
            f, c = PV.found_centre(old, 'pure', 'any'); g = new['h0_ok'].astype(bool); assert f.shape == g.shape, (kind, ds)
            d = np.abs(np.where(f[..., None], c, 0) - np.where(g[..., None], new['h0_centre'], 0)).max()
            rep[f'{kind}:{ds}'] = dict(n=int(f.size), found_equal=bool((f == g).all()), max_centre_diff=float(d))
            assert (f == g).all() and d < 1e-6, (kind, ds, rep[f'{kind}:{ds}'])
    return rep


def sweep_score(ds):
    z = dict(np.load(PC.OUT / 'sweep' / f'{ds}.npz')); conds = [str(c) for c in z['conds']]; k = np.array([float(c[3:]) for c in conds]); out = dict(conds=conds, n=int(len(z['idx'])))
    def c5(f, c):
        e = np.linalg.norm(np.where(f[..., None], c, np.nan) - z['gt'], axis=-1); e[~np.isfinite(e)] = 1e9; return e / k[None] <= 5
    for name, (f, c) in methods(z).items(): out[name] = dict(c5=[round(float(x) * 100, 2) for x in c5(f, c).mean(0)], det=[round(float(x) * 100, 2) for x in f.mean(0)])
    ok0 = z['h0_ok'].astype(bool); any_ok = c5(ok0, z['h0_centre'])
    for j in MEMBERS['L']: any_ok = any_ok | (ok0 & c5(z['v_ok'][..., j].astype(bool), z['v_centre'][..., j, :]))
    out['oracle_H0_or_ladder'] = dict(c5=[round(float(x) * 100, 2) for x in any_ok.mean(0)])
    for j, v in enumerate(PC.VIEWS): out['view_' + v] = dict(c5=[round(float(x) * 100, 2) for x in c5(z['v_ok'][..., j].astype(bool), z['v_centre'][..., j, :]).mean(0)])
    _, _, _, pick = member(z, MEMBERS['L']); out['L_pick_share'] = {n: [round(float(x) * 100, 1) for x in (pick == i).mean(0)] for i, n in enumerate(['H0'] + [PC.VIEWS[j] for j in MEMBERS['L']])}
    old = dict(np.load(PB.OUT / 'sweep' / f'{ds}.npz')); f, c = PV.found_centre(old, 'pure_wide', 'any'); out['pure_wide_any'] = dict(c5=[round(float(x) * 100, 2) for x in c5(f, c).mean(0)])
    return out


def criteria(dev, sw):
    c = {}
    for ds in SS.DATASETS:
        r = sw[ds]; i05 = r['conds'].index('fov0.5'); i1 = r['conds'].index('fov1.0'); p05, p1, l05, l1 = r['H0']['c5'][i05], r['H0']['c5'][i1], r['L']['c5'][i05], r['L']['c5'][i1]
        c[f'P1_{ds}'] = dict(pure_f05=p05, pure_f1=p1, L_f05=l05, needed=round(p05 + .5 * (p1 - p05), 2), ok=bool(l05 >= p05 + .5 * (p1 - p05)))
        c[f'P2_{ds}'] = dict(pure_f1=p1, L_f1=l1, diff=round(l1 - p1, 2), ok=bool(l1 >= p1 - 2.0))
    d = np.array([(dev[g]['L'][m] - dev[g]['H0'][m]) * 100 for g, m in PV.B1_GROUPS])
    c['P3'] = dict(groups=[f'{g}:{m}' for g, m in PV.B1_GROUPS], per_indicator=[round(float(x), 2) for x in d], mean=round(float(d.mean()), 2), worst=round(float(d.min()), 2), ok=bool(d.mean() >= -1.0 and d.min() >= -3.0))
    c['PASS'] = bool(all(v['ok'] for k, v in c.items() if k != 'PASS'))
    return c


if __name__ == '__main__':
    dest = PC.OUT / 'results.json'
    if dest.exists(): sys.exit('results.json exists: scored once')
    rep = reproduce(); ver = PV.verify_scorer()
    L = lambda ds: dict(np.load(PC.OUT / 'dev' / f'{ds}.npz')); dev = PV.score_generic(L, methods)
    wide = PV.score_generic(lambda ds: dict(np.load(PB.OUT / 'pred' / f'{ds}.npz')), lambda z: {'pure_wide_any': PV.found_centre(z, 'pure_wide', 'any')})
    for g in dev: dev[g].update(wide[g])
    sw = {ds: sweep_score(ds) for ds in SS.DATASETS}; crit = criteria(dev, sw)
    res = dict(note='PuRe in the canonicalization framework, development data only. H0 = PuRe defaults on the whole image (acceptance any, fix coordinates). pure_wide_any copied from the 2026-11-05 baseline predictions.',
               calibration=dict(d_min=PC.D_MIN, d_max=PC.D_MAX, d_src=PC.D_SRC), calls=CALLS, reproduction=rep, scorer_verification=ver, criteria=crit, sweep=sw, dev=dev)
    common.dump(dest, res); print(json.dumps(crit, indent=1, ensure_ascii=False))
    order = ['H0', 'L', 'G', 'F3', 'pure_wide_any', 'oracle_H0_or_ladder', 'L_066', 'H0_066'] + ['view_' + v for v in PC.VIEWS]
    for ds, r in sw.items():
        print('== sweep', ds, r['conds'])
        for n in order: print('  ', n.ljust(22), r[n]['c5'])
        print('   L pick share', r['L_pick_share'])
    names = ['H0', 'L', 'G', 'F3', 'pure_wide_any', 'L_066', 'H0_066']
    print('== dev indicators', [f'{g}:{m}' for g, m in PV.B1_GROUPS])
    for n in names: print('  ', n.ljust(15), [round(dev[g][n][m] * 100, 1) for g, m in PV.B1_GROUPS])
    print('== closed-eye FA %', CLOSED)
    for n in names: print('  ', n.ljust(15), [round(dev[g][n]['closed_fa'] * 100, 1) for g in CLOSED])
    print('== reproduction', json.dumps(rep))
