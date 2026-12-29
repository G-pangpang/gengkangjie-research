"""Score the controlled scale sweep (labels read only here); tests pre-registered Ha/Hb/Hc."""
import common
import json
import numpy as np
import scale_sweep as S


def methods(z):
    h1 = np.where(z['pv_h1'][..., None], z['centre_h1'], np.nan)
    return {'H0': (z['found_h0'], z['centre3'][..., 0, :]), 'H1': (z['found_h1'], h1), 'MH': (z['found'], z['centre']), 'MH_pupil': (z['found_pupil'], z['centre'])}


def score(model, ds):
    z = dict(np.load(S.OUT / model / f'{ds}.npz')); conds = [str(c) for c in z['conds']]
    k = np.array([float(c[3:]) for c in conds]); kind = [c[:3] for c in conds]
    _, _, D = S.gt_native(ds); D = D[z['idx']]
    out = dict(conds=conds)
    for name, (f, c) in methods(z).items():
        e = np.linalg.norm(np.where(f[..., None], c, np.nan) - z['gt'], axis=-1); e[~np.isfinite(e)] = 1e9; eo = e / k[None]
        r = dict(det=f.mean(0), c5=(eo <= 5).mean(0), c2=(eo <= 2).mean(0))
        if np.isfinite(D).all(): r['rel10'] = (eo <= .1 * D[:, None]).mean(0)
        out[name] = {q: [round(float(x) * 100, 2) for x in v] for q, v in r.items()}
    if np.isfinite(D).all(): dpx = float(np.median(D))
    else:
        import phase0_eval as E
        a = E.load('original', ds); dpx = float(np.nanmedian(np.nanmax(a['ellipse'][z['idx'], 2, 2:4], 1)))   # label-free proxy (letterbox prediction)
    out['pupil_px'] = [round(dpx * kk, 1) for kk in k]
    return out


def tests(r):
    c = r['conds']; i = {n: c.index(n) for n in c}; H1, H0, MH = r['H1']['c5'], r['H0']['c5'], r['MH']['c5']
    Ha = all(m[i['fov0.5']] < m[i['fov1.0']] and m[i['fov0.35']] < m[i['fov0.5']] for m in (H0, H1))
    dH1 = H1[i['fov1.0']] - H1[i['fov0.5']]; dMH = MH[i['fov1.0']] - MH[i['fov0.5']]
    Hb = dMH < .5 * dH1 if dH1 > 0 else None
    Hc = {f: round(MH[i[f'fov{f}']] - H1[i[f'res{f}']], 2) for f in ['0.35', '0.5']}
    return dict(Ha=Ha, Hb=Hb, drop_H1_f1_to_f05=round(dH1, 2), drop_MH_f1_to_f05=round(dMH, 2), Hc_MHfov_minus_H1res=Hc, Hc=all(abs(v) <= 5 for v in Hc.values()))


if __name__ == '__main__':
    res = {}
    for m in S.MODELS:
        for ds in S.DATASETS:
            if not (S.OUT / m / f'{ds}.npz').exists(): continue
            r = score(m, ds); r['tests'] = tests(r); res[f'{m}/{ds}'] = r
            print('==', m, ds, 'pupil_px', r['pupil_px']); print('   conds', r['conds'])
            for name in ['H0', 'H1', 'MH', 'MH_pupil']: print('  ', name, 'C5', r[name]['c5'], 'det', r[name]['det'])
            print('   tests', r['tests'])
    common.dump(S.OUT / 'sweep_results.json', res)
