"""Score the training-side pilot (protocol research/scale_train_pilot_20261126/试验协议.md) on development data. Labels are read only here.

Models orig / T0 / Ts / Tsp x inference P1 / P2 / MS (strain.py predict). References, descriptive: frozen v1.1 (v11b, RITnet) and the
ms_seed of the v1.2 development run (should equal orig_MS). The OpenEDS indicator uses only frames with index % 4 == 0 (never trained on).
Runs once: refuses to overwrite results.json.
  python strain_eval.py
"""
import common
import json, sys
import numpy as np
import phase0_eval as E
import scale_sweep as S
import v11_eval as E11
import strain as T

V11 = E11.V11; V12 = common.ROOT / 'research' / 'v12_dev_20261124'
KEYS = [f'{m}_{k}' for m in T.MODELS for k in T.METHODS]; REFS = ['v11_frozen', 'ms_seed_v12run']
FORWARDS = dict(P1=1, P2=2, MS=6)


def get(ds):
    z = dict(np.load(T.OUT / 'dev' / f'{ds}.npz'))
    z11 = E11.load(V11 / 'dev' / 'v11b' / 'ritnet' / f'{ds}.npz', ds == 'mrl'); z12 = dict(np.load(V12 / 'dev' / 'ritnet' / f'{ds}.npz'))
    assert (z11['idx'] == z['idx']).all() and (z12['idx'] == z['idx']).all(), ds
    M = {k: (z[f'{k}__found'].astype(bool), z[f'{k}__centre']) for k in KEYS}
    M['v11_frozen'] = (z11['found'].astype(bool), z11['centre']); M['ms_seed_v12run'] = (z12['ms_seed__found'].astype(bool), z12['ms_seed__centre'])
    return z, M


def score():
    err = E11.err; out = {}; same = {}
    z, M = get('openeds'); ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers'][z['idx']]; valid = (ref['pupil_area'] > 0)[z['idx']] & (z['idx'] % 4 == 0)
    out['openeds'] = {k: dict(c2=(err(f, c, g)[valid] <= 2).mean(), c5=(err(f, c, g)[valid] <= 5).mean(), n=int(valid.sum())) for k, (f, c) in M.items()}
    z, M = get('neepu_halves'); rows = E.neepu_rows(); g = np.array([r['center'] for r in rows])[z['idx']]; people = np.array([r['person'] for r in rows])[z['idx']]; allv = np.ones(len(g), bool)
    out['neepu'] = {k: dict(c2=E.macro(err(f, c, g) <= 2, people, allv), c5=E.macro(err(f, c, g) <= 5, people, allv)) for k, (f, c) in M.items()}
    for ds in E11.HIST:
        z, M = get(ds); ref, sub, sensor = E.R.V.cohort(ds); idx = z['idx']
        ref = {k: v[idx] for k, v in ref.items()} if isinstance(ref, dict) else {k: ref[k][idx] for k in ref.files}
        sub = sub[idx]; sensor = sensor[idx] if sensor is not None else None
        a, b = M['orig_MS'], M['ms_seed_v12run']; both = a[0] & b[0] & np.isfinite(a[1]).all(1) & np.isfinite(b[1]).all(1)
        same[ds] = dict(found_equal=float((a[0] == b[0]).mean()), centre_within_half_px=float((np.linalg.norm(a[1][both] - b[1][both], axis=1) <= .5).mean()) if both.any() else None)
        for k, (f, c) in M.items():
            cc = E.to_canonical(np.where(f[:, None], c, np.nan), z['shapes']); e = np.linalg.norm(cc - ref['centers'], axis=1); e[~np.isfinite(e)] = 1e9; ne = e / ref['native_scale']
            for u in (E.P.P.M.SENSORS if ds == 'mrl' else [ds]):
                ix = ((sensor == u) if ds == 'mrl' else np.ones(len(sub), bool)) & ref['valid']; key = 'mrl' + u if ds == 'mrl' else ds
                out.setdefault(key, {})[k] = dict(c5=E.macro(e <= 5, sub, ix), native_c2=E.macro(ne <= 2, sub, ix))
    out['nir5'] = {k: {m: float(np.mean([out[d][k][m] for d in E.NIR5])) for m in ['c5', 'native_c2']} for k in out['excuse']}
    z, M = get('popeye'); cl = E.popeye_classes()[z['idx']]
    out['popeye'] = {k: dict(closed_fa=float(f[cl == 'closed'].mean()), open_missing=float((~f[cl == 'correct']).mean())) for k, (f, c) in M.items()}
    z, M = get('closed'); sen, sub = E.closed_meta(); sen = sen[z['idx']]; sub = sub[z['idx']]
    for k, (f, c) in M.items():
        for s in np.unique(sen):
            out.setdefault('closed_mrl' + s, {})[k] = dict(closed_fa=float(np.mean([f[(sen == s) & (sub == p)].mean() for p in np.unique(sub[sen == s])])))
    return out, same


def sweep_scores():
    res = {}
    for ds in S.DATASETS:
        zn = dict(np.load(T.OUT / 'sweep' / f'{ds}.npz')); conds = [str(c) for c in zn['conds']]; k = np.array([float(c[3:]) for c in conds])
        M = {m: (zn[f'{m}__found'].astype(bool), zn[f'{m}__centre']) for m in KEYS}
        zo = dict(np.load(V11 / 'sweep' / 'v11b' / 'ritnet' / f'{ds}.npz')); co = [str(c) for c in zo['conds']]; kk = [co.index(c) for c in conds]
        j = [int(np.where(zo['idx'] == i)[0][0]) for i in zn['idx']]; assert np.allclose(zo['gt'][j][:, kk], zn['gt'])
        M['v11_frozen'] = (zo['found'][j][:, kk].astype(bool), zo['centre'][j][:, kk])
        z2 = dict(np.load(V12 / 'sweep' / 'ritnet' / f'{ds}.npz')); c2 = [str(c) for c in z2['conds']]; k2 = [c2.index(c) for c in conds]
        j2 = [int(np.where(z2['idx'] == i)[0][0]) for i in zn['idx']]; assert np.allclose(z2['gt'][j2][:, k2], zn['gt'])
        M['ms_seed_v12run'] = (z2['ms_seed__found'][j2][:, k2].astype(bool), z2['ms_seed__centre'][j2][:, k2])
        r = dict(conds=conds, n=int(len(zn['idx'])))
        for name, (f, c) in M.items():
            e = np.linalg.norm(np.where(f[..., None], c, np.nan) - zn['gt'], axis=-1); e[~np.isfinite(e)] = 1e9
            r[name] = [round(float(x) * 100, 2) for x in (e / k[None] <= 5).mean(0)]
        r['p2_zoom_median'] = {m: [round(float(x), 2) for x in np.nanmedian(zn[f'{m}__p2_zoom'], 0)] for m in T.MODELS}
        res[ds] = r
    return res


def criteria(dev, sw):
    ind = lambda m: np.array([float(dev[g][m][x]) * 100 for g, x in E11.INDICATORS]); ex = lambda m: float(np.mean(sw['excuse'][m]))
    closed = [g for g in dev if g.startswith('closed_')] + ['popeye']; c = {}
    for tag, m in [('K1', 'Ts_P2'), ('K5_sweep', 'Ts_P1')]:
        d = ex(m) - ex('orig_MS'); c[tag] = dict(method=m, excuse_sweep_mean=round(ex(m), 2), orig_MS=round(ex('orig_MS'), 2), diff=round(d, 2), ok=bool(d >= -1.0))
    for tag, m in [('K2', 'Ts_P2'), ('K5_dev', 'Ts_P1')]:
        d = ind(m) - ind('orig_MS'); c[tag] = dict(method=m, mean=round(float(d.mean()), 2), worst=round(float(d.min()), 2), per_indicator=[round(float(x), 2) for x in d], ok=bool(d.mean() >= -1.0 and d.min() >= -3.0))
    fa = {g: (round(dev[g]['Ts_P1']['closed_fa'] * 100, 2), round(dev[g]['orig_P1']['closed_fa'] * 100, 2)) for g in closed}
    c['K3'] = dict(closed_fa_Ts_vs_orig=fa, ok=bool(all(a <= b + 2.0 for a, b in fa.values())))
    d = ex('Ts_P1') - ex('T0_P1'); c['K4'] = dict(Ts_P1=round(ex('Ts_P1'), 2), T0_P1=round(ex('T0_P1'), 2), diff=round(d, 2), ok=bool(d >= 5.0))
    c['K5'] = dict(ok=bool(c['K5_sweep']['ok'] and c['K5_dev']['ok']), note='bonus, not part of the pass rule')
    c['PASS'] = bool(c['K1']['ok'] and c['K2']['ok'] and c['K3']['ok'] and c['K4']['ok'])
    return c


if __name__ == '__main__':
    dest = T.OUT / 'results.json'
    if dest.exists(): sys.exit('results.json exists: the pilot is scored once')
    dev, same = score(); sw = sweep_scores(); crit = criteria(dev, sw)
    res = dict(note='Training-side pilot, development data only. OpenEDS indicator on index % 4 == 0 frames. v11_frozen and ms_seed_v12run are descriptive references.',
               indicators=[f'{g}:{m}' for g, m in E11.INDICATORS], forwards=FORWARDS, dev=dev, sweep=sw, criteria=crit, orig_MS_vs_v12_ms_seed=same)
    common.dump(dest, res)
    print(json.dumps(crit, indent=1, ensure_ascii=False, default=float))
    order = KEYS + REFS
    for ds, x in sw.items():
        print('== sweep', ds, x['conds'])
        for n in order: print('  ', n.ljust(15), x[n], 'mean', round(float(np.mean(x[n])), 1))
    print('== dev indicators', res['indicators'])
    for n in order: print('  ', n.ljust(15), [round(float(dev[g][n][m]) * 100, 1) for g, m in E11.INDICATORS])
    print('== closed-eye FA %', [g for g in dev if g.startswith('closed_')] + ['popeye'])
    for n in order: print('  ', n.ljust(15), [round(dev[g][n]['closed_fa'] * 100, 1) for g in dev if g.startswith('closed_')] + [round(dev['popeye'][n]['closed_fa'] * 100, 1)])
    print('== per-device c5', [g for g in ['excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens']])
    for n in order: print('  ', n.ljust(15), [round(float(dev[g][n]['c5']) * 100, 1) for g in ['excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens']])
    print('== orig_MS vs v1.2-run ms_seed', json.dumps(same, default=float))
