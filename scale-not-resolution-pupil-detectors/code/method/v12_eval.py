"""Score MH-Canon v1.2-dev variants against frozen v1.1 (v11b) and ms_seed on development data (labels read only here).

Criteria (a)-(f) and the selection rule are those of research/v12_dev_20261124/v12_开发协议.md.
The 7 development indicators are v11_eval.INDICATORS. v1.1 reference = frozen v11b outputs in research/v11_dev_20261111.
  python v12_eval.py
"""
import common
import json
import numpy as np
import phase0_eval as E
import scale_sweep as S
import v11_eval as E11
import v12_run as R

V11 = common.ROOT / 'research' / 'v11_dev_20261111'
NEW = list(R.METHODS)   # v12a v12b v12c ms_seed
BACKBONES = ['original', 'ritnet']


def load12(path, stride_mrl):
    """v12 files store '<method>__<field>' arrays and 'idx' (MRL already on the stride-3 grid); same filtering as v11_eval.load."""
    z = dict(np.load(path)); idx = z['idx']; n = len(idx)
    if stride_mrl:
        keep = idx % 3 == 0
        if not keep.all(): z = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v) for k, v in z.items()}
    return z


def getter(backbone):
    def get(ds):
        z11 = E11.load(V11 / 'dev' / 'v11b' / backbone / f'{ds}.npz', ds == 'mrl')
        z12 = load12(R.OUT / 'dev' / backbone / f'{ds}.npz', ds == 'mrl')
        assert (z11['idx'] == z12['idx']).all(), (backbone, ds)
        m = {'v11': (z11['found'], z11['centre'])}
        for k in NEW: m[k] = (z12[f'{k}__found'].astype(bool), z12[f'{k}__centre'])
        return z12, m
    return get


def score(backbone):
    get = getter(backbone); err = E11.err; out = {}
    z, M = get('openeds'); ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers'][z['idx']]; valid = (ref['pupil_area'] > 0)[z['idx']]
    out['openeds'] = {k: dict(c2=(err(f, c, g)[valid] <= 2).mean(), c5=(err(f, c, g)[valid] <= 5).mean()) for k, (f, c) in M.items()}
    z, M = get('neepu_halves'); rows = E.neepu_rows(); g = np.array([r['center'] for r in rows])[z['idx']]; people = np.array([r['person'] for r in rows])[z['idx']]; allv = np.ones(len(g), bool)
    out['neepu'] = {k: dict(c2=E.macro(err(f, c, g) <= 2, people, allv), c5=E.macro(err(f, c, g) <= 5, people, allv)) for k, (f, c) in M.items()}
    for ds in E11.HIST:
        z, M = get(ds); ref, sub, sensor = E.R.V.cohort(ds); idx = z['idx']
        ref = {k: v[idx] for k, v in ref.items()} if isinstance(ref, dict) else {k: ref[k][idx] for k in ref.files}
        sub = sub[idx]; sensor = sensor[idx] if sensor is not None else None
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
    fw, nimg = {k: 0.0 for k in NEW}, 0
    for ds in R.DEV:
        z = load12(R.OUT / 'dev' / backbone / f'{ds}.npz', ds == 'mrl'); n = len(z['idx']); nimg += n
        for k in NEW: fw[k] += float(np.sum(z[f'{k}__forwards']))
    z11fw, n11 = 0.0, 0
    for ds in R.DEV:
        z = E11.load(V11 / 'dev' / 'v11b' / backbone / f'{ds}.npz', ds == 'mrl'); z11fw += float(np.sum(z['forwards'])); n11 += len(z['forwards'])
    out['forwards_dev_mean'] = dict({k: round(v / nimg, 3) for k, v in fw.items()}, v11=round(z11fw / n11, 3))
    return out


def sweep_scores(backbone):
    res = {}
    for ds in S.DATASETS:
        zn = dict(np.load(R.OUT / 'sweep' / backbone / f'{ds}.npz')); zo = dict(np.load(V11 / 'sweep' / 'v11b' / backbone / f'{ds}.npz'))
        conds = [str(c) for c in zn['conds']]; co = [str(c) for c in zo['conds']]; kk = [co.index(c) for c in conds]
        j = [int(np.where(zo['idx'] == i)[0][0]) for i in zn['idx']]; k = np.array([float(c[3:]) for c in conds])
        assert np.allclose(zo['gt'][j][:, kk], zn['gt'])
        M = {'v11': (zo['found'][j][:, kk].astype(bool), zo['centre'][j][:, kk])}
        for m in NEW: M[m] = (zn[f'{m}__found'].astype(bool), zn[f'{m}__centre'])
        r = dict(conds=conds)
        for name, (f, c) in M.items():
            e = np.linalg.norm(np.where(f[..., None], c, np.nan) - zn['gt'], axis=-1); e[~np.isfinite(e)] = 1e9
            r[name] = [round(float(x) * 100, 2) for x in (e / k[None] <= 5).mean(0)]
        r['forwards'] = {m: [round(float(x), 2) for x in zn[f'{m}__forwards'].mean(0)] for m in NEW}
        res[ds] = r
    return res


def criteria(dev, sw):
    ind = lambda bb, m: np.array([float(dev[bb][g][m][x]) * 100 for g, x in E11.INDICATORS])
    swc = lambda bb, m: np.concatenate([np.array(sw[bb][ds][m]) for ds in S.DATASETS])
    out = {}
    for v in ['v12a', 'v12b', 'v12c']:
        c = {}
        for bb in BACKBONES:
            d = ind(bb, v) - ind(bb, 'v11')
            c[f'a_{bb}'] = dict(mean=round(float(d.mean()), 2), worst=round(float(d.min()), 2), ok=bool(d.mean() >= -0.5 and d.min() >= -1.5))
            ds_ = swc(bb, v) - swc(bb, 'v11')
            c[f'c_{bb}'] = dict(worst=round(float(ds_.min()), 2), ok=bool(ds_.min() >= -2))
            dm_sw = float(swc(bb, v).mean() - swc(bb, 'ms_seed').mean()); dm_dev = float(ind(bb, v).mean() - ind(bb, 'ms_seed').mean())
            c[f'd_{bb}'] = dict(sweep=round(dm_sw, 2), dev=round(dm_dev, 2), ok=bool(dm_sw >= -1 and dm_dev >= -1))
            fw = dev[bb]['forwards_dev_mean'][v]; c[f'e_{bb}'] = dict(forwards=fw, ok=bool(fw <= 8))
            fa = {g: (round(dev[bb][g][v]['closed_fa'] * 100, 2), round(dev[bb][g]['v11']['closed_fa'] * 100, 2)) for g in dev[bb] if g.startswith('closed_') or g == 'popeye'}
            c[f'f_{bb}'] = fa
        ex = sw['ritnet']['excuse']; ix = [ex['conds'].index(f'fov{x}') for x in ('1.0', '1.4', '2.0')]
        gain = float(np.mean([ex[v][i] - ex['v11'][i] for i in ix])); c['b'] = dict(gain=round(gain, 2), ok=bool(gain >= 10))
        c['all_ok'] = bool(c['b']['ok'] and all(c[f'{x}_{bb}']['ok'] for x in 'acde' for bb in BACKBONES))
        c['sweep_mean_24'] = round(float(np.mean([swc(bb, v).mean() for bb in BACKBONES])), 3)
        c['forwards_mean'] = round(float(np.mean([dev[bb]['forwards_dev_mean'][v] for bb in BACKBONES])), 3)
        out[v] = c
    ok = [v for v in out if out[v]['all_ok']]
    if ok:
        best = max(ok, key=lambda v: out[v]['sweep_mean_24']); close = [v for v in ok if out[best]['sweep_mean_24'] - out[v]['sweep_mean_24'] < 0.5]
        sel = min(close, key=lambda v: out[v]['forwards_mean'])
    else:
        sel = None
    return out, sel


if __name__ == '__main__':
    dev = {bb: score(bb) for bb in BACKBONES}; sw = {bb: sweep_scores(bb) for bb in BACKBONES}
    crit, sel = criteria(dev, sw)
    res = dict(note='v1.2 development scoring (protocol research/v12_dev_20261124/v12_开发协议.md); v11 = frozen v11b outputs.', dev=dev, sweep=sw, criteria=crit, selected=sel)
    common.dump(R.OUT / 'results_v12.json', res)
    print(json.dumps(dict(criteria=crit, selected=sel), indent=1, ensure_ascii=False, default=float))
    for bb in BACKBONES:
        for ds, x in sw[bb].items():
            print('==', bb, ds, x['conds'])
            for n in ['v11'] + NEW: print('  ', n.ljust(8), x[n], x['forwards'].get(n, ''))
        print('== dev indicators', bb, [f'{g}:{m}' for g, m in E11.INDICATORS])
        for n in ['v11'] + NEW: print('  ', n.ljust(8), [round(float(dev[bb][g][n][m]) * 100, 1) for g, m in E11.INDICATORS])
