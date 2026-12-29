"""Score MH-Canon v1.1-dev against v1.0 on development data (labels read only here).

Criteria are those of research/v11_dev_20261111/v11_开发协议.md. The '7 development indicators' of criterion (a) are
fixed HERE, before any v1.1 output was scored (2026-11-11):
    OpenEDS C5 | neepu C2 (person-macro) | NIR5 C5 (mean of ExCuSe, ElSe, MEYE, ITMO, PupilNet) | MEYELens C5 |
    MRL01 / MRL02 / MRL03 native C2
MRL is strided by 3 for both versions (v11_run.MRL_STRIDE). v1.0 files: Phase-1 mh/<model> (3DeepVOG), mh_ritnet/ritnet.
  python v11_eval.py [--variant v11]
"""
import common
import json, argparse
import numpy as np
import phase0_eval as E
import scale_sweep as S
import mh_run as MR

V11 = common.ROOT / 'research' / 'v11_dev_20261111'
HIST = ['excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens', 'mrl']
INDICATORS = [('openeds', 'c5'), ('neepu', 'c2'), ('nir5', 'c5'), ('meyelens', 'c5'), ('mrl01', 'native_c2'), ('mrl02', 'native_c2'), ('mrl03', 'native_c2')]


def v10_path(backbone, ds):
    return (MR.OUT1 / 'mh_ritnet' / 'ritnet' / f'{ds}.npz') if backbone == 'ritnet' else (MR.OUT1 / 'mh' / backbone / f'{ds}.npz')


def load(path, stride_mrl):
    z = dict(np.load(path)); n = len(z['found'])
    idx = z['idx'] if 'idx' in z else np.arange(n)
    if stride_mrl:
        keep = idx % 3 == 0
        if not keep.all(): z = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v) for k, v in z.items()}; idx = idx[keep]
    z['idx'] = idx; return z


def methods(z, version):
    if version == 'v10':
        return {'H0': (z['found_h0'], z['centre3'][:, 0]), 'v10': (z['found'], z['centre'])}
    return {'v11': (z['found'], z['centre']), 'v11_any': (z['found_any'], z['centre'])}


def err(f, c, g):
    e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9; return e


def score(backbone, version, variant='v11'):
    P = (lambda ds: v10_path(backbone, ds)) if version == 'v10' else (lambda ds: V11 / 'dev' / variant / backbone / f'{ds}.npz')
    out = {}
    z = load(P('openeds'), False); ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers'][z['idx']]; valid = (ref['pupil_area'] > 0)[z['idx']]
    out['openeds'] = {k: dict(c2=(err(f, c, g)[valid] <= 2).mean(), c5=(err(f, c, g)[valid] <= 5).mean(), missing=(~f[valid]).mean()) for k, (f, c) in methods(z, version).items()}
    z = load(P('neepu_halves'), False); rows = E.neepu_rows(); g = np.array([r['center'] for r in rows])[z['idx']]; people = np.array([r['person'] for r in rows])[z['idx']]; allv = np.ones(len(g), bool)
    out['neepu'] = {k: dict(c2=E.macro(err(f, c, g) <= 2, people, allv), c5=E.macro(err(f, c, g) <= 5, people, allv), missing=E.macro(~f, people, allv)) for k, (f, c) in methods(z, version).items()}
    for ds in HIST:
        z = load(P(ds), ds == 'mrl'); ref, sub, sensor = E.R.V.cohort(ds); idx = z['idx']
        ref = {k: v[idx] for k, v in ref.items()} if isinstance(ref, dict) else {k: ref[k][idx] for k in ref.files}
        sub = sub[idx]; sensor = sensor[idx] if sensor is not None else None
        for k, (f, c) in methods(z, version).items():
            cc = E.to_canonical(np.where(f[:, None], c, np.nan), z['shapes']); e = np.linalg.norm(cc - ref['centers'], axis=1); e[~np.isfinite(e)] = 1e9; ne = e / ref['native_scale']
            for u in (E.P.P.M.SENSORS if ds == 'mrl' else [ds]):
                ix = ((sensor == u) if ds == 'mrl' else np.ones(len(sub), bool)) & ref['valid']; key = 'mrl' + u if ds == 'mrl' else ds
                out.setdefault(key, {})[k] = dict(c5=E.macro(e <= 5, sub, ix), native_c2=E.macro(ne <= 2, sub, ix), missing=E.macro(~f, sub, ix))
    out['nir5'] = {k: {m: float(np.mean([out[d][k][m] for d in E.NIR5])) for m in ['c5', 'native_c2', 'missing']} for k in out['excuse']}
    z = load(P('popeye'), False); cl = E.popeye_classes()[z['idx']]
    out['popeye'] = {k: dict(closed_fa=f[cl == 'closed'].mean(), open_missing=(~f[cl == 'correct']).mean()) for k, (f, c) in methods(z, version).items()}
    z = load(P('closed'), False); sen, sub = E.closed_meta(); sen = sen[z['idx']]; sub = sub[z['idx']]
    for k, (f, c) in methods(z, version).items():
        for s in np.unique(sen):
            out.setdefault('closed_mrl' + s, {})[k] = dict(closed_fa=float(np.mean([f[(sen == s) & (sub == p)].mean() for p in np.unique(sub[sen == s])])))
    fw = {}
    for ds in ['openeds', 'excuse', 'mrl', 'neepu_halves']:
        z = load(P(ds), ds == 'mrl'); fw[ds] = dict(forwards=float(np.mean(z['forwards'])), sec_per_img=float(z['seconds']) / len(z['found']))
    out['cost'] = fw
    return out


def sweep_score(backbone, variant='v11'):
    res = {}
    for ds in S.DATASETS:
        po = (S.OUT / 'ritnet' / f'{ds}.npz') if backbone == 'ritnet' else (S.OUT / backbone / f'{ds}.npz'); pn = V11 / 'sweep' / variant / backbone / f'{ds}.npz'
        if not (po.exists() and pn.exists()): continue
        zo = dict(np.load(po)); zn = dict(np.load(pn)); assert (zo['idx'] == zn['idx']).all() and np.allclose(zo['gt'], zn['gt'])
        conds = [str(c) for c in zn['conds']]; k = np.array([float(c[3:]) for c in conds])
        M = {'H0': (zo['found_h0'], zo['centre3'][..., 0, :]), 'H1': (zo['found_h1'], np.where(zo['pv_h1'][..., None], zo['centre_h1'], np.nan)),
             'v10': (zo['found'], zo['centre']), 'v11': (zn['found'], zn['centre']), 'v11_any': (zn['found_any'], zn['centre'])}
        r = dict(conds=conds)
        for name, (f, c) in M.items():
            e = np.linalg.norm(np.where(f[..., None], c, np.nan) - zn['gt'], axis=-1); e[~np.isfinite(e)] = 1e9; eo = e / k[None]
            r[name] = dict(c5=[round(float(x) * 100, 2) for x in (eo <= 5).mean(0)], det=[round(float(x) * 100, 2) for x in f.mean(0)])
        r['v11_forwards'] = [round(float(x), 2) for x in zn['forwards'].mean(0)]
        res[ds] = r
    return res


def criteria(dev, sw):
    def ind(res, ver):
        return {f'{g}:{m}': float(res[g][ver][m]) * 100 for g, m in INDICATORS}
    out = {}
    for bb in dev:
        a10 = ind(dev[bb]['v10'], 'v10'); a11 = ind(dev[bb]['v11'], 'v11'); d = {k: round(a11[k] - a10[k], 2) for k in a10}
        out[bb] = dict(delta_pp=d, mean_delta=round(float(np.mean(list(d.values()))), 2), worst=round(min(d.values()), 2),
                       a_pass=bool(np.mean(list(d.values())) >= -0.5 and min(d.values()) >= -1.5))
    for bb, r in sw.items():
        for ds, x in r.items():
            i35 = x['conds'].index('fov0.35'); i2 = x['conds'].index('fov2.0')
            out.setdefault(bb, {})[f'sweep_{ds}'] = dict(f035=dict(v10=x['v10']['c5'][i35], v11=x['v11']['c5'][i35], v11_any=x['v11_any']['c5'][i35]),
                                                         f20=dict(v10=x['v10']['c5'][i2], v11=x['v11']['c5'][i2], v11_any=x['v11_any']['c5'][i2]))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--variant', default='v11'); ap.add_argument('--backbones', nargs='*', default=['original', 'replay_s0', 'ritnet']); a = ap.parse_args()
    dev = {}; sw = {}
    for bb in a.backbones:
        if all((V11 / 'dev' / a.variant / bb / f'{ds}.npz').exists() for ds in ['openeds', 'neepu_halves', 'popeye', 'closed'] + HIST):
            dev[bb] = dict(v10=score(bb, 'v10'), v11=score(bb, 'v11', a.variant))
        sw[bb] = sweep_score(bb, a.variant)
    res = dict(dev=dev, sweep=sw, criteria=criteria(dev, sw))
    common.dump(V11 / f'results_{a.variant}.json', res)
    print(json.dumps(res['criteria'], indent=1, default=float))
    for bb, r in sw.items():
        for ds, x in r.items():
            print('==', bb, ds, x['conds'])
            for n in ['H0', 'H1', 'v10', 'v11', 'v11_any']: print('  ', n, x[n]['c5'])
            print('   v11 forwards', x['v11_forwards'])
