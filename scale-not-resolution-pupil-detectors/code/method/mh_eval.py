"""Phase-1 evaluation of frozen MH-Canon v1.0 predictions (labels read only here).
Metrics and macro-averaging identical to Phase 0 (phase0_eval)."""
import common
import json, sys
from pathlib import Path
import numpy as np
import phase0_eval as E
import mh_run as MR

HIST = ['excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens', 'mrl']
NIR5 = E.NIR5


def methods(z):
    c3 = z['centre3']; conf3 = z['conf3']; pv3 = z['pv3']
    sc = np.where(pv3, np.nan_to_num(conf3, nan=-1.), -1.); sc = np.where(np.isfinite(c3).all(2), sc, -np.inf)
    two = 1 + np.argmax(sc[:, 1:], 1); c2 = np.take_along_axis(c3, two[:, None, None].repeat(2, 2), 1)[:, 0]
    h1 = np.where(z['pv_h1'][:, None], z['centre_h1'], np.nan)
    return {'H0': (z['found_h0'], c3[:, 0]), 'H1': (z['found_h1'], h1), 'A_only': (z['found_h1'], c3[:, 1]), 'B_only': (z['found_h0'], c3[:, 2]),
            'MH_2way': (z['found'], c2), 'MH': (z['found'], z['centre']), 'MH_pupil': (z['found_pupil'], z['centre'])}


def err(f, c, g):
    e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9; return e


def score(folder, model, mrl_stride=1):
    def L(ds):
        z = dict(np.load(folder / model / f'{ds}.npz'))
        if ds == 'mrl' and mrl_stride > 1:
            idx = z['idx'] if 'idx' in z else np.arange(len(z['found']))
            keep = idx % mrl_stride == 0
            z = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(idx) else v) for k, v in z.items()}
            z['idx'] = idx[keep]
        return z
    out = {}
    z = L('openeds'); ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers']; valid = ref['pupil_area'] > 0
    out['openeds'] = {k: dict(c2=(err(f, c, g)[valid] <= 2).mean(), c5=(err(f, c, g)[valid] <= 5).mean(), missing=(~f[valid]).mean()) for k, (f, c) in methods(z).items()}
    out['openeds']['pick'] = np.bincount(z['pick'], minlength=3) / len(z['pick'])
    z = L('neepu_halves'); rows = E.neepu_rows(); g = np.array([r['center'] for r in rows]); people = np.array([r['person'] for r in rows]); allv = np.ones(len(rows), bool)
    out['neepu'] = {k: dict(c2=E.macro(err(f, c, g) <= 2, people, allv), c5=E.macro(err(f, c, g) <= 5, people, allv), missing=E.macro(~f, people, allv)) for k, (f, c) in methods(z).items()}
    for ds in HIST:
        z = L(ds); ref, sub, sensor = E.R.V.cohort(ds)
        idx = z['idx'] if 'idx' in z else np.arange(len(sub))
        ref = {k: v[idx] for k, v in ref.items()} if isinstance(ref, dict) else {k: ref[k][idx] for k in ref.files}
        sub = sub[idx]; sensor = sensor[idx] if sensor is not None else None
        for k, (f, c) in methods(z).items():
            cc = E.to_canonical(np.where(f[:, None], c, np.nan), z['shapes']); e = np.linalg.norm(cc - ref['centers'], axis=1); e[~np.isfinite(e)] = 1e9; ne = e / ref['native_scale']
            for u in (E.P.P.M.SENSORS if ds == 'mrl' else [ds]):
                ix = ((sensor == u) if ds == 'mrl' else np.ones(len(sub), bool)) & ref['valid']; key = 'mrl' + u if ds == 'mrl' else ds
                out.setdefault(key, {})[k] = dict(c5=E.macro(e <= 5, sub, ix), native_c2=E.macro(ne <= 2, sub, ix), missing=E.macro(~f, sub, ix))
    out['nir5'] = {k: {m: float(np.mean([out[d][k][m] for d in NIR5])) for m in ['c5', 'native_c2', 'missing']} for k in out['excuse']}
    z = L('popeye'); cl = E.popeye_classes()
    out['popeye'] = {k: dict(closed_fa=f[cl == 'closed'].mean(), open_missing=(~f[cl == 'correct']).mean()) for k, (f, c) in methods(z).items()}
    z = L('closed'); sen, sub = E.closed_meta()
    for k, (f, c) in methods(z).items():
        for s in np.unique(sen):
            out.setdefault('closed_mrl' + s, {})[k] = dict(closed_fa=float(np.mean([f[(sen == s) & (sub == p)].mean() for p in np.unique(sub[sen == s])])))
    lat = {}
    for ds in ['openeds', 'excuse', 'mrl', 'neepu_halves']:
        z = L(ds); lat[ds] = dict(sec_per_img=float(z['seconds']) / len(z['found']), forwards=float(z['forwards'].mean()))
    out['throughput_shared_gpu'] = lat
    return jsonable(out)


def jsonable(v):
    if isinstance(v, dict): return {k: jsonable(x) for k, x in v.items()}
    if isinstance(v, np.ndarray): return [float(x) for x in v]
    if isinstance(v, (np.floating, np.bool_)): return float(v)
    return v


def avg(ds):
    keys = [k for k in ds[0] if all(k in d for d in ds)]
    out = {}
    for k in keys:
        if isinstance(ds[0][k], dict): out[k] = avg([d[k] for d in ds])
        elif isinstance(ds[0][k], list): out[k] = np.mean([d[k] for d in ds], 0).tolist()
        else: out[k] = dict(mean=float(np.mean([d[k] for d in ds])), min=float(np.min([d[k] for d in ds])), max=float(np.max([d[k] for d in ds])))
    return out


def run(folder, groups, dest, mrl_stride=1):
    per = {m: score(folder, m, mrl_stride) for ms in groups.values() for m in ms if (folder / m / 'closed.npz').exists() and (folder / m / 'mrl.npz').exists()}
    res = dict(per_model=per, groups={g: avg([per[m] for m in ms]) for g, ms in groups.items() if all(m in per for m in ms)})
    common.dump(dest, res); return res


def brief(res, keys=('openeds', 'neepu', 'nir5', 'itmo', 'mrl01', 'popeye', 'closed_mrl01'), meths=('H0', 'H1', 'MH', 'MH_pupil')):
    for g, r in res['groups'].items():
        print('==', g)
        for k in keys:
            if k not in r: continue
            row = {}
            for m in meths:
                if m not in r[k]: continue
                row[m] = {q: (round(v['mean'] * 100, 2) if isinstance(v, dict) else v) for q, v in r[k][m].items()}
            print(' ', k, json.dumps(row))


if __name__ == '__main__':
    groups = {'original': ['original'], 'half_s0': ['half_s0'], 'replay3': ['replay_s0', 'replay_s1', 'replay_s2'], 'replay_s0': ['replay_s0']}
    res = run(MR.OUT1 / 'mh', groups, MR.OUT1 / 'mh_results.json'); brief(res)
