"""Score the classical baselines (labels read only here); rules fixed in pure_baseline/pure_protocol.json.

The scorer is a line-for-line generalisation of mh_eval.score (same phase0_eval helpers, same macro-averaging).
Before any baseline is scored it must reproduce mh_results.json for model 'original' (|diff| <= 1e-12).
"""
import common
import json
import numpy as np
import phase0_eval as E
import mh_eval as ME
import mh_run as MR
import pure_baseline as PB
import scale_sweep as SS

RULES = {'pure': ['any', 't066'], 'pure_wide': ['any', 't066'], 'else': ['any'], 'excuse': ['any']}
B1_GROUPS = [('openeds', 'c5'), ('neepu', 'c2'), ('nir5', 'c5'), ('meyelens', 'c5'), ('mrl01', 'native_c2'), ('mrl02', 'native_c2'), ('mrl03', 'native_c2')]


def score_generic(L, methods):
    """L(ds) -> arrays dict; methods(z) -> {name: (found[N], centre_native[N,2])}. Mirrors mh_eval.score."""
    err = ME.err; out = {}
    z = L('openeds'); ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers']; valid = ref['pupil_area'] > 0
    out['openeds'] = {k: dict(c2=(err(f, c, g)[valid] <= 2).mean(), c5=(err(f, c, g)[valid] <= 5).mean(), missing=(~f[valid]).mean()) for k, (f, c) in methods(z).items()}
    z = L('neepu_halves'); rows = E.neepu_rows(); g = np.array([r['center'] for r in rows]); people = np.array([r['person'] for r in rows]); allv = np.ones(len(rows), bool)
    out['neepu'] = {k: dict(c2=E.macro(err(f, c, g) <= 2, people, allv), c5=E.macro(err(f, c, g) <= 5, people, allv), missing=E.macro(~f, people, allv)) for k, (f, c) in methods(z).items()}
    for ds in ME.HIST:
        z = L(ds); ref, sub, sensor = E.R.V.cohort(ds)
        idx = z['idx'] if 'idx' in z else np.arange(len(sub))
        ref = {k: v[idx] for k, v in ref.items()} if isinstance(ref, dict) else {k: ref[k][idx] for k in ref.files}
        sub = sub[idx]; sensor = sensor[idx] if sensor is not None else None
        for k, (f, c) in methods(z).items():
            cc = E.to_canonical(np.where(f[:, None], c, np.nan), z['shapes']); e = np.linalg.norm(cc - ref['centers'], axis=1); e[~np.isfinite(e)] = 1e9; ne = e / ref['native_scale']
            for u in (E.P.P.M.SENSORS if ds == 'mrl' else [ds]):
                ix = ((sensor == u) if ds == 'mrl' else np.ones(len(sub), bool)) & ref['valid']; key = 'mrl' + u if ds == 'mrl' else ds
                out.setdefault(key, {})[k] = dict(c5=E.macro(e <= 5, sub, ix), native_c2=E.macro(ne <= 2, sub, ix), missing=E.macro(~f, sub, ix))
    out['nir5'] = {k: {m: float(np.mean([out[d][k][m] for d in ME.NIR5])) for m in ['c5', 'native_c2', 'missing']} for k in out['excuse']}
    z = L('popeye'); cl = E.popeye_classes()
    out['popeye'] = {k: dict(closed_fa=f[cl == 'closed'].mean(), open_missing=(~f[cl == 'correct']).mean()) for k, (f, c) in methods(z).items()}
    z = L('closed'); sen, sub = E.closed_meta()
    for k, (f, c) in methods(z).items():
        for s in np.unique(sen):
            out.setdefault('closed_mrl' + s, {})[k] = dict(closed_fa=float(np.mean([f[(sen == s) & (sub == p)].mean() for p in np.unique(sub[sen == s])])))
    return ME.jsonable(out)


def verify_scorer():
    folder = MR.OUT1 / 'mh'
    mine = score_generic(lambda ds: dict(np.load(folder / 'original' / f'{ds}.npz')), ME.methods)
    ref = json.loads((MR.OUT1 / 'mh_results.json').read_text(encoding='utf8'))['per_model']['original']
    diff = 0.0; n = 0
    for key, block in mine.items():
        for meth, vals in block.items():
            for q, v in vals.items():
                diff = max(diff, abs(v - ref[key][meth][q])); n += 1
    assert diff <= 1e-12, diff
    return dict(values_compared=n, max_abs_diff=diff)


def found_centre(z, cfg, rule, coord='fix'):
    c = z[f'{cfg}_centre'].astype(float); sz = z[f'{cfg}_size']; conf = z[f'{cfg}_conf']; s = z[f'{cfg}_s']; sh = z['shapes']
    raw_ok = (sz > 0).all(-1) & (c > 0).all(-1)
    if coord == 'fix': c = c + (.5 / s - .5)[..., None]
    H, W = sh[..., 0], sh[..., 1]
    ins = np.isfinite(c).all(-1) & (c[..., 0] >= -.5) & (c[..., 0] <= W - .5) & (c[..., 1] >= -.5) & (c[..., 1] <= H - .5)
    f = raw_ok & ins
    if rule == 't066': f = f & (conf > .66)
    return f, np.where(f[..., None], c, np.nan)


def baseline_methods(coord):
    return lambda z: {f'{cfg}_{r}': found_centre(z, cfg, r, coord) for cfg, rules in RULES.items() for r in rules}


def latency():
    out = {}
    for ds in ['openeds', 'excuse', 'neepu_halves', 'mrl']:
        z = np.load(PB.OUT / 'pred' / f'{ds}.npz'); out[ds] = {cfg: dict(ms_median=float(np.median(z[f'{cfg}_ms'])), ms_mean=float(np.mean(z[f'{cfg}_ms']))) for cfg in PB.CONFIGS}
    return out


def sweep_score(ds):
    z = dict(np.load(PB.OUT / 'sweep' / f'{ds}.npz')); conds = [str(c) for c in z['conds']]
    k = np.array([float(c[3:]) for c in conds]); _, _, D = SS.gt_native(ds); D = D[z['idx']]
    out = dict(conds=conds)
    for cfg, rules in RULES.items():
        for r in rules:
            f, c = found_centre(z, cfg, r)
            e = np.linalg.norm(c - z['gt'], axis=-1); e[~np.isfinite(e)] = 1e9; eo = e / k[None]
            res = dict(det=f.mean(0), c5=(eo <= 5).mean(0), c2=(eo <= 2).mean(0))
            if np.isfinite(D).all(): res['rel10'] = (eo <= .1 * D[:, None]).mean(0)
            out[f'{cfg}_{r}'] = {q: [round(float(x) * 100, 2) for x in v] for q, v in res.items()}
    return out


def sweep_tests(r):
    i = {n: r['conds'].index(n) for n in r['conds']}; P = r['pure_any']['c5']; Wd = r['pure_wide_any']['c5']
    drop = P[i['fov1.0']] - P[i['fov0.5']]; res_gap = P[i['fov1.0']] - P[i['res0.5']]; dwide = Wd[i['fov1.0']] - Wd[i['fov0.5']]
    return dict(pure_drop_fov1_to_fov05=round(drop, 2), pure_res05_gap=round(res_gap, 2), B3=bool(drop >= 20 and abs(res_gap) <= 10),
                pure_wide_drop=round(dwide, 2), B4=(bool(dwide < .5 * drop) if drop > 0 else None))


def compare(base):
    mh = json.loads((MR.OUT1 / 'mh_results.json').read_text(encoding='utf8'))['groups']; ab = json.loads((MR.OUT1 / 'ablation_h0flag.json').read_text(encoding='utf8'))
    rows = {}
    for key, met in B1_GROUPS + [('itmo', 'c5')]:
        rows[f'{key}:{met}'] = dict(MH_original=mh['original'][key]['MH'][met]['mean'], MH_H0flag_original=(ab['original'][key]['MH_centre_H0flag'][met] if key in ab.get('original', {}) else None),
                                    MH_replay3=mh['replay3'][key]['MH'][met]['mean'], H0_original=mh['original'][key]['H0'][met]['mean'],
                                    **{m: base[key][m][met] for m in base[key]})
    for key in ['popeye', 'closed_mrl01', 'closed_mrl02', 'closed_mrl03']:
        rows[f'{key}:closed_fa'] = dict(MH_original=mh['original'][key]['MH']['closed_fa']['mean'], MH_H0flag_original=(ab['original'][key]['MH_centre_H0flag']['closed_fa'] if key in ab.get('original', {}) else None),
                                        MH_replay3=mh['replay3'][key]['MH']['closed_fa']['mean'], H0_original=mh['original'][key]['H0']['closed_fa']['mean'],
                                        **{m: base[key][m]['closed_fa'] for m in base[key]})
    wins = {}
    for key, met in B1_GROUPS:
        r = rows[f'{key}:{met}']; wins[key] = bool(r['MH_original'] >= r['pure_any'] and r['MH_original'] >= r['pure_t066'])
    return rows, dict(groups=wins, n_win=sum(wins.values()), B1=sum(wins.values()) >= 5)


if __name__ == '__main__':
    ver = verify_scorer(); print('scorer verified', ver)
    L = lambda ds: dict(np.load(PB.OUT / 'pred' / f'{ds}.npz'))
    res = {coord: score_generic(L, baseline_methods(coord)) for coord in ['fix', 'raw']}
    rows, b1 = compare(res['fix'])
    sw = {}
    for ds in SS.DATASETS:
        r = sweep_score(ds); r['tests'] = sweep_tests(r); sw[ds] = r
    out = dict(scorer_verification=ver, primary_coordinates='fix', results=res, comparison=rows, B1=b1, sweep=sw, latency_ms=latency(),
               note='Development data only. MH rows copied from mh_results.json / ablation_h0flag.json (not re-run).')
    common.dump(PB.OUT / 'pure_results.json', out)
    for k, v in rows.items(): print(k, {m: (round(x * 100, 2) if isinstance(x, float) else x) for m, x in v.items()})
    print('B1', b1)
    for ds, r in sw.items():
        print('== sweep', ds, r['conds'])
        for m in ['pure_any', 'pure_t066', 'pure_wide_any', 'else_any', 'excuse_any']: print('  ', m, 'C5', r[m]['c5'], 'det', r[m]['det'])
        print('   tests', r['tests'])
    print('latency', json.dumps(out['latency_ms']))
