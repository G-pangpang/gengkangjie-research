"""Phase-0 evaluation: E0.1 geometry table, E0.2 scale, E0.3 ESC feasibility, E0.4 decomposition.

Predictions are produced label-free by phase0_predict.py.  Labels are read here
only for scoring.  All datasets are development data (observed before).
"""
import common
import json, sys
import numpy as np
from sklearn.metrics import roc_auc_score
import p1_confirmation_predict as C
R = C.R; P = C.P; D = C.D; L = C.L
OUT = common.OUT; PRED = OUT / 'preds'
CONF = common.ROOT / 'research/p1_confirmation_20261103'
NEEPU = common.ROOT / 'research/p1_device_fair_20261104/neepu/halves'
HIST = list(D.F.DATASETS) + ['mrl']
NIR5 = ['excuse', 'else', 'meye', 'itmo', 'pupilnet']
MODELS = ['original', 'half_s0', 'replay_s0', 'replay_s1', 'replay_s2']
GROUPS = {'original': ['original'], 'half': ['half_s0'], 'replay': ['replay_s0', 'replay_s1', 'replay_s2'], 'replay_s0': ['replay_s0']}
ESC_MODELS = ['original', 'replay_s0']
V = {n: i for i, n in enumerate(['g0', 'g0w', 'g1', 'g2', 'sx+', 'sx-', 'sy+', 'sy-', 'zin', 'zout', 'flip'])}
ESC = [4, 5, 6, 7, 8, 9, 10]


def load(model, ds):
    return dict(np.load(PRED / model / f'{ds}.npz'))


def to_canonical(xy, shapes):
    """Native -> canonical 640x480 frame used by the frozen historical references."""
    h, w = shapes[:, 0].astype(float), shapes[:, 1].astype(float)
    sq = h == w
    sc = np.where(sq, 480 / w, 640 / w); offx = np.where(sq, 80., 0.)
    out = (xy + .5) * sc[:, None] - .5; out[:, 0] += offx
    return out


def inside(xy, shapes):
    return np.isfinite(xy).all(1) & (xy[:, 0] >= -.5) & (xy[:, 1] >= -.5) & (xy[:, 0] <= shapes[:, 1] - .5) & (xy[:, 1] <= shapes[:, 0] - .5)


def methods(z):
    """Return {method: (found, centre_native)} built from saved variants.
    Detection flag of geometry-refined methods is the pass-1 flag of the same geometry."""
    f, pv, e, sh = z['found'], z['pupilvalid'], z['ellipse'], z['shapes']
    out = {}
    for name in ['g0', 'g0w', 'g1']:
        i = V[name]; out[name] = (f[:, i], e[:, i, :2])
    g2ok = pv[:, 3] & inside(e[:, 3, :2], sh)
    out['g2'] = (f[:, 2], np.where(g2ok[:, None], e[:, 3, :2], e[:, 2, :2]))
    if not z['ran'][:, ESC].any():
        return out
    # plain TTA average over g2 + ESC views (pupil-valid views only): the "averaging" control
    idx = [3] + ESC
    cs = np.where(pv[:, idx, None], e[:, idx, :2], np.nan)
    with np.errstate(all='ignore'):
        med = np.nanmedian(cs, axis=1)
    ok = np.isfinite(med).all(1) & inside(med, sh)
    out['g2_tta'] = (f[:, 2], np.where(ok[:, None], med, out['g2'][1]))
    return out


def esc_features(z):
    """Label-free self-consistency features per image (NaN where pass-1 produced nothing)."""
    pv, e = z['pupilvalid'], z['ellipse']
    d = np.nanmax(e[:, 3, 2:4], axis=1); d = np.where(np.isfinite(d) & (d > 0), d, np.nanmax(e[:, 2, 2:4], axis=1))
    base = np.where(np.isfinite(e[:, 3, :2]).all(1)[:, None], e[:, 3, :2], e[:, 2, :2])
    cs = np.where(pv[:, ESC, None], e[:, ESC, :2], np.nan)
    dist = np.linalg.norm(cs - base[:, None, :], axis=2) / d[:, None]
    diam = np.where(pv[:, ESC], np.nanmax(e[:, ESC, 2:4], axis=2), np.nan)
    with np.errstate(all='ignore'):
        frac = pv[:, ESC].mean(1)
        disp = np.nanmedian(dist, axis=1)
        dmax = np.nanmax(dist, axis=1)
        dcv = np.nanstd(diam, axis=1) / np.nanmean(diam, axis=1)
        cyc = np.linalg.norm(e[:, 3, :2] - e[:, 2, :2], axis=1) / d
    first = pv[:, 2]
    disp = np.where(frac > 0, disp, 1.0); dmax = np.where(frac > 0, dmax, 1.0); dcv = np.where(np.isfinite(dcv), dcv, 1.0)
    # one pre-specified combined score (higher = more reliable); no fitting on target labels
    score = frac - np.clip(disp, 0, 1) - np.clip(dcv, 0, 1)
    # baseline: the frozen detector's own pupil confidence (pass-1 letterbox view and g2 view)
    conf1 = np.nan_to_num(z['conf'][:, 2], nan=-1.); conf2 = np.nan_to_num(z['conf'][:, 3], nan=-1.)
    return dict(first=first, frac=frac, disp=disp, dmax=dmax, dcv=dcv, cyc=cyc, score=np.where(first, score, -np.inf), d=d, conf1=conf1, conf2=conf2)


def esc_mask(ds, n):
    """ESC views exist for all frames except the MRL open set (fixed every-3rd-index subset)."""
    return (np.arange(n) % 3 == 0) if ds == 'mrl' else np.ones(n, bool)


def macro(vals, groups, valid):
    gs = np.unique(groups[valid])
    return float(np.mean([vals[valid & (groups == g)].mean() for g in gs]))


def hist_scores(ds, model):
    z = load(model, ds); ref, sub, sensor = R.V.cohort(ds); res = {}
    units = P.P.M.SENSORS if ds == 'mrl' else [ds]
    for name, (f, c) in methods(z).items():
        cc = to_canonical(np.where(f[:, None], c, np.nan), z['shapes'])
        err = np.linalg.norm(cc - ref['centers'], axis=1); err[~np.isfinite(err)] = 1e9
        nerr = err / ref['native_scale']
        for u in units:
            ix = (sensor == u) if ds == 'mrl' else np.ones(len(sub), bool)
            key = 'mrl' + u if ds == 'mrl' else ds; val = ref['valid'] & ix
            res.setdefault(key, {})[name] = dict(c5=macro(err <= 5, sub, val), native_c2=macro(nerr <= 2, sub, val), native_c5=macro(nerr <= 5, sub, val),
                                                 missing=macro(~f, sub, val), n=int(val.sum()))
    return res


def openeds_scores(model):
    z = load(model, 'openeds'); ref = np.load(CONF / 'openeds/references.npz'); g = ref['centers']; valid = ref['pupil_area'] > 0
    D_gt = 2 * np.sqrt(ref['pupil_area'] / np.pi); res = {}
    for name, (f, c) in methods(z).items():
        e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9
        res[name] = dict(native_c2=float((e[valid] <= 2).mean()), native_c5=float((e[valid] <= 5).mean()), missing=float((~f[valid]).mean()),
                         n10=float((e[valid] <= .1 * D_gt[valid]).mean()), n25=float((e[valid] <= .25 * D_gt[valid]).mean()))
    return res


def neepu_rows():
    return json.loads((NEEPU / 'inputs.json').read_text(encoding='utf8'))['records']


def neepu_scores(model):
    z = load(model, 'neepu_halves'); rows = neepu_rows(); g = np.array([r['center'] for r in rows]); rad = np.array([r['radius'] for r in rows])
    people = np.array([r['person'] for r in rows]); allv = np.ones(len(rows), bool); res = {}
    for name, (f, c) in methods(z).items():
        e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9
        res[name] = dict(native_c2=macro(e <= 2, people, allv), native_c5=macro(e <= 5, people, allv), missing=macro(~f, people, allv),
                         n10=macro(e <= .2 * rad, people, allv), n25=macro(e <= .5 * rad, people, allv))
    return res


def popeye_classes():
    return np.array([r['label'] for r in json.loads((CONF / 'popeye/inputs.json').read_text(encoding='utf8'))['records']])


def closed_meta():
    rows = D.E.js(L.S.OUT / 'closed_inputs.json')
    return np.array([r['sensor'] for r in rows]), np.array([r['subject'] for r in rows])


def state_scores(model):
    out = {}
    z = load(model, 'popeye'); cl = popeye_classes()
    for name, i in [('g0', 0), ('g1', 2)]:
        f = z['found'][:, i]
        out.setdefault('popeye', {})[name] = dict(closed_fa=float(f[cl == 'closed'].mean()), correct_missing=float((~f[cl == 'correct']).mean()))
    z = load(model, 'closed'); sen, sub = closed_meta()
    for name, i in [('g0', 0), ('g1', 2)]:
        f = z['found'][:, i]
        for s in np.unique(sen):
            out.setdefault('closed_mrl' + s, {})[name] = dict(closed_fa=float(np.mean([f[(sen == s) & (sub == p)].mean() for p in np.unique(sub[sen == s])])))
    return out


def avg(dicts):
    keys = [k for k in dicts[0] if all(k in d for d in dicts)]
    return {k: (avg([d[k] for d in dicts]) if isinstance(dicts[0][k], dict) else float(np.mean([d[k] for d in dicts]))) for k in keys}


def e01():
    table = {}
    for grp, ms in GROUPS.items():
        per = []
        for m in ms:
            r = {}
            for ds in HIST: r.update(hist_scores(ds, m))
            r['openeds'] = openeds_scores(m); r['neepu_halves'] = neepu_scores(m); r.update(state_scores(m))
            per.append(r)
        table[grp] = avg(per)
        for meth in [m for m in ['g0', 'g0w', 'g1', 'g2', 'g2_tta'] if m in table[grp]['excuse']]:
            table[grp].setdefault('nir5', {})[meth] ={k: float(np.mean([table[grp][d][meth][k] for d in NIR5])) for k in ['c5', 'native_c2', 'native_c5', 'missing']}
    return table


def auroc(pos_score, neg_score):
    y = np.r_[np.ones(len(pos_score)), np.zeros(len(neg_score))]; s = np.nan_to_num(np.r_[pos_score, neg_score], nan=-9, neginf=-9, posinf=9)
    return float(roc_auc_score(y, s)) if len(pos_score) and len(neg_score) else None


def e03(model):
    """ESC feasibility. (a) error detection among accepted open frames; (b) closed vs open among accepted frames."""
    res = {}
    feats = ['score', 'frac', 'disp', 'dcv', 'cyc', 'conf1', 'conf2']
    sign = dict(score=1, frac=1, disp=-1, dcv=-1, cyc=-1, conf1=1, conf2=1)   # oriented so that higher = more reliable

    def err_part(name, f, err, ok_thr, F):
        acc = f & F['first']
        bad = acc & (err > ok_thr); good = acc & (err <= ok_thr)
        res.setdefault(name, {})['err_auroc'] = {k: auroc(sign[k] * np.nan_to_num(F[k][good], nan=-9), sign[k] * np.nan_to_num(F[k][bad], nan=-9)) for k in feats}
        res[name]['bad_rate_accepted'] = float(bad.sum() / max(acc.sum(), 1)); res[name]['n_acc'] = int(acc.sum())
    # OpenEDS: bad = native error > 5 px on g2 centre
    z = load(model, 'openeds'); F = esc_features(z); ref = np.load(CONF / 'openeds/references.npz'); valid = ref['pupil_area'] > 0
    f, c = methods(z)['g2']; e = np.linalg.norm(c - ref['centers'], axis=1); e[~np.isfinite(e)] = 1e9
    sel = valid; err_part('openeds', f & sel, e, 5, F)
    # neepu: bad = error > 0.5 radius
    z = load(model, 'neepu_halves'); F = esc_features(z); rows = neepu_rows(); g = np.array([r['center'] for r in rows]); rad = np.array([r['radius'] for r in rows])
    f, c = methods(z)['g2']; e = np.linalg.norm(c - g, axis=1); e[~np.isfinite(e)] = 1e9
    err_part('neepu_halves', f, e / rad, .5, F)
    # historical (canonical 5px)
    for ds in ['excuse', 'else', 'pupilnet', 'itmo', 'mrl']:
        z = load(model, ds); F = esc_features(z); ref, sub, sensor = R.V.cohort(ds)
        f, c = methods(z)['g2']; cc = to_canonical(c, z['shapes']); e = np.linalg.norm(cc - ref['centers'], axis=1); e[~np.isfinite(e)] = 1e9
        err_part(ds, f & ref['valid'] & esc_mask(ds, len(f)), e, 5, F)
    # closed vs open (accepted by pass-1 letterbox flag)
    zo = load(model, 'mrl'); Fo = esc_features(zo); zc = load(model, 'closed'); Fc = esc_features(zc)
    ao = zo['found'][:, 2] & R.V.cohort('mrl')[0]['valid'] & esc_mask('mrl', len(zo['found'])); ac = zc['found'][:, 2]
    res['closed_vs_open_mrl'] = {k: auroc(sign[k] * np.nan_to_num(Fo[k][ao], nan=-9), sign[k] * np.nan_to_num(Fc[k][ac], nan=-9)) for k in feats}
    so, scl = Fo['score'][ao], Fc['score'][ac]
    thr = {q: float(np.quantile(so, q)) for q in [.01, .05, .10]}
    res['closed_reject_at_open_keep'] = {f'keep{int(round((1 - q) * 100))}': dict(threshold=t, closed_fa_removed=float((scl < t).mean()),
                                         closed_fa_after=float(((Fc['score'] >= t) & ac).mean()), closed_fa_before=float(ac.mean())) for q, t in thr.items()}
    zp = load(model, 'popeye'); Fp = esc_features(zp); cl = popeye_classes(); ap = zp['found'][:, 2]
    res['closed_vs_open_popeye'] = {k: auroc(sign[k] * np.nan_to_num(Fp[k][ap & (cl == 'correct')], nan=-9), sign[k] * np.nan_to_num(Fp[k][ap & (cl == 'closed')], nan=-9)) for k in feats}
    return res


def e03_transfer(model, keep=.95):
    """Threshold chosen on one device's OPEN accepted frames only (keep 95%), applied to another device.
    No closed-eye labels are used to set the threshold."""
    zo = load(model, 'mrl'); Fo = esc_features(zo); zc = load(model, 'closed'); Fc = esc_features(zc)
    zp = load(model, 'popeye'); Fp = esc_features(zp); cl = popeye_classes()
    sen, sub = closed_meta(); oref, osub, osen = R.V.cohort('mrl')
    mo = zo['found'][:, 2] & oref['valid'] & esc_mask('mrl', len(osen)); mc = zc['found'][:, 2]; po = zp['found'][:, 2] & (cl == 'correct'); pc = zp['found'][:, 2] & (cl == 'closed')
    t_m = float(np.quantile(Fo['score'][mo], 1 - keep)); t_p = float(np.quantile(Fp['score'][po], 1 - keep))
    out = dict(threshold_from_mrl_open=t_m, threshold_from_popeye_open=t_p)
    out['mrl_to_popeye'] = dict(open_missing_before=float(1 - po.sum() / (cl == 'correct').sum()), open_missing_after=float(1 - (po & (Fp['score'] >= t_m)).sum() / (cl == 'correct').sum()),
                                closed_fa_before=float(pc.sum() / (cl == 'closed').sum()), closed_fa_after=float((pc & (Fp['score'] >= t_m)).sum() / (cl == 'closed').sum()))
    res = {}
    for s in np.unique(sen):
        ix = (osen == s) & oref['valid'] & esc_mask('mrl', len(osen)); cx = sen == s
        res['mrl' + s] = dict(open_missing_before=float(1 - mo[ix].mean()), open_missing_after=float(1 - (mo & (Fo['score'] >= t_p))[ix].mean()),
                             closed_fa_before=float(mc[cx].mean()), closed_fa_after=float((mc & (Fc['score'] >= t_p))[cx].mean()))
    out['popeye_to_mrl'] = res
    return out


def e02():
    """Pupil pixel scale per dataset (label-free: original model, letterbox pass, major axis in view px) vs source."""
    src = json.loads((OUT / 'source_scale.json').read_text(encoding='utf8'))
    out = dict(source=src)
    for ds in HIST + ['openeds', 'neepu_halves', 'popeye', 'closed']:
        z = load('original', ds); pv = z['pupilvalid'][:, 2]; e = z['ellipse'][:, 2]; s1 = z['scale'][:, 2]
        maj_native = np.nanmax(e[pv, 2:4], axis=1); maj_view = maj_native * s1[pv]
        sh = z['shapes']
        out[ds] = dict(native_major_median=float(np.median(maj_native)), view_major_median_letterbox=float(np.median(maj_view)),
                       ratio_to_source=float(np.median(maj_view) / src['median']), g2_scale_median=float(np.nanmedian(z['scale'][:, 3])),
                       g2_zoom_triggered=float(np.mean(z['scale'][:, 3] > z['scale'][:, 2] * 1.0001)),
                       aspect=float(np.median(sh[:, 1] / sh[:, 0])), native_shape_median=[float(np.median(sh[:, 0])), float(np.median(sh[:, 1]))])
    return out


def error_vs_scale(model='replay_s0'):
    """Per-image native error of g1 vs view-pupil-scale ratio, binned (OpenEDS + neepu + historical canonical)."""
    rows = []
    for ds in ['excuse', 'else', 'pupilnet', 'itmo', 'meye', 'mrl']:
        z = load(model, ds); ref, sub, sensor = R.V.cohort(ds)
        for name in ['g1', 'g2']:
            f, c = methods(z)[name]; cc = to_canonical(np.where(f[:, None], c, np.nan), z['shapes']); e = np.linalg.norm(cc - ref['centers'], axis=1) / ref['native_scale']
            ratio = np.nanmax(z['ellipse'][:, 2, 2:4], axis=1) * z['scale'][:, 2] / json.loads((OUT / 'source_scale.json').read_text())['median']
            rows.append((ds, name, ratio[ref['valid']], e[ref['valid']]))
    bins = [0, .35, .5, .7, 1.0, 1.4, 2.0, 99]; out = {}
    for name in ['g1', 'g2']:
        r = np.concatenate([x[2] for x in rows if x[1] == name]); e = np.concatenate([x[3] for x in rows if x[1] == name])
        out[name] = [dict(lo=lo, hi=hi, n=int(((r >= lo) & (r < hi)).sum()), native_c2=float(np.mean(np.nan_to_num(e[(r >= lo) & (r < hi)], nan=1e9) <= 2)) if ((r >= lo) & (r < hi)).any() else None)
                     for lo, hi in zip(bins[:-1], bins[1:])]
    return out


def main():
    out = dict(E01=e01(), E02=e02(), E02_error_vs_scale=error_vs_scale(), E03={m: e03(m) for m in ESC_MODELS},
               E03_transfer={m: e03_transfer(m) for m in ESC_MODELS})
    common.dump(OUT / 'phase0_results.json', out)
    t = out['E01']
    print('== sanity (g0 vs archived): original openeds C5', t['original']['openeds']['g0']['native_c5'], 'replay openeds C5', t['replay']['openeds']['g0']['native_c5'],
          'replay nir5 C5', t['replay']['nir5']['g0']['c5'], 'original nir5 C5', t['original']['nir5']['g0']['c5'])
    for grp in GROUPS:
        print('==', grp)
        for key in ['nir5', 'mrl01', 'mrl02', 'mrl03', 'openeds', 'neepu_halves', 'meyelens']:
            print(' ', key, {m: {k: round(v * 100, 2) for k, v in t[grp][key][m].items() if k != 'n'} for m in t[grp][key]})
        for key in ['popeye', 'closed_mrl01', 'closed_mrl02', 'closed_mrl03']:
            print(' ', key, {m: {k: round(v * 100, 2) for k, v in t[grp][key][m].items()} for m in t[grp][key]})
    print('== E02', json.dumps(out['E02'], indent=0)[:3000])
    print('== E02 err-vs-scale', out['E02_error_vs_scale'])
    for m in ESC_MODELS:
        print('== E03', m, json.dumps(out['E03'][m]))
        print('== E03 transfer', m, json.dumps(out['E03_transfer'][m]))


if __name__ == '__main__':
    main()
