"""Multi-hypothesis canonical refinement: proposals A (letterbox pass-1) and B (legacy pass-1),
each refined by a pupil-scale crop; arbitration by ESC (multi-view consistency) or by the
frozen detector's own confidence on the refined view.  Scored offline (development data).
"""
import common
import json, sys
import numpy as np
import phase0_eval as E
PB = common.OUT / 'preds_b'
KSETS = {'K1_flip': [6], 'K2_shiftx': [0, 1], 'K4_shift': [0, 1, 2, 3], 'K7_all': [0, 1, 2, 3, 4, 5, 6]}   # offsets into [sx+,sx-,sy+,sy-,zin,zout,flip]


def esc(pv, ell, base, views):
    with np.errstate(all='ignore'):
        d = np.nanmax(ell[:, base, 2:4], axis=1)
        b = ell[:, base, :2]
        cs = np.where(pv[:, views, None], ell[:, views, :2], np.nan)
        dist = np.linalg.norm(cs - b[:, None, :], axis=2) / d[:, None]
        diam = np.where(pv[:, views], np.nanmax(ell[:, views, 2:4], axis=2), np.nan)
        frac = pv[:, views].mean(1); disp = np.nanmedian(dist, axis=1); dcv = np.nanstd(diam, axis=1) / np.nanmean(diam, axis=1)
    disp = np.where(np.isfinite(disp), disp, 1.); dcv = np.where(np.isfinite(dcv), dcv, 1.)
    s = frac - np.clip(disp, 0, 1) - np.clip(dcv, 0, 1)
    return np.where(pv[:, base], s, -np.inf)


def has(model, ds): return (PB / model / f'{ds}.npz').exists()


def subset(ds, n):
    return E.esc_mask(ds, n)


def select(model, ds, k='K7_all'):
    """Returns methods {name: (found, centre)}, and reliability scores {name: score} per image."""
    a = E.load(model, ds); b = dict(np.load(PB / model / f'{ds}.npz')); sh = a['shapes']
    off = KSETS[k]
    sA = esc(a['pupilvalid'], a['ellipse'], 3, [4 + o for o in off]); sB = esc(b['pupilvalid'], b['ellipse'], 0, [1 + o for o in off])
    cfA = np.where(a['pupilvalid'][:, 3], np.nan_to_num(a['conf'][:, 3], nan=-1.), -1.)
    cfB = np.where(b['pupilvalid'][:, 0], np.nan_to_num(b['conf'][:, 0], nan=-1.), -1.)
    cA = E.methods(a)['g2'][1]; fA = a['found'][:, 2]
    okB = b['pupilvalid'][:, 0] & E.inside(b['ellipse'][:, 0, :2], sh)
    cB = np.where(okB[:, None], b['ellipse'][:, 0, :2], a['ellipse'][:, 0, :2]); fB = a['found'][:, 0]
    pickE = sB > sA; pickC = cfB > cfA
    fu = fA | fB
    meth = dict(g0=(a['found'][:, 0], a['ellipse'][:, 0, :2]), A_g1g2=(fA, cA), B_g0g2=(fB, cB),
                sel_esc=(fu, np.where(pickE[:, None], cB, cA)), sel_conf=(fu, np.where(pickC[:, None], cB, cA)),
                # pupil-only decision: ignore the iris/exposure-dependent is_valid flag entirely
                pupil_only=(a['pupilvalid'][:, 3] | okB, np.where(pickC[:, None], cB, cA)))
    scores = dict(esc=np.maximum(sA, sB), conf_sel=np.maximum(cfA, cfB), conf_g0=np.nan_to_num(a['conf'][:, 0], nan=-1.))
    return meth, dict(pickB_esc=float(pickE.mean()), pickB_conf=float(pickC.mean())), scores


def score_openeds(model):
    ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers']; valid = ref['pupil_area'] > 0; D = 2 * np.sqrt(ref['pupil_area'] / np.pi)
    meth, picks, sc = select(model, 'openeds'); out = {}
    for k, (f, c) in meth.items():
        e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9
        out[k] = dict(native_c2=float((e[valid] <= 2).mean()), native_c5=float((e[valid] <= 5).mean()), missing=float((~f[valid]).mean()), n25=float((e[valid] <= .25 * D[valid]).mean()))
    f, c = meth['sel_conf']; e = np.linalg.norm(c - g, axis=1); e[~np.isfinite(e)] = 1e9; acc = f & valid
    out['err_auroc_gt5px'] = {s: E.auroc(v[acc & (e <= 5)], v[acc & (e > 5)]) for s, v in sc.items()}
    out.update(picks); return out


def score_neepu(model):
    rows = E.neepu_rows(); g = np.array([r['center'] for r in rows]); rad = np.array([r['radius'] for r in rows]); people = np.array([r['person'] for r in rows]); allv = np.ones(len(rows), bool)
    meth, picks, sc = select(model, 'neepu_halves'); out = {}
    for k, (f, c) in meth.items():
        e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9
        out[k] = dict(native_c2=E.macro(e <= 2, people, allv), native_c5=E.macro(e <= 5, people, allv), missing=E.macro(~f, people, allv), r50=E.macro(e <= .5 * rad, people, allv))
    f, c = meth['sel_conf']; e = np.linalg.norm(c - g, axis=1); e[~np.isfinite(e)] = 1e9
    out['err_auroc_gt_half_radius'] = {s: E.auroc(v[f & (e <= .5 * rad)], v[f & (e > .5 * rad)]) for s, v in sc.items()}
    out.update(picks); return out


def score_hist(model, ds):
    ref, sub, sensor = E.R.V.cohort(ds); meth, picks, _ = select(model, ds); sh = E.load(model, ds)['shapes']; out = {}
    units = E.P.P.M.SENSORS if ds == 'mrl' else [ds]; keep = subset(ds, len(sub))
    for k, (f, c) in meth.items():
        cc = E.to_canonical(np.where(f[:, None], c, np.nan), sh); err = np.linalg.norm(cc - ref['centers'], axis=1); err[~np.isfinite(err)] = 1e9; nerr = err / ref['native_scale']
        for u in units:
            ix = ((sensor == u) if ds == 'mrl' else np.ones(len(sub), bool)) & keep
            key = 'mrl' + u if ds == 'mrl' else ds; val = ref['valid'] & ix
            out.setdefault(key, {})[k] = dict(c5=E.macro(err <= 5, sub, val), native_c2=E.macro(nerr <= 2, sub, val), missing=E.macro(~f, sub, val))
    for key in out: out[key].update(picks)
    return out


def closed_eye(model, keep=.95):
    """Reliability scores on accepted frames; thresholds from OPEN frames of the OTHER device only."""
    out = {}
    cl = E.popeye_classes(); mp, _, sp = select(model, 'popeye'); fp = mp['sel_conf'][0]
    po = fp & (cl == 'correct'); pc = fp & (cl == 'closed')
    out['popeye_auroc'] = {s: E.auroc(v[po], v[pc]) for s, v in sp.items()}
    if not (has(model, 'mrl') and has(model, 'closed')): return out
    mo_, _, so = select(model, 'mrl'); mc_, _, scl = select(model, 'closed')
    oref, osub, osen = E.R.V.cohort('mrl'); sen, sub = E.closed_meta(); sub3 = subset('mrl', len(osen))
    mo = mo_['sel_conf'][0] & oref['valid'] & sub3; mc = mc_['sel_conf'][0]
    out['mrl_auroc'] = {s: E.auroc(so[s][mo], scl[s][mc]) for s in so}
    for s in so:
        t_m = float(np.quantile(so[s][mo], 1 - keep)); t_p = float(np.quantile(sp[s][po], 1 - keep)); r = dict(threshold_mrl=t_m, threshold_popeye=t_p)
        r['mrl_to_popeye'] = dict(open_missing_before=float(1 - po.sum() / (cl == 'correct').sum()), open_missing_after=float(1 - (po & (sp[s] >= t_m)).sum() / (cl == 'correct').sum()),
                                  closed_fa_before=float(pc.sum() / (cl == 'closed').sum()), closed_fa_after=float((pc & (sp[s] >= t_m)).sum() / (cl == 'closed').sum()))
        for se in np.unique(sen):
            ix = (osen == se) & oref['valid'] & sub3; cx = sen == se
            # person-macro, as in the frozen protocol
            def pm(mask, grp, sel): return float(np.mean([mask[sel & (grp == p)].mean() for p in np.unique(grp[sel])]))
            r['popeye_to_mrl' + se] = dict(open_missing_before=pm(~mo_['sel_conf'][0], osub, ix), open_missing_after=pm(~(mo_['sel_conf'][0] & (so[s] >= t_p)), osub, ix),
                                           closed_fa_before=pm(mc, sub, cx), closed_fa_after=pm(mc & (scl[s] >= t_p), sub, cx))
        out['transfer_' + s] = r
    # pupil-only detection + confidence threshold (no is_valid), thresholds from the other device's open frames
    def pm(mask, grp, sel): return float(np.mean([mask[sel & (grp == p)].mean() for p in np.unique(grp[sel])]))
    fpo = mp['pupil_only'][0]; mpo = mo_['pupil_only'][0]; cpo = mc_['pupil_only'][0]; s = 'conf_sel'
    openm = oref['valid'] & sub3
    r = {}
    for kq in [.95, .98, .99]:
        t_m = float(np.quantile(so[s][mpo & openm], 1 - kq)); t_p = float(np.quantile(sp[s][fpo & (cl == 'correct')], 1 - kq))
        rr = dict(threshold_mrl=t_m, threshold_popeye=t_p,
                  mrl_to_popeye=dict(open_missing=float(1 - (fpo & (sp[s] >= t_m))[cl == 'correct'].mean()), closed_fa=float((fpo & (sp[s] >= t_m))[cl == 'closed'].mean())))
        for se in np.unique(sen):
            ix = (osen == se) & openm; cx = sen == se
            rr['popeye_to_mrl' + se] = dict(open_missing=pm(~(mpo & (so[s] >= t_p)), osub, ix), closed_fa=pm(cpo & (scl[s] >= t_p), sub, cx),
                                            default_isvalid_open_missing=pm(~mo_['g0'][0], osub, ix), default_isvalid_closed_fa=pm(mc_['g0'][0], sub, cx))
        r[f'keep{int(kq * 100)}'] = rr
    out['pupil_only_conf_threshold'] = r
    return out


def ablate_k(model):
    out = {}
    ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers']; valid = ref['pupil_area'] > 0
    rows = E.neepu_rows(); gn = np.array([r['center'] for r in rows]); people = np.array([r['person'] for r in rows]); allv = np.ones(len(rows), bool)
    cl = E.popeye_classes()
    for k in KSETS:
        r = {}
        meth, _, _ = select(model, 'openeds', k); f, c = meth['sel_esc']; e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9
        r['openeds_c2'] = float((e[valid] <= 2).mean()); r['openeds_c5'] = float((e[valid] <= 5).mean())
        meth, _, _ = select(model, 'neepu_halves', k); f, c = meth['sel_esc']; e = np.linalg.norm(np.where(f[:, None], c, np.nan) - gn, axis=1); e[~np.isfinite(e)] = 1e9
        r['neepu_c2'] = E.macro(e <= 2, people, allv); r['neepu_c5'] = E.macro(e <= 5, people, allv)
        meth, _, sp = select(model, 'popeye', k); fp = meth['sel_esc'][0]
        r['popeye_auroc_esc'] = E.auroc(sp['esc'][fp & (cl == 'correct')], sp['esc'][fp & (cl == 'closed')])
        r['forwards_per_image'] = 2 * (2 + len(KSETS[k]))
        out[k] = r
    out['conf_only'] = dict(forwards_per_image=4)
    return out


def run_all():
    res = {}
    for m in E.ESC_MODELS:
        r = {}
        if has(m, 'openeds'): r['openeds'] = score_openeds(m)
        if has(m, 'neepu_halves'): r['neepu_halves'] = score_neepu(m)
        for ds in E.HIST:
            if has(m, ds): r.update(score_hist(m, ds))
        if has(m, 'popeye'): r['closed_eye'] = closed_eye(m)
        if all(has(m, d) for d in ['openeds', 'neepu_halves', 'popeye']): r['k_ablation'] = ablate_k(m)
        res[m] = r
    return res


def pct(v):
    if isinstance(v, dict): return {k: pct(x) for k, x in v.items()}
    return round(v * 100, 2) if isinstance(v, float) and abs(v) <= 1.0000001 else v


if __name__ == '__main__':
    res = run_all(); common.dump(common.OUT / 'phase0b_results.json', res)
    for m, r in res.items():
        for k, v in r.items(): print(m, k, json.dumps(pct(v)))
