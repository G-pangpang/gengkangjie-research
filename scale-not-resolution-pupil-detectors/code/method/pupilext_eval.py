"""Score the PupilEXT external validation exactly as pre-registered in protocol.json.

  python pupilext_eval.py --labelfree         stereo-consistency metrics on all 2236 pairs (no annotation read)
  python pupilext_eval.py --annotator A       full scoring once <A>_pass1.jsonl is complete (labels read only here)
"""
import common
import json, argparse
import numpy as np
import pupilext_data as X
import pupilext_protocol as PR
import mh_eval as ME
import pure_eval as PV

OUTP = X.OUTX / 'pred'
TAUS = PR.TAU
RNG_SEED = 20261105
N_BOOT = 5000


def load(arm, cam): return dict(np.load(OUTP / arm / f'{cam}.npz'))


def methods_for(cam):
    """{method name: (found[N], centre[N,2])} for one camera."""
    out = {}
    for arm in ['original', 'replay_s0', 'replay_s1', 'replay_s2', 'ritnet']:
        f = OUTP / arm / f'{cam}.npz'
        if not f.exists(): continue
        z = load(arm, cam); ms = ME.methods(z); ms['MH_centre_H0flag'] = (z['found_h0'], z['centre'])
        for k in ['H0', 'H1', 'MH', 'MH_pupil', 'MH_centre_H0flag']: out[f'{arm}:{k}'] = (ms[k][0].astype(bool), np.where(ms[k][0][:, None], ms[k][1], np.nan))
    if (OUTP / 'classic' / f'{cam}.npz').exists():
        z = load('classic', cam)
        for cfg, rules in PV.RULES.items():
            for r in rules:
                for coord in ['fix', 'raw']: out[f'{cfg}_{r}' + ('' if coord == 'fix' else '@raw')] = PV.found_centre(z, cfg, r, coord)
        c = z['purest_centre']; ok = (z['purest_size'] > 0).all(1) & (c > 0).all(1) & (c[:, 0] <= 2047.5) & (c[:, 1] <= 1535.5)
        for r, f in [('any', ok), ('t066', ok & (z['purest_conf'] > .66))]: out[f'purest_{r}'] = (f, np.where(f[:, None], c, np.nan))
    return out


def stereo(F, m0, m1, mask=None):
    f0, c0 = m0; f1, c1 = m1; both = f0 & f1; d = np.full(len(f0), np.inf)
    if both.any(): d[both] = X.sampson(c0[both], c1[both], F)
    sel = np.ones(len(f0), bool) if mask is None else mask
    r = {f'SC{t}': float((both & (d <= t))[sel].mean()) for t in TAUS}
    r.update({f'IA{t}': float((both & (d > t))[sel].mean()) for t in TAUS})
    r.update(ONE=float((f0 ^ f1)[sel].mean()), NONE=float((~f0 & ~f1)[sel].mean()), median_sampson_both=float(np.median(d[both & sel])) if (both & sel).any() else None)
    return r, both & (d <= 10)


def block_boot(x, block, reps=N_BOOT, seed=RNG_SEED):
    """Moving-block bootstrap of the mean of a per-unit series x (paired differences are passed as x)."""
    rng = np.random.default_rng(seed); n = len(x); nb = int(np.ceil(n / block)); starts = rng.integers(0, n - block + 1, (reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None]).reshape(reps, -1)[:, :n]
    m = x[idx].mean(1); return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def labelfree():
    F = np.load(X.OUTX / 'F_self.npy'); calib = X.calibration()
    M = {c: methods_for(c) for c in X.CAMS}; names = [k for k in M['cam0'] if k in M['cam1']]
    grey = np.load(X.OUTX / 'mean_grey.npy'); bright = (grey >= 50).all(0)
    res = {}; sc = {}
    for k in names:
        r, s = stereo(F, M['cam0'][k], M['cam1'][k]); rb, _ = stereo(F, M['cam0'][k], M['cam1'][k], bright)
        # secondary: shipped calibration (undistort + calibration F)
        f0, c0 = M['cam0'][k]; f1, c1 = M['cam1'][k]; both = f0 & f1; dc = np.full(len(f0), np.inf)
        if both.any(): dc[both] = X.sampson(X.undistort(c0[both], calib['K1'], calib['D1']), X.undistort(c1[both], calib['K2'], calib['D2']), calib['F'])
        r['bright_frames_only'] = rb; r['calibF_SC10'] = float((both & (dc <= 10)).mean()); r['accept_rate_cam0'] = float(f0.mean()); r['accept_rate_cam1'] = float(f1.mean())
        res[k] = r; sc[k] = s
    rep = [k for k in names if k.startswith('replay_s')]
    for meth in ['H0', 'H1', 'MH', 'MH_pupil', 'MH_centre_H0flag']:
        ks = [f'replay_s{s}:{meth}' for s in range(3) if f'replay_s{s}:{meth}' in res]
        if len(ks) == 3: res[f'replay3:{meth}'] = {q: float(np.mean([res[k][q] for k in ks])) for q in ['SC5', 'SC10', 'SC20', 'IA10', 'ONE', 'NONE']}
    out = dict(n_pairs=int(len(bright)), bright_pairs=int(bright.sum()), F='F_self (primary)', per_method=res)
    if 'original:MH' in sc and 'original:H0' in sc:
        d = sc['original:MH'].astype(float) - sc['original:H0'].astype(float)
        out['X3'] = dict(diff_SC10=float(d.mean()), ci95=block_boot(d, 150)); out['X3']['pass'] = bool(out['X3']['diff_SC10'] > 0 and out['X3']['ci95'][0] > 0)
    common.dump(X.OUTX / 'results_labelfree.json', out); return out, M


def read_annotations(annotator, pss):
    f = X.OUTX / 'annotations' / f'{annotator}_pass{pss}.jsonl'
    rows = [json.loads(l) for l in f.read_text(encoding='utf8').splitlines() if l.strip()]
    by = {}
    for r in rows: by[r['item']] = r   # last record wins (a redo would append)
    return by


def annotated(annotator):
    aset = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8')); items = aset['items']
    A = read_annotations(annotator, 1); assert len(A) == len(items), f'pass 1 incomplete: {len(A)}/{len(items)}'
    lf, M = labelfree(); F = np.load(X.OUTX / 'F_self.npy')
    vis = np.array([A[i]['state'] == 'visible' for i in range(len(items))]); none = np.array([A[i]['state'] == 'none' for i in range(len(items))])
    cam = np.array([it['cam'] for it in items]); frame = np.array([it['frame'] for it in items]); bins = np.array([it['bin'] for it in items])
    grey = np.load(X.OUTX / 'mean_grey.npy'); dark = np.array([grey[X.CAMS.index(cam[i]), frame[i]] < 20 for i in range(len(items))])   # amendment 1: label-free split of none images
    g = np.array([A[i]['ellipse'][:2] if vis[i] else [np.nan, np.nan] for i in range(len(items))]); D = np.array([max(A[i]['ellipse'][2:4]) if vis[i] else np.nan for i in range(len(items))])
    res = {}; correct = {}
    for k in M['cam0']:
        f = np.array([M[cam[i]][k][0][frame[i]] for i in range(len(items))]); c = np.array([M[cam[i]][k][1][frame[i]] for i in range(len(items))])
        e = np.linalg.norm(c - g, axis=1); e[~(f & np.isfinite(e))] = np.inf
        ok = e <= .1 * D; correct[k] = ok
        r = dict(M1_rel10=float(ok[vis].mean()), C5=float((e <= 5)[vis].mean()), C10=float((e <= 10)[vis].mean()), C20=float((e <= 20)[vis].mean()),
                 detection=float(f[vis].mean()), fa_none=float(f[none].mean()) if none.any() else None,
                 fa_none_dark=float(f[none & dark].mean()) if (none & dark).any() else None, fa_none_lit=float(f[none & ~dark].mean()) if (none & ~dark).any() else None, median_err_accepted=float(np.median(e[vis & np.isfinite(e)])) if (vis & np.isfinite(e)).any() else None,
                 per_cam={cc: float(ok[vis & (cam == cc)].mean()) for cc in X.CAMS})
        res[k] = r
    for meth in ['H0', 'H1', 'MH', 'MH_pupil', 'MH_centre_H0flag']:
        ks = [f'replay_s{s}:{meth}' for s in range(3)]
        if all(k in res for k in ks): res[f'replay3:{meth}'] = {q: float(np.mean([res[k][q] for k in ks])) for q in ['M1_rel10', 'C5', 'C10', 'C20', 'detection']}

    def bin_series(ok):   # per-bin mean over visible images of that bin (bins without visible images dropped consistently)
        return np.array([ok[(bins == b) & vis].mean() if ((bins == b) & vis).any() else np.nan for b in range(aset['bins'])])
    hyp = {}
    a, b = bin_series(correct['original:MH']), bin_series(correct['original:H0']); keep = np.isfinite(a) & np.isfinite(b); d = a[keep] - b[keep]
    hyp['X1'] = dict(diff=res['original:MH']['M1_rel10'] - res['original:H0']['M1_rel10'], ci95=block_boot(d, 10)); hyp['X1']['pass'] = bool(hyp['X1']['diff'] >= .10 and hyp['X1']['ci95'][0] > 0)
    mh = res['original:MH']['M1_rel10']
    hyp['X2'] = dict(MH=mh, pure_any=res['pure_any']['M1_rel10'], pure_t066=res['pure_t066']['M1_rel10'], pass_=bool(mh >= res['pure_any']['M1_rel10'] and mh >= res['pure_t066']['M1_rel10']))
    hyp['X2b'] = dict(MH=mh, purest_any=res['purest_any']['M1_rel10'], purest_t066=res['purest_t066']['M1_rel10'], pass_=bool(mh >= res['purest_any']['M1_rel10'] and mh >= res['purest_t066']['M1_rel10']))
    hyp['X3'] = lf.get('X3')
    # X4: proxy validity on annotated pairs with both views visible
    pairs = {}
    for i, it in enumerate(items): pairs.setdefault(it['bin'], {})[it['cam']] = i
    prec = {}
    for k in ['original:MH', 'original:H0', 'pure_any', 'purest_any']:
        sc_flags = []; both_ok = []
        for b, p in pairs.items():
            i0, i1 = p['cam0'], p['cam1']
            if not (vis[i0] and vis[i1]): continue
            f0, c0 = M['cam0'][k][0][frame[i0]], M['cam0'][k][1][frame[i0]]; f1, c1 = M['cam1'][k][0][frame[i1]], M['cam1'][k][1][frame[i1]]
            s = bool(f0 and f1 and X.sampson(c0[None], c1[None], F)[0] <= 10); sc_flags.append(s); both_ok.append(bool(correct[k][i0] and correct[k][i1]))
        sc_flags = np.array(sc_flags); both_ok = np.array(both_ok)
        prec[k] = dict(pairs=int(len(sc_flags)), consistent=int(sc_flags.sum()), precision=float(both_ok[sc_flags].mean()) if sc_flags.any() else None, recall=float(sc_flags[both_ok].mean()) if both_ok.any() else None)
    hyp['X4'] = dict(prec['original:MH'], pass_=bool(prec['original:MH']['precision'] is not None and prec['original:MH']['precision'] >= .90)); hyp['proxy_all'] = prec
    hyp['X5'] = dict(pure_wide_any=res['pure_wide_any']['M1_rel10'], pure_any=res['pure_any']['M1_rel10'], pass_=bool(res['pure_wide_any']['M1_rel10'] > res['pure_any']['M1_rel10']))
    # repeatability
    rep = None; f2 = X.OUTX / 'annotations' / f'{annotator}_pass2.jsonl'
    if f2.exists():
        B = read_annotations(annotator, 2); dc = []; dd = []; agree = []
        for i, r in B.items():
            agree.append(r['state'] == A[i]['state'])
            if r['state'] == 'visible' and A[i]['state'] == 'visible':
                dc.append(np.hypot(r['ellipse'][0] - A[i]['ellipse'][0], r['ellipse'][1] - A[i]['ellipse'][1])); dd.append(abs(max(r['ellipse'][2:4]) - max(A[i]['ellipse'][2:4])) / max(A[i]['ellipse'][2:4]))
        rep = dict(n=len(B), state_agreement=float(np.mean(agree)), centre_diff_median_px=float(np.median(dc)) if dc else None, centre_diff_p90_px=float(np.percentile(dc, 90)) if dc else None, rel_diam_diff_median=float(np.median(dd)) if dd else None)
    out = dict(annotator=annotator, n_items=len(items), visible=int(vis.sum()), none=int(none.sum()), unusable=int((~vis & ~none).sum()), pupil_major_axis_px=dict(median=float(np.nanmedian(D)), min=float(np.nanmin(D)), max=float(np.nanmax(D))),
               results=res, hypotheses=hyp, repeatability=rep, labelfree=lf)
    common.dump(X.OUTX / f'results_{annotator}.json', out); return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--labelfree', action='store_true'); ap.add_argument('--annotator'); a = ap.parse_args()
    PR.build()
    if a.annotator: o = annotated(a.annotator); print(json.dumps(o['hypotheses'], indent=1))
    else: o, _ = labelfree(); print('label-free results written (sealed until pass-1 annotation is complete)', X.OUTX / 'results_labelfree.json')
