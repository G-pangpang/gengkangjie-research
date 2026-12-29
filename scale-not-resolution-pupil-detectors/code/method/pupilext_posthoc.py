"""POST-HOC (not pre-registered) diagnostics for the PupilEXT external validation, written after results_A.json.

  python pupilext_posthoc.py --annotator A     -> pupilext/results_A_posthoc.json

Everything here is exploratory and labelled as such; the pre-registered verdicts live only in results_A.json.
"""
import common
import json, argparse
import numpy as np
import pupilext_data as X
import pupilext_eval as EV


def main(annotator):
    aset = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8')); items = aset['items']; n = len(items)
    A = EV.read_annotations(annotator, 1); assert len(A) == n
    F = np.load(X.OUTX / 'F_self.npy'); grey = np.load(X.OUTX / 'mean_grey.npy')
    cam = np.array([it['cam'] for it in items]); frame = np.array([it['frame'] for it in items]); bins = np.array([it['bin'] for it in items])
    vis = np.array([A[i]['state'] == 'visible' for i in range(n)]); none = np.array([A[i]['state'] == 'none' for i in range(n)])
    dark = np.array([grey[X.CAMS.index(cam[i]), frame[i]] < 20 for i in range(n)])
    g = np.array([A[i]['ellipse'][:2] if vis[i] else [np.nan, np.nan] for i in range(n)]); D = np.array([max(A[i]['ellipse'][2:4]) if vis[i] else np.nan for i in range(n)])
    M = {c: EV.methods_for(c) for c in X.CAMS}
    out = dict(note='POST-HOC exploratory analyses, not pre-registered; written after the pre-registered scoring (results_%s.json)' % annotator)

    def pred(k):
        f = np.array([M[cam[i]][k][0][frame[i]] for i in range(n)]); c = np.array([M[cam[i]][k][1][frame[i]] for i in range(n)]); return f, c

    def correct(k):
        f, c = pred(k); e = np.linalg.norm(c - g, axis=1); e[~(f & np.isfinite(e))] = np.inf; return e <= .1 * D

    # 1. composition of the annotation set
    out['composition'] = dict(visible=int(vis.sum()), visible_per_cam={c: int((vis & (cam == c)).sum()) for c in X.CAMS}, none=int(none.sum()), none_dark=int((none & dark).sum()),
                              none_lit=int((none & ~dark).sum()), unusable=int((~vis & ~none).sum()), occluded_flag=int(sum(bool(A[i]['occluded']) for i in range(n) if vis[i])),
                              points_median=float(np.median([len(A[i]['points']) for i in range(n) if vis[i]])), annotation_hours=float(sum(A[i]['seconds'] for i in range(n)) / 3600))
    # 2. false accepts on 'none' images as counts (small n)
    fa = {}
    for k in ['original:H0', 'original:MH', 'original:MH_pupil', 'original:MH_centre_H0flag', 'pure_any', 'pure_t066', 'pure_wide_t066', 'purest_any', 'purest_t066', 'else_any', 'excuse_any']:
        f, _ = pred(k); fa[k] = dict(lit=f'{int(f[none & ~dark].sum())}/{int((none & ~dark).sum())}', dark=f'{int(f[none & dark].sum())}/{int((none & dark).sum())}')
    out['false_accepts_counts'] = fa
    # 3. signed centre bias of accepted visible predictions near the truth (|e| < 15 px), per camera
    bias = {}
    for k in ['original:H0', 'original:H1', 'original:MH', 'pure_any', 'pure_any@raw', 'pure_wide_any', 'pure_wide_any@raw', 'purest_any', 'else_any', 'else_any@raw', 'excuse_any']:
        f, c = pred(k); d = c - g; r = {}
        for cc in X.CAMS:
            s = vis & (cam == cc) & f & np.isfinite(d).all(1); near = s & (np.linalg.norm(np.nan_to_num(d, nan=1e9), axis=1) < 15)
            r[cc] = dict(accepted=int(s.sum()), median_abs_err=float(np.median(np.linalg.norm(d[s], axis=1))) if s.any() else None,
                         mean_dxy_all=d[s].mean(0).round(3).tolist() if s.any() else None, median_dxy_near15=np.median(d[near], 0).round(3).tolist() if near.any() else None, n_near15=int(near.sum()))
        bias[k] = r
    out['centre_bias'] = bias
    # 4. why H0/H1 fail: predicted size vs annotated size, and error coherence across the two views
    z = {c: dict(np.load(X.OUTX / 'pred' / 'original' / f'{c}.npz')) for c in X.CAMS}; h0 = {}
    for cc in X.CAMS:
        s = vis & (cam == cc); fr = frame[s]
        h0[cc] = dict(pred_major_median_px=float(np.nanmedian(z[cc]['axes3'][fr, 0].max(1))), annotated_major_median_px=float(np.median(D[s])),
                      err_dxy_mean=(z[cc]['centre3'][fr, 0] - g[s]).mean(0).round(2).tolist(), err_dxy_sd=(z[cc]['centre3'][fr, 0] - g[s]).std(0).round(2).tolist(),
                      mh_pick_counts=np.bincount(z[cc]['pick'][fr], minlength=3).tolist(), mh_scale_b_median=float(np.nanmedian(z[cc]['scale_b'][fr])))
    # coherence: on the 2236 pairs, Sampson distance of H0 vs MH, and on annotated both-visible pairs H0 err in each view
    pairs = {}
    for i, it in enumerate(items): pairs.setdefault(it['bin'], {})[it['cam']] = i
    sam = []; e0 = []; e1 = []
    for b, p in pairs.items():
        i0, i1 = p['cam0'], p['cam1']
        if not (vis[i0] and vis[i1]): continue
        c0 = z['cam0']['centre3'][frame[i0], 0]; c1 = z['cam1']['centre3'][frame[i1], 0]
        if np.isfinite(c0).all() and np.isfinite(c1).all():
            sam.append(float(X.sampson(c0[None], c1[None], F)[0])); e0.append(float(np.linalg.norm(c0 - g[i0]))); e1.append(float(np.linalg.norm(c1 - g[i1])))
    h0['coherence_on_both_visible_pairs'] = dict(pairs=len(sam), median_sampson_px=float(np.median(sam)), median_err_cam0_px=float(np.median(e0)), median_err_cam1_px=float(np.median(e1)),
                                                 frac_sampson_le10_and_both_wrong=float(np.mean([(s <= 10) and (a > .1 * 62) and (b_ > .1 * 62) for s, a, b_ in zip(sam, e0, e1)])))
    h0['analyst_visual_check'] = 'six random visible items inspected by the analyst only (scratchpad, not shown to the annotator): H0 and H1 centres lie between the pupil and the corneal glint, i.e. the coarse view merges pupil and glint/iris region'
    out['H0_failure_mechanism'] = h0
    # 5. RITnet: why MH does not help
    zr = {c: dict(np.load(X.OUTX / 'pred' / 'ritnet' / f'{c}.npz')) for c in X.CAMS}; rit = {}
    for cc in X.CAMS:
        s = vis & (cam == cc); fr = frame[s]
        rit[cc] = dict(pick_counts=np.bincount(zr[cc]['pick'][fr], minlength=3).tolist(), cand_major_median_px=np.nanmedian(zr[cc]['axes3'][fr].max(2), 0).round(1).tolist(),
                       cand_median_err_px=[float(np.nanmedian(np.linalg.norm(zr[cc]['centre3'][fr, j] - g[s], axis=1))) for j in range(3)],
                       scale_a_median=float(np.nanmedian(zr[cc]['scale_a'][fr])), scale_b_median=float(np.nanmedian(zr[cc]['scale_b'][fr])))
    out['ritnet'] = rit
    # 6. MH (original) failures on visible images
    fail = []
    f, c = pred('original:MH')
    for i in np.where(vis & ~correct('original:MH'))[0]:
        zz = z[cam[i]]; fr = frame[i]
        fail.append(dict(cam=str(cam[i]), frame=int(fr), found=bool(f[i]), err_px=None if not f[i] else float(np.linalg.norm(c[i] - g[i])), tol_px=float(.1 * D[i]), annotated_major_px=float(D[i]),
                         pick=int(zz['pick'][fr]), conf3=zz['conf3'][fr].round(3).tolist(), cand_err_px=np.linalg.norm(zz['centre3'][fr] - g[i], axis=1).round(1).tolist()))
    out['MH_failures'] = fail
    # 7. paired block bootstrap (same scheme as X1) for secondary comparisons against MH(original)
    def bin_series(ok): return np.array([ok[(bins == b) & vis].mean() if ((bins == b) & vis).any() else np.nan for b in range(aset['bins'])])
    a = bin_series(correct('original:MH')); comp = {}
    for k in ['pure_any@raw', 'pure_wide_any@raw', 'purest_any', 'else_any@raw', 'excuse_any', 'replay_s0:MH', 'replay_s1:MH', 'replay_s2:MH', 'ritnet:MH', 'original:MH_pupil']:
        b_ = bin_series(correct(k)); keep = np.isfinite(a) & np.isfinite(b_)
        comp[k] = dict(M1_other=float(correct(k)[vis].mean()), diff_MH_minus_other=float(correct('original:MH')[vis].mean() - correct(k)[vis].mean()), ci95=EV.block_boot(a[keep] - b_[keep], 10))
    out['paired_vs_MH'] = comp
    common.dump(X.OUTX / f'results_{annotator}_posthoc.json', out); return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--annotator', required=True); a = ap.parse_args()
    o = main(a.annotator); print(json.dumps({k: o[k] for k in ['composition', 'false_accepts_counts', 'H0_failure_mechanism', 'ritnet', 'MH_failures', 'paired_vs_MH']}, indent=1))
