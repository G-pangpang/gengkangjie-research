"""EXPLORATORY (2026-11-11, post hoc; PupilEXT is now development data for the stereo line, pass 2 done so blindness lifted).

Question: the epipolar (Sampson) check let H0's coherent errors through (precision 0.8%). Would a METRIC stereo check
(triangulated depth + 3D pupil size + inter-view size agreement), using physiological priors that are not tuned on these
labels, separate correct from wrong pairs?

Uses the shipped stereo calibration (K, D, R, T) for metric triangulation, the frozen v1.0 predictions
(pred/original/cam*.npz: centre3/axes3 per candidate, H0 = candidate 0, MH = pick) and annotator A pass-1 ellipses.
Output: research/v2_external_20261105/pupilext/stereo_metric_explore.json
"""
import common
import json
import numpy as np, cv2
import pupilext_data as X
import pupilext_eval as EV

PRIOR_D_MM = (1.5, 9.0)        # physiological pupil diameter range (not tuned)
PRIOR_RATIO = (0.8, 1.25)      # inter-view agreement of the metric diameter
DEPTH_TOL_MM = 10.0            # |Z - session median| for a head-mounted/fixed rig (not tuned)


def tri(c0, c1, cal):
    n0 = cv2.undistortPoints(c0.reshape(-1, 1, 2), cal['K1'], cal['D1']).reshape(-1, 2)
    n1 = cv2.undistortPoints(c1.reshape(-1, 1, 2), cal['K2'], cal['D2']).reshape(-1, 2)
    P0 = np.hstack([np.eye(3), np.zeros((3, 1))]); P1 = np.hstack([cal['R'], cal['T'].reshape(3, 1)])
    Xh = cv2.triangulatePoints(P0, P1, n0.T, n1.T); return (Xh[:3] / Xh[3]).T


def main():
    cal = X.calibration(); F = np.load(X.OUTX / 'F_self.npy')
    aset = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8')); items = aset['items']
    A = EV.read_annotations('A', 1)
    P = {c: dict(np.load(X.OUTX / 'pred' / 'original' / f'{c}.npz')) for c in X.CAMS}
    pairs = {}
    for i, it in enumerate(items): pairs.setdefault(it['bin'], {})[it['cam']] = i
    rows = []
    for b, p in sorted(pairs.items()):
        i0, i1 = p['cam0'], p['cam1']
        if not (A[i0]['state'] == A[i1]['state'] == 'visible'): continue
        fr = items[i0]['frame']; assert items[i1]['frame'] == fr
        g0 = np.array(A[i0]['ellipse'][:2]); g1 = np.array(A[i1]['ellipse'][:2]); D0 = max(A[i0]['ellipse'][2:4]); D1 = max(A[i1]['ellipse'][2:4])
        Xg = tri(g0, g1, cal)[0]
        row = dict(bin=b, frame=fr, gt_depth=float(Xg[2]), gt_d_mm=[float(D0 * Xg[2] / cal['K1'][0, 0]), float(D1 * Xg[2] / cal['K2'][1, 1])])
        for name, k in [('H0', 0), ('MH', None)]:
            ok_both = True; cs = []; ds = []
            for c, g, D in [('cam0', g0, D0), ('cam1', g1, D1)]:
                z = P[c]; f = z['found_h0'][fr] if k == 0 else z['found'][fr]
                kk = 0 if k == 0 else int(z['pick'][fr])
                cc = z['centre3'][fr, kk] if k == 0 else z['centre'][fr]; ax = z['axes3'][fr, kk]
                if not (f and np.all(np.isfinite(cc))): ok_both = False; cs.append(None); ds.append(None); continue
                cs.append(cc); ds.append(float(np.nanmax(ax)))
            if cs[0] is None or cs[1] is None:
                row[name] = dict(both_found=False); continue
            correct = [bool(np.linalg.norm(cs[0] - g0) <= .1 * D0), bool(np.linalg.norm(cs[1] - g1) <= .1 * D1)]
            Xm = tri(np.array(cs[0]), np.array(cs[1]), cal)[0]
            dmm = [ds[0] * Xm[2] / cal['K1'][0, 0], ds[1] * Xm[2] / cal['K2'][1, 1]]
            row[name] = dict(both_found=True, both_correct=all(correct), sampson=float(X.sampson(np.array(cs[0])[None], np.array(cs[1])[None], F)[0]),
                             depth=float(Xm[2]), err3d_mm=float(np.linalg.norm(Xm - Xg)), d_mm=[float(v) for v in dmm])
        rows.append(row)
    zs = np.array([r['MH']['depth'] for r in rows if r['MH'].get('both_found')]); zmed = float(np.median(zs))   # label-free session depth

    def gates(r):
        m = r
        epi = m['sampson'] <= 10
        dm = np.array(m['d_mm']); size = bool(np.all((dm >= PRIOR_D_MM[0]) & (dm <= PRIOR_D_MM[1])))
        ratio = dm[0] / dm[1] if dm[1] > 0 else np.inf; agree = bool(PRIOR_RATIO[0] <= ratio <= PRIOR_RATIO[1])
        depth = abs(m['depth'] - zmed) <= DEPTH_TOL_MM
        return dict(epipolar=epi, metric=bool(epi and size and agree and depth), size=size, agree=agree, depth=depth)

    out = dict(note='exploratory, post hoc', n_pairs_both_visible=len(rows), T_norm=float(np.linalg.norm(cal['T'])), session_depth_median=zmed,
               gt_depth=dict(median=float(np.median([r['gt_depth'] for r in rows])), p5=float(np.percentile([r['gt_depth'] for r in rows], 5)), p95=float(np.percentile([r['gt_depth'] for r in rows], 95))),
               gt_d_mm=dict(median=float(np.median([np.mean(r['gt_d_mm']) for r in rows]))), methods={})
    for name in ['H0', 'MH']:
        fnd = [r for r in rows if r[name].get('both_found')]
        res = dict(both_found=len(fnd), both_correct=sum(r[name]['both_correct'] for r in fnd))
        for gname in ['epipolar', 'metric', 'size', 'agree', 'depth']:
            g = np.array([gates(r[name])[gname] for r in fnd]); y = np.array([r[name]['both_correct'] for r in fnd])
            res[gname] = dict(passed=int(g.sum()), precision=float(y[g].mean()) if g.any() else None, recall=float(g[y].mean()) if y.any() else None)
        wrong = [r[name] for r in fnd if not r[name]['both_correct']]
        if wrong:
            res['wrong_pairs'] = dict(n=len(wrong), err3d_mm_median=float(np.median([w['err3d_mm'] for w in wrong])),
                                      depth_minus_median=dict(median=float(np.median([w['depth'] - zmed for w in wrong]))),
                                      d_mm_median=float(np.median([np.mean(w['d_mm']) for w in wrong])))
        out['methods'][name] = res
    common.dump(X.OUTX / 'stereo_metric_explore.json', dict(out, rows=rows))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
