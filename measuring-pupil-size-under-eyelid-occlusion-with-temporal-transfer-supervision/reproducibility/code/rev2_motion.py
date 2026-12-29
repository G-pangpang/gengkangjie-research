"""R2-A (revision2_plan.md): does eye motion between t and the clean neighbour t' explain the mismatch of the visibility assumption?
Validation subjects, labels only. IoU(neighbour ellipse AND annotated opening, annotated visible pupil) at 640x480 under
(1) oracle translation within +-6 / +-12 / +-20 px, (2) oracle translation +-20 px with isotropic scale 0.85-1.15,
(3) translation by the iris displacement t' -> t (x: centre of the iris landmark fit; y: lowest iris landmark), no pupil information.
Overlap counts for all shifts are computed by FFT cross-correlation (no wrap-around). Writes revision2_20261108/motion.json."""
import sys, math
from pathlib import Path
import numpy as np, cv2
from scipy.signal import correlate
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C

R2 = C.OUT / 'revision2_20261108'; R2.mkdir(exist_ok=True)
SMAX = 20; PAD = 30 + SMAX; SCALES = [0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15]

def canvas(L, T):
    ep = M.fit5(L[20:28]); r = max(T[2], T[3], ep[2], ep[3]) * 1.15
    x0 = int(min(T[0], ep[0]) - r - PAD); y0 = int(min(T[1], ep[1]) - r - PAD)
    w = h = int(2 * r + 2 * PAD + abs(T[0] - ep[0]) + abs(T[1] - ep[1]))
    def ell(e, s=1.0, dx=0.0, dy=0.0):
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, ((float(e[0] - x0 + dx), float(e[1] - y0 + dy)), (float(2 * e[2] * s), float(2 * e[3] * s)), math.degrees(e[4])), 1, -1); return m
    op = np.zeros((h, w), np.uint8); cv2.fillPoly(op, [np.round((L[0:12] - [x0, y0]) * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
    vis = ell(ep) & op; return ell, op, vis

def iou_grid(am, op, vis, S):
    """IoU for every integer shift (dy, dx) in [-S, S]^2 of the amodal mask am; vis is a subset of op."""
    H, W = am.shape; I = np.rint(correlate(vis.astype(np.float32), am.astype(np.float32), mode='full', method='fft'))
    O = np.rint(correlate(op.astype(np.float32), am.astype(np.float32), mode='full', method='fft'))
    cy, cx = H - 1, W - 1; I = I[cy - S:cy + S + 1, cx - S:cx + S + 1]; O = O[cy - S:cy + S + 1, cx - S:cx + S + 1]
    U = O + vis.sum() - I; return np.where(U > 0, I / np.maximum(U, 1), np.nan)

def iris_xy(L):
    """x: centre of the iris landmark ellipse fit; y: lowest iris landmark (not covered by the upper lid)."""
    try: x = float(M.fit5(L[12:20])[0])
    except cv2.error: return None
    return x, float(np.max(L[12:20, 1]))

def main():
    va = C.dataset('val'); idx = M.val_subset(va); out = {}
    for c in ['clean_vs_neighbour', 2, 3]:
        cc = 0 if c == 'clean_vs_neighbour' else c; rec = {k: [] for k in ['none', 'tr6', 'tr12', 'tr20', 'trs20', 'iris', 'at6', 'at12', 'at20', 'shift20', 'iris_shift', 'scale']}
        for i in idx[va.cat[idx] == cc]:
            s = int(va.m['subject'][i]); row = int(va.m['row'][i]); F = C.full_labels(s)
            L = va.m['landmarks'][i].astype(np.float64); T = va.m['amodal_target'][i].astype(np.float64); j = row + int(va.m['target_gap'][i])
            if c == 'clean_vs_neighbour':   # own label replaced by the label of a clean neighbour (+1, else -1): motion-only control
                T = None
                for d in (1, -1):
                    jj = row + d
                    if 0 <= jj < len(F['clean']) and F['clean'][jj]:
                        try: T = M.fit5(F['landmarks'][jj][20:28]).astype(np.float64); j = jj
                        except cv2.error: T = None
                        break
                if T is None: continue
            if not (np.isfinite(L).all() and np.isfinite(T).all()) or j == row: continue
            Lj = F['landmarks'][j].astype(np.float64)
            if not np.isfinite(Lj).all(): continue
            try: ell, op, vis = canvas(L, T)
            except cv2.error: continue
            if vis.sum() < 10: continue
            am = ell(T); G = iou_grid(am, op, vis, SMAX)
            rec['none'].append(G[SMAX, SMAX])
            for S, k, kb in [(6, 'tr6', 'at6'), (12, 'tr12', 'at12'), (20, 'tr20', 'at20')]:
                g = G[SMAX - S:SMAX + S + 1, SMAX - S:SMAX + S + 1]; y, x = np.unravel_index(np.nanargmax(g), g.shape)
                rec[k].append(float(g[y, x])); rec[kb].append(bool(abs(y - S) == S or abs(x - S) == S))
                if S == 20: rec['shift20'].append(math.hypot(y - S, x - S))
            best, bs = -1.0, 1.0
            for sc in SCALES:
                v = float(np.nanmax(iou_grid(ell(T, sc), op, vis, SMAX)))
                if v > best: best, bs = v, sc
            rec['trs20'].append(best); rec['scale'].append(bs)
            a, b = iris_xy(L), iris_xy(Lj)
            if a is None or b is None: rec['iris'].append(np.nan); rec['iris_shift'].append(np.nan); continue
            dx, dy = a[0] - b[0], a[1] - b[1]; am2 = ell(T, 1.0, dx, dy)
            I = float((am2 & vis).sum()); U = float((am2 & op).sum() + vis.sum() - I); rec['iris'].append(I / U if U else np.nan); rec['iris_shift'].append(math.hypot(dx, dy))
        R = {k: np.array(v, float) for k, v in rec.items()}; name = c if isinstance(c, str) else M.CAT_NAMES[c]
        def st(k): v = R[k][np.isfinite(R[k])]; return dict(n=int(len(v)), iou_median=float(np.median(v)), iou_lt_0_7_pct=float(np.mean(v < 0.7) * 100))
        out[name] = dict(uncompensated=st('none'), oracle_translation_6=st('tr6'), oracle_translation_12=st('tr12'), oracle_translation_20=st('tr20'),
                         oracle_translation_scale_20=st('trs20'), iris_aligned=st('iris'),
                         best_shift_on_edge_pct={'6': float(R['at6'].mean() * 100), '12': float(R['at12'].mean() * 100), '20': float(R['at20'].mean() * 100)},
                         oracle_shift_20_median_px=float(np.median(R['shift20'])), iris_shift_median_px=float(np.nanmedian(R['iris_shift'])),
                         iris_shift_p90_px=float(np.nanpercentile(R['iris_shift'], 90)), oracle_scale_median=float(np.median(R['scale'])),
                         oracle_shift_exceeds_iris_shift_by_3px_pct=float(np.nanmean((R['shift20'] - R['iris_shift']) > 3) * 100))
        print(name, out[name], flush=True)
    C.jdump(out, R2 / 'motion.json')

if __name__ == '__main__':
    main()
