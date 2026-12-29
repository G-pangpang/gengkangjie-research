"""C1: is the low IoU of the visibility assumption (Fig. 3b) explained by eye motion between t and the clean neighbour t'?
VAL, labels only. For each frame with a temporal-transfer target: IoU(neighbour ellipse AND opening polygon, visible label) at
640x480, without compensation and with the best integer translation of the neighbour ellipse within +-6 px (oracle motion
compensation; an upper bound on what pure translation can explain). Writes revision_20261107/fig3b_motion.json."""
import sys, math
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C

S = 6

def masks(L, T, pad=30):
    ep = M.fit5(L[20:28]); x0 = int(min(T[0], ep[0]) - max(T[2], T[3], ep[2], ep[3]) - pad); y0 = int(min(T[1], ep[1]) - max(T[2], T[3], ep[2], ep[3]) - pad)
    w = h = int(2 * max(T[2], T[3], ep[2], ep[3]) + 2 * pad + abs(T[0] - ep[0]) + abs(T[1] - ep[1]))
    def ell(e):
        m = np.zeros((h, w), np.uint8); cv2.ellipse(m, ((float(e[0] - x0), float(e[1] - y0)), (float(2 * e[2]), float(2 * e[3])), math.degrees(e[4])), 1, -1); return m
    op = np.zeros((h, w), np.uint8); cv2.fillPoly(op, [np.round((L[0:12] - [x0, y0]) * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
    vis = ell(ep) & op; am = ell(T); return am, op, vis

def iou(a, b):
    u = (a | b).sum(); return float((a & b).sum() / u) if u else float('nan')

def bottom_shift(L, T):
    """Translation that puts the lowest point of the neighbour ellipse T on the lowest visible pupil landmark of the frame."""
    cx, cy, a, b, t = T; hy = math.sqrt((a * math.sin(t)) ** 2 + (b * math.cos(t)) ** 2)
    # x of the lowest ellipse point: x = cx + (a^2 - b^2) sin t cos t / hy
    bx = cx + (a * a - b * b) * math.sin(t) * math.cos(t) / max(hy, 1e-6); by = cy + hy
    k = int(np.argmax(L[20:28, 1])); return L[20 + k, 0] - bx, L[20 + k, 1] - by

def main():
    va = C.dataset('val'); idx = M.val_subset(va); out = {}
    for c in ['clean_vs_neighbour', 2, 3]:
        r0, rb, ro, sh, shb = [], [], [], [], []
        cc = 0 if c == 'clean_vs_neighbour' else c
        for i in idx[va.cat[idx] == cc]:
            L = va.m['landmarks'][i].astype(np.float64); T = va.m['amodal_target'][i].astype(np.float64)
            if c == 'clean_vs_neighbour':      # replace the own label by the label of a clean neighbour (+1, else -1): motion-only control
                F = C.full_labels(int(va.m['subject'][i])); row = int(va.m['row'][i]); T = None
                for d in (1, -1):
                    j = row + d
                    if 0 <= j < len(F['clean']) and F['clean'][j]:
                        try: T = M.fit5(F['landmarks'][j][20:28]).astype(np.float64)
                        except cv2.error: T = None
                        break
                if T is None: continue
            if not (np.isfinite(L).all() and np.isfinite(T).all()): continue
            try: am, op, vis = masks(L, T)
            except cv2.error: continue
            if vis.sum() < 10: continue
            r0.append(iou(am & op, vis))
            dx, dy = bottom_shift(L, T); a2 = np.roll(np.roll(am, int(round(dy)), 0), int(round(dx)), 1); rb.append(iou(a2 & op, vis)); shb.append(math.hypot(dx, dy))
            best = (-1, 0, 0)
            for yy in range(-S, S + 1):
                for xx in range(-S, S + 1):
                    a2 = np.roll(np.roll(am, yy, 0), xx, 1); v = iou(a2 & op, vis)
                    if v > best[0]: best = (v, xx, yy)
            ro.append(best[0]); sh.append(math.hypot(best[1], best[2]))
        r0, rb, ro = np.array(r0), np.array(rb), np.array(ro); name = c if isinstance(c, str) else M.CAT_NAMES[c]
        out[name] = dict(n=int(len(r0)), iou_median=float(np.median(r0)), iou_lt_0_7=float(np.mean(r0 < 0.7) * 100),
                         iou_bottom_aligned_median=float(np.median(rb)), iou_bottom_aligned_lt_0_7=float(np.mean(rb < 0.7) * 100), bottom_shift_median_px=float(np.median(shb)),
                         iou_oracle_shift_median=float(np.median(ro)), iou_oracle_shift_lt_0_7=float(np.mean(ro < 0.7) * 100), oracle_shift_median_px=float(np.median(sh)),
                         oracle_shift_at_bound_pct=float(np.mean(np.array(sh) >= S) * 100))
        print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
    C.jdump(out, C.REV / 'fig3b_motion.json')

if __name__ == '__main__':
    main()
