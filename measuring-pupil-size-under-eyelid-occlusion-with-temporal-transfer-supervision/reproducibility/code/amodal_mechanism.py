"""Mechanism checks on VAL (no training):
(1) Does the CondSeg visibility assumption hold on real annotations?  For frames with an amodal (temporal-transfer) target,
    compare render(amodal target) * opening  vs  the visible-pupil target mask (modal ellipse ∩ opening).
    If visible ≈ amodal ∩ opening, IoU should be high; if the eyelid polygon is not the occluding edge, IoU drops.
(2) Is the predicted uncertainty informative?  Spearman(sigma_c, center error) and error of the 20% most-uncertain frames.
"""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
from scipy.stats import spearmanr

def main():
    va = M.Frames('val', False); idx = M.val_subset(va)
    gx = torch.arange(160) * 4 + 1.5; gy = torch.arange(120) * 4 + 1.5; out = {}
    for c in [0, 2, 3]:
        ious, ratio = [], []
        for i in idx[va.cat[idx] == c]:
            b = va[int(i)]
            if not torch.isfinite(b['amod']).all() or b['has_mask'] < 1: continue
            am = M.render(b['amod'][None], gx.float(), gy.float(), 0.5)[0] * b['masks'][0]
            vis = b['masks'][1]
            inter = (am * vis).sum(); uni = am.sum() + vis.sum() - inter
            ious.append(float(inter / uni.clamp_min(1e-6))); ratio.append(float(am.sum() / vis.sum().clamp_min(1e-6)))
        out[M.CAT_NAMES[c]] = dict(n=len(ious), iou_amodal_x_opening_vs_visible_median=float(np.median(ious)), area_ratio_median=float(np.median(ratio)),
                                   frac_iou_lt_0_7=float(np.mean(np.array(ious) < 0.7)))
    tgt = np.stack([M.to_param(t) if np.isfinite(t).all() else np.full(5, np.nan, np.float32) for t in va.m['amodal_target'][idx]])
    for arm in ['tts', 'tts_couple', 'cond']:
        rows = []
        for s in [0, 1, 2]:
            d = np.load(M.OUT / 'runs' / f'{arm}_s{s}' / 'val_best_pred.npz'); P = d['pupil']; u = d['unc'][:, 0]
            e = np.linalg.norm(P[:, :2] - tgt[:, :2], axis=1); ok = np.isfinite(e) & (va.cat[idx] < 4)
            rho = spearmanr(u[ok], e[ok]).correlation; q = np.quantile(u[ok], 0.8)
            hi, lo = ok & (u >= q), ok & (u < q)
            rows.append(dict(seed=s, spearman=float(rho), C5_low80=float(np.mean(e[lo] <= 5) * 100), C5_top20=float(np.mean(e[hi] <= 5) * 100),
                             state5_share_in_top20=float(np.mean(va.cat[idx][hi] == 3))))
        out[f'uncertainty_{arm}'] = rows
    (M.OUT / 'mechanism_val.json').write_text(json.dumps(out, indent=1), encoding='utf8'); print(json.dumps(out, indent=1))

if __name__ == '__main__':
    main()
