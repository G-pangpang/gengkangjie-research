"""Diagnosis on VAL (development data): does TTS learn the neighbour's pupil position (including systematic eye motion during
blinks) rather than the current one? (1) signed centre offsets of TTS and EllSeg on the VAL lid-transplant composites, by phase
(clean neighbour before = closing, after = opening); (2) signed offsets on real VAL heavily occluded frames vs the neighbour
reference; (3) eye motion between t and t' measured on the iris (lowest iris landmark; iris centre) and on the lowest visible
pupil point, independent of the pupil reference. Writes revision_20261107/centre_bias_val.json."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C

def stats(dx, dy):
    return dict(n=int(len(dx)), dx_median=float(np.median(dx)), dy_median=float(np.median(dy)), dist_median=float(np.median(np.hypot(dx, dy))))

def main():
    out = {}
    D = C.REV / 'ltb'; mz = np.load(D / 'val_meta.npz'); P = np.load(D / 'val_preds.npz'); heavy = mz['f'] >= 0.5; gap = mz['gap']; T = mz['truth']
    for k in ['tts_s0', 'tts_s1', 'tts_s2', 'synth_s0', 'ellseg_zs', 'ellseg_tts_s0', 'cond_s0']:
        dx = P[k][:, 0] - T[:, 0]; dy = P[k][:, 1] - T[:, 1]
        out[f'ltb_{k}'] = dict(closing=stats(dx[heavy & (gap < 0)], dy[heavy & (gap < 0)]), opening=stats(dx[heavy & (gap > 0)], dy[heavy & (gap > 0)]))
    # eye motion t -> t' from labels (VAL subjects, every heavily occluded row with a clean neighbour)
    rows = []
    for s in C.VAL:
        F = C.full_labels(s); L = F['landmarks']; st = F['state']; cl = F['clean'] & np.isfinite(F['pupil']).all(1); n = len(st)
        for t in np.where((st == 5) & np.isfinite(L).all((1, 2)))[0]:
            for d in (1, -1, 2, -2):
                j = t + d
                if 0 <= j < n and cl[j]:
                    ib = L[t, 12:20][np.argmax(L[t, 12:20, 1])]; ibj = L[j, 12:20][np.argmax(L[j, 12:20, 1])]
                    pb = L[t, 20:28][np.argmax(L[t, 20:28, 1])]; pc = F['pupil'][j]; from rev_common import p2ab
                    cx, cy, a, b = p2ab(pc)
                    rows.append([s, d, ibj[0] - ib[0], ibj[1] - ib[1], F['iris'][j, 0] - np.mean(L[t, 12:20, 0]), pc[0] - pb[0], (pc[1] + b) - pb[1]]); break
    R = np.array(rows, float)
    for nm, mk in [('closing (neighbour before)', R[:, 1] < 0), ('opening (neighbour after)', R[:, 1] > 0)]:
        out[f'labels_{nm}'] = dict(n=int(mk.sum()), iris_bottom_shift_t_to_tprime_dx=float(np.median(R[mk, 2])), iris_bottom_shift_dy=float(np.median(R[mk, 3])),
                                   pupil_bottom_shift_dx=float(np.median(R[mk, 5])), pupil_bottom_shift_dy=float(np.median(R[mk, 6])))
    # real VAL heavily occluded frames vs neighbour reference
    va = C.dataset('val'); idx = M.val_subset(va); Rf = C.reference(va, idx); g = va.m['target_gap'][idx]; mk = (va.cat[idx] == 3) & np.isfinite(Rf).all(1)
    for k in ['tts', 'synth', 'cond']:
        z = np.load(M.OUT / 'runs' / f'{k}_s0' / 'val_best_pred.npz'); Pp = z['pupil']; dx = Pp[:, 0] - Rf[:, 0]; dy = Pp[:, 1] - Rf[:, 1]
        out[f'real_val_{k}_s0'] = dict(closing=stats(dx[mk & (g < 0)], dy[mk & (g < 0)]), opening=stats(dx[mk & (g > 0)], dy[mk & (g > 0)]))
    C.jdump(out, C.REV / 'centre_bias_val.json'); print(json.dumps(out, indent=0))

if __name__ == '__main__':
    main()
