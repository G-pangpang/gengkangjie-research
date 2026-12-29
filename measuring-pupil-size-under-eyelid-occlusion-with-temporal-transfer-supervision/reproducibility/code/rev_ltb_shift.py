"""Diagnosis on VAL (development data): how much does each model's output change between the real occluded frame t and the
lid-transplant composite C(t, t'), which has the same lid but the eye content of t' (true eye motion t -> t' is 1-3 px)?
Large changes indicate that the composite differs from real occlusion for that model. Writes revision_20261107/ltb_shift_val.json."""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2, rev_common as C
from rev_ltb import predict_net

def main():
    V = sys.argv[1] if len(sys.argv) > 1 else 'val'; D = C.REV / 'ltb'; mz = np.load(D / f'{V}_meta.npz'); P = np.load(D / f'{V}_preds.npz'); heavy = mz['f'] >= 0.5
    va = C.dataset('test' if V.startswith('test') else 'val'); key = {(int(s), int(r)): i for i, (s, r) in enumerate(zip(va.m['subject'], va.m['row']))}
    ci = np.array([key.get((int(s), int(r)), -1) for s, r in zip(mz['subject'], mz['row_t'])]); ok = heavy & (ci >= 0)
    X = np.stack([va._img(int(i)) for i in ci[ok]]); out = dict(n=int(ok.sum()))
    arms = sys.argv[2].split(',') if len(sys.argv) > 2 else None   # optional extra arms (2026-11-08: paste), written to a separate file
    nets = {f'{a}_s{s}': ('ellseg' if a.startswith('ellseg') else 'unet', f'{a}_s{s}') for a in (arms or ['tts', 'synth', 'cond', 'ellseg_tts']) for s in range(3)}
    if not arms: nets['ellseg_zs'] = ('ellseg', None)
    for nm, (kd, run) in nets.items():
        net = (M2.EllSegNet() if kd == 'ellseg' else M.Net(0)).cuda()
        if run: net.load_state_dict(torch.load(M.OUT / 'runs' / run / 'best.pt', weights_only=True))
        Pt = predict_net(net, X, kd)[0]; Pc = P[nm][ok]; T = mz['truth'][ok]; del net; torch.cuda.empty_cache()
        out[nm] = dict(shift_composite_minus_real_dx=float(np.median(Pc[:, 0] - Pt[:, 0])), shift_dy=float(np.median(Pc[:, 1] - Pt[:, 1])),
                       shift_dist_median=float(np.median(np.hypot(Pc[:, 0] - Pt[:, 0], Pc[:, 1] - Pt[:, 1]))),
                       diam_ratio_composite_over_real_median=float(np.median(np.exp(Pc[:, 2] - Pt[:, 2]))),
                       real_frame_vs_truth_dy=float(np.median(Pt[:, 1] - T[:, 1])), composite_vs_truth_dy=float(np.median(Pc[:, 1] - T[:, 1])))
        print(nm, {k: round(v, 2) for k, v in out[nm].items()}, flush=True)
    C.jdump(out, C.REV / (f'ltb_shift_{V}.json' if not arms else f'ltb_shift_{V}_{"_".join(arms)}.json'))

if __name__ == '__main__':
    main()
