"""R3-B, amendment 4 (post hoc diagnostic): whole-map vs windowed readout of the frozen U-Nets on the lid-transplant composites
(test composites, frozen frame set and scoring of rev_ltb.py). Registered outcomes (L1-L5, Table 3) are not re-scored.
Writes revision3_20261108/centre_window_composites.json."""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C
import rev3_centre2 as W

def main():
    import rev_ltb as L
    ims = np.load(L.D / 'test_images.npy'); m = np.load(L.D / 'test_meta.npz'); truth, sub, f = m['truth'], m['subject'], m['f']
    stored = np.load(L.D / 'test_preds.npz'); R = np.stack([M.to_param(t) for t in truth]); res = {}
    for a in ['tts', 'synth', 'paste', 'tts_only', 'cond']:
        for s in range(3):
            nm = f'{a}_s{s}'; net = M.Net(0).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / nm / 'best.pt', weights_only=True)); net.eval()
            Pf, Pw = W.readouts(net, ims); del net; torch.cuda.empty_cache()
            rep = float(np.max(np.abs(Pf - stored[nm]))) if nm in stored.files else None
            out = {}
            for ro, P in [('full', Pf), ('window', Pw)]:
                sc = L.scores(P, truth, sub, f); dy = P[:, 1] - R[:, 1]
                out[ro] = {b: dict(absdiam=float(np.mean([v['absdiam'] for v in sc[b].values()])), C5=float(np.mean([v['C5'] for v in sc[b].values()])),
                                   dy=float(np.mean([np.median(dy[(sub == int(s_)) & (f >= 0.5 if b == 'heavy' else (f >= 0.25) & (f < 0.5))]) for s_ in sc[b]]))) for b in ['heavy', 'partial']}
            res[nm] = dict(reproduction_max_abs=rep, **out); print(nm, 'repro', rep, {ro: {b: {q: round(v, 1) for q, v in out[ro][b].items()} for b in ['heavy']} for ro in out}, flush=True)
    arm = {a: {ro: {q: float(np.mean([res[f'{a}_s{s}'][ro]['heavy'][q] for s in range(3)])) for q in ['absdiam', 'C5', 'dy']} for ro in ['full', 'window']} for a in ['tts', 'synth', 'paste', 'tts_only', 'cond']}
    (M.OUT / 'revision3_20261108' / 'centre_window_composites.json').write_text(json.dumps(dict(runs=res, arm_seed_mean_heavy=arm), indent=1), encoding='utf8')
    for a, v in arm.items(): print(a, {ro: {q: round(x, 1) for q, x in vv.items()} for ro, vv in v.items()})

if __name__ == '__main__':
    main()
