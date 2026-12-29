"""Direction One: POST-HOC re-inference of the frozen runs on DK-Occ, saving PER-FRAME predictions (the one-shot evaluation
amodal_dik_eval.py stored only per-subject aggregates). Pre-registered K1-K7 (dkocc_report.json) are NOT recomputed or replaced.
Consistency check: re-scoring each model with amodal_dik_eval.score must reproduce dkocc_results.json (max |diff| reported).
Output: research/amodal_occlusion_20261104/dkocc/preds/<name>.npy (N x 5 float32, params in the 640x480 output frame), preds/check.json
Resumable: existing .npy files are skipped.
"""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2
from amodal_dik_eval import DS, C, score
D = M.OUT / 'dkocc'; PD = D / 'preds'

def main():
    PD.mkdir(exist_ok=True); R = json.loads((D / 'dkocc_results.json').read_text(encoding='utf8')); F = json.loads((M.OUT / 'final_freeze.json').read_text(encoding='utf8'))
    ds = DS(); mz = np.load(C / 'meta.npz'); m = {k: mz[k] for k in mz.files}; idx = np.arange(len(ds)); chk = {}
    jobs = [('ellseg_all_zeroshot', None)] + [(n, n) for n in F['runs']]
    for name, run in jobs:
        p = PD / f'{name}.npy'
        if not p.exists():
            if run is None: net = M2.EllSegNet().cuda(); kind = 'ellseg'
            else:
                arm = json.loads((M.OUT / 'runs' / run / 'complete.json').read_text(encoding='utf8'))['arm']; kind = 'ellseg' if arm.startswith('ellseg') else 'unet'
                net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / run / 'best.pt', weights_only=True))
            P = M2.predict2(net, ds, idx, kind)['pupil'].astype(np.float32); del net; torch.cuda.empty_cache(); np.save(p, P)
        P = np.load(p); s = score(P, m)
        d = max(abs(s[c]['subjects'][t][q] - R[name][c]['subjects'][t][q]) for c in R[name] for t in R[name][c]['subjects'] for q in ['absdiam', 'bias', 'C5', 'C10'])
        chk[name] = float(d); print(name, 'max |diff| vs one-shot results', round(d, 6), flush=True)
    (PD / 'check.json').write_text(json.dumps(dict(max_abs_diff=chk, overall=max(chk.values())), indent=1), encoding='utf8'); print('done', flush=True)

if __name__ == '__main__':
    main()
