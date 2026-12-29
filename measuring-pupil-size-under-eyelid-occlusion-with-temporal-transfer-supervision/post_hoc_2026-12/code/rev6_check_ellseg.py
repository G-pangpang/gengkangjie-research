"""Follow-up to rev6_check.py: characterise the few EllSeg-family frames that differ from the archived SE-Occ predictions
(missing-detection sentinel flips vs numerical differences). Produces no manuscript number."""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev6_common as C
import amodal_train as M
ims = np.load(M.ROOT / 'data/cache/swifteye/images.npy', mmap_mode='r'); res = {}
for name in ['ellseg_tts_s0', 'ellseg_zs']:
    P = C.predict_run(name, ims); Q = np.load(M.OUT / 'swifteye' / 'preds' / f'{name}.npy')
    mp, mq = P[:, 0] < -500, Q[:, 0] < -500
    both = ~mp & ~mq; d = np.abs(P[both, :3] - Q[both, :3])
    big = d[:, 2] >= 0.01
    res[name] = dict(n=int(len(P)), miss_new=int(mp.sum()), miss_archive=int(mq.sum()), miss_both=int((mp & mq).sum()),
                     miss_only_new=int((mp & ~mq).sum()), miss_only_archive=int((~mp & mq).sum()),
                     both_detected=int(both.sum()), n_logr_ge_0p01=int(big.sum()),
                     max_abs_logr_both=float(d[:, 2].max()), max_abs_centre_both=float(d[:, :2].max()),
                     p999_abs_logr_both=float(np.quantile(d[:, 2], 0.999)),
                     median_signed_logr_diff=float(np.median(P[both, 2] - Q[both, 2])),
                     mean_signed_logr_diff=float(np.mean(P[both, 2] - Q[both, 2])))
    print(name, res[name], flush=True)
json.dump(res, open(C.REV6 / 'env_check_ellseg_diag.json', 'w'), indent=1); print('done 1/1')
