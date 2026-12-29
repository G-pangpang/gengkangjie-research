"""Environment check before any new evaluation: re-run four frozen models on the archived SE-Occ frame cache and compare with the
archived per-frame predictions. Produces no manuscript number. Usage: python rev6_check.py"""
import json, time, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev6_common as C
import amodal_train as M
ims = np.load(M.ROOT / 'data/cache/swifteye/images.npy', mmap_mode='r'); res = {}
for name in ['tts_s0', 'modal_s0', 'ellseg_tts_s0', 'ellseg_zs']:
    P = C.predict_run(name, ims); Q = np.load(M.OUT / 'swifteye' / 'preds' / f'{name}.npy')
    d = np.abs(P[:, :3] - Q[:, :3]); fin = np.isfinite(d).all(1)
    res[name] = dict(n=int(len(P)), max_abs_centre_px=float(d[fin, :2].max()), max_abs_logr=float(d[fin, 2].max()), median_abs_logr=float(np.median(d[fin, 2])),
                     share_logr_within_0p01=float(np.mean(d[fin, 2] < 0.01)))
    print(name, res[name], flush=True)
import torch
res['env'] = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(0), written=time.strftime('%Y-%m-%d %H:%M:%S'))
json.dump(res, open(C.REV6 / 'env_check.json', 'w'), indent=1); print('done 1/1')
