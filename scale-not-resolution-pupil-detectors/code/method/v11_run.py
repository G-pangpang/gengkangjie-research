"""Run MH-Canon v1.1-dev on development data only (labels never read here).

  python v11_run.py --what dev   --backbones original replay_s0 ritnet [--workers 3]
  python v11_run.py --what sweep --backbones original replay_s0 ritnet
  python v11_run.py --what smoke                                   (first 20 frames of OpenEDS + ExCuSe, original)

Outputs: research/v11_dev_20261111/{dev,sweep}/<variant>/<backbone>/<dataset>.npz
Dev sets and strides mirror Phase 1 (mh_run / rit_run); MRL is strided by 3 for every backbone here (v1.0 comparisons
use the same stride). Sweep frames/conditions are scale_sweep.eval_set / CONDS (identical to the v1.0 sweep).
"""
import common
import sys, time, json, argparse
from pathlib import Path
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import phase0_predict as PP
import mh_canon_v11 as V
import mh_run as MR
import scale_sweep as S

OUT = common.ROOT / 'research' / 'v11_dev_20261111'
DEV = ['openeds', 'neepu_halves', 'popeye', 'closed', 'excuse', 'else', 'meye', 'itmo', 'meyelens', 'pupilnet', 'mrl']
MRL_STRIDE = 3


def make(backbone, variant='v11'):
    if backbone == 'ritnet':
        import backbone_ritnet as BR
        b = BR.RITnet(); d = BR.source_scale(b)['median']
    else:
        import backbones as BB
        b = BB.DeepVOG(backbone); d = MR.d_src()
    kw = VARIANTS[variant] if variant in VARIANTS else json.loads(variant.split(':', 1)[1])
    return V.MHCanonV11(b, d, **kw)


VARIANTS = {'v11': {}, 'v11b': {'h1_candidate': False}}   # v11b: see mh_canon_v11.V11 comment (2026-11-11)


def dev_job(backbone, ds, variant='v11', limit=None):
    torch.set_num_threads(2)
    dest = OUT / ('smoke' if limit else 'dev') / variant.split(':')[0] / backbone / f'{ds}.npz'
    if dest.exists() and not limit: return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    m = make(backbone, variant); acc = {k: [] for k in V.MHCanonV11.FIELDS}; idx = []; shapes = []; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if limit is not None and len(idx) >= limit: break
        if ds == 'mrl' and i % MRL_STRIDE: continue
        r = m(im); idx.append(i); shapes.append(im.shape)
        for k in acc: acc[k].append(r[k])
        if len(idx) % 1000 == 0: print('V11', backbone, ds, len(idx), round(time.time() - t), flush=True)
    np.savez_compressed(dest, idx=np.array(idx), shapes=np.array(shapes), seconds=time.time() - t, **{k: np.array(v) for k, v in acc.items()})
    print('V11_DONE', backbone, ds, len(idx), round(time.time() - t), flush=True); return str(dest)


def sweep_job(backbone, ds, variant='v11'):
    torch.set_num_threads(2)
    dest = OUT / 'sweep' / variant.split(':')[0] / backbone / f'{ds}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    idx = S.eval_set(ds); want = set(idx.tolist()); c, _, _ = S.gt_native(ds)
    m = make(backbone, variant); keys = ['centre', 'found', 'found_any', 'found_pupil', 'pick', 'forwards', 'found_h0', 'centre_h0', 'pv_h0', 'found_h1', 'centre_h1', 'pv_h1', 'used_fallback']
    acc = {k: [] for k in keys + ['gt']}; n = 0; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if i not in want: continue
        for kind, k in S.CONDS:
            x, g = S.transform(im, c[i], kind, k); r = m(x)
            for kk in keys: acc[kk].append(r[kk])
            acc['gt'].append(g)
        n += 1
        if n % 100 == 0: print('V11SWEEP', backbone, ds, n, len(idx), round(time.time() - t), flush=True)
    arr = {k: np.array(v).reshape(len(idx), len(S.CONDS), *np.array(v).shape[1:]) for k, v in acc.items()}
    np.savez_compressed(dest, idx=idx, conds=np.array([f'{a}{b}' for a, b in S.CONDS]), seconds=time.time() - t, **arr)
    print('V11SWEEP_DONE', backbone, ds, round(time.time() - t), flush=True); return str(dest)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--what', required=True, choices=['dev', 'sweep', 'smoke'])
    ap.add_argument('--backbones', nargs='*', default=['original']); ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--variant', default='v11'); ap.add_argument('--workers', type=int, default=3); a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    if a.what == 'smoke':
        for ds in ['openeds', 'excuse']: print(dev_job('original', ds, a.variant, limit=20))
        return
    if a.what == 'dev': jobs = [(dev_job, b, ds) for ds in (a.datasets or DEV) for b in a.backbones]
    else: jobs = [(sweep_job, b, ds) for ds in (a.datasets or S.DATASETS) for b in a.backbones]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(fn, b, ds, a.variant): (b, ds) for fn, b, ds in jobs}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('V11_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
