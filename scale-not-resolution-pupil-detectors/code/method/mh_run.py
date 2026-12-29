"""Phase-1: run frozen MH-Canon v1.0 on all development datasets (labels never read here)."""
import common
import sys, time, json, argparse
from pathlib import Path
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import phase0_predict as PP
import mh_canon as MH
import backbones as BB
OUT1 = common.ROOT / 'research' / 'v2_phase1_20261104'
DATASETS = ['openeds', 'neepu_halves', 'popeye', 'closed'] + [d for d in PP.HIST if d != 'mrl'] + ['mrl']
MODELS = ['original', 'half_s0', 'replay_s0', 'replay_s1', 'replay_s2']


def d_src():
    return json.loads((common.OUT / 'source_scale.json').read_text(encoding='utf8'))['median']


def run(model, ds, limit=None, dest=None):
    torch.set_num_threads(2)
    dest = dest or OUT1 / 'mh' / model / f'{ds}.npz'
    if dest.exists() and limit is None: return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    m = MH.MHCanon(BB.DeepVOG(model), d_src()); acc = {k: [] for k in MH.MHCanon.FIELDS}; t = time.time(); shapes = []
    for i, im in enumerate(PP.frames(ds)):
        if limit is not None and i >= limit: break
        r = m(im)
        for k in acc: acc[k].append(r[k])
        shapes.append(im.shape)
        if (i + 1) % 1000 == 0: print('MH', model, ds, i + 1, round(time.time() - t), flush=True)
    np.savez_compressed(dest, shapes=np.array(shapes), seconds=time.time() - t, **{k: np.array(v) for k, v in acc.items()})
    print('MH_DONE', model, ds, len(shapes), round(time.time() - t), flush=True); return str(dest)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--models', nargs='*', default=MODELS); ap.add_argument('--datasets', nargs='*', default=DATASETS)
    ap.add_argument('--workers', type=int, default=3); ap.add_argument('--limit', type=int); a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    jobs = [(m, ds) for ds in a.datasets for m in a.models]
    if a.limit:
        for m, ds in jobs: run(m, ds, a.limit, OUT1 / 'check' / m / f'{ds}_first{a.limit}.npz')
        return
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(run, m, ds): (m, ds) for m, ds in jobs}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('MH_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
