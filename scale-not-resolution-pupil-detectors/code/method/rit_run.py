"""MH-Canon v1.0 (unchanged rule, unchanged max_up) on the author RITnet backbone. Labels never read."""
import common
import sys, time, argparse
import numpy as np, torch
import phase0_predict as PP
import mh_canon as MH
import mh_run as MR
import backbone_ritnet as BR
OUT = MR.OUT1 / 'mh_ritnet' / 'ritnet'
DATASETS = ['neepu_halves', 'excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens', 'popeye', 'closed', 'mrl', 'openeds']


def run(ds, limit=None):
    torch.set_num_threads(2)
    dest = OUT / f'{ds}.npz' if limit is None else OUT.parent / 'check' / f'{ds}_first{limit}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    b = BR.RITnet(); m = MH.MHCanon(b, BR.source_scale(b)['median']); acc = {k: [] for k in MH.MHCanon.FIELDS}; idx = []; shapes = []; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if limit is not None and len(idx) >= limit: break
        if ds == 'mrl' and i % 3: continue
        r = m(im); idx.append(i); shapes.append(im.shape)
        for k in acc: acc[k].append(r[k])
        if len(idx) % 1000 == 0: print('RIT', ds, len(idx), round(time.time() - t), flush=True)
    np.savez_compressed(dest, idx=np.array(idx), shapes=np.array(shapes), seconds=time.time() - t, **{k: np.array(v) for k, v in acc.items()})
    print('RIT_DONE', ds, len(idx), round(time.time() - t), flush=True); return str(dest)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--datasets', nargs='*', default=DATASETS); ap.add_argument('--limit', type=int); ap.add_argument('--workers', type=int, default=2); a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf8')
    if a.limit:
        for ds in a.datasets: run(ds, a.limit)
    else:
        BR.source_scale()
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futs = {pool.submit(run, ds): ds for ds in a.datasets}
            for fut in as_completed(futs):
                try: print('SAVED', fut.result(), flush=True)
                except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
        print('RIT_ALL_DONE', flush=True)
