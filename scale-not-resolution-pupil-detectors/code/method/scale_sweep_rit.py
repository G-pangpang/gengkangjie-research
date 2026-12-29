"""Controlled scale sweep on the second backbone (author RITnet), identical conditions / frame sets /
metrics as scale_sweep.py.  On OpenEDS the appearance is in-domain for RITnet, so only geometry varies.
Pre-registered extension (written after the 3DeepVOG sweep was scored, before any RITnet sweep output)."""
import common
import json, time, hashlib, sys
from pathlib import Path
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import phase0_predict as PP
import mh_canon as MH
import scale_sweep as S
import backbone_ritnet as BR
OUT = S.OUT / 'ritnet'


def job(ds):
    torch.set_num_threads(2)
    dest = OUT / f'{ds}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    idx = S.eval_set(ds); want = set(idx.tolist()); c, _, _ = S.gt_native(ds)
    b = BR.RITnet(); m = MH.MHCanon(b, BR.source_scale(b)['median']); t = time.time()
    keys = ['centre', 'found', 'found_pupil', 'centre3', 'pv3', 'conf3', 'pick', 'found_h0', 'found_h1', 'pv_h1', 'centre_h1', 'forwards']
    acc = {k: [] for k in keys + ['gt']}; n = 0
    for i, im in enumerate(PP.frames(ds)):
        if i not in want: continue
        for kind, k in S.CONDS:
            x, g = S.transform(im, c[i], kind, k); r = m(x)
            for kk in keys: acc[kk].append(r[kk])
            acc['gt'].append(g)
        n += 1
        if n % 100 == 0: print('RSWEEP', ds, n, len(idx), round(time.time() - t), flush=True)
    arr = {k: np.array(v).reshape(len(idx), len(S.CONDS), *np.array(v).shape[1:]) for k, v in acc.items()}
    np.savez_compressed(dest, idx=idx, conds=np.array([f'{a}{b}' for a, b in S.CONDS]), **arr)
    print('RSWEEP_DONE', ds, round(time.time() - t), flush=True); return str(dest)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf8')
    H = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    spec = dict(date='2026-11-05', status='extension of scale_sweep_protocol.json to backbone RITnet; written before any RITnet sweep output; development data',
                backbone='author RITnet (OpenEDS-2019 trained); OpenEDS appearance in-domain, ExCuSe cross-domain', d_src='ritnet_source_scale.json',
                conditions=S.CONDS, hypotheses='Ha, Hb, Hc exactly as in scale_sweep_protocol.json', code_sha256={n: H(Path(__file__).parent / n) for n in ['scale_sweep_rit.py', 'scale_sweep.py', 'backbone_ritnet.py', 'mh_canon.py']})
    f = OUT / 'protocol.json'; OUT.mkdir(parents=True, exist_ok=True)
    if f.exists(): assert json.loads(f.read_text(encoding='utf8')) == json.loads(json.dumps(spec))
    else: common.dump(f, spec)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(job, ds): ds for ds in S.DATASETS}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('RSWEEP_ALL_DONE', flush=True)
