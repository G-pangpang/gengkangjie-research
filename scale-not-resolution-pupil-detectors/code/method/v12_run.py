"""Run MH-Canon v1.2-dev (variants a/b/c + ms_seed reference) on development data only (labels never read here).

  python v12_run.py --what dev   --backbone original|ritnet [--datasets ...] [--threads 4]
  python v12_run.py --what sweep --backbone original|ritnet
  python v12_run.py --what smoke --backbone original|ritnet          (first 20 frames of OpenEDS + ExCuSe)

Outputs: research/v12_dev_20261124/{dev,sweep,smoke}/<backbone>/<dataset>.npz with keys '<method>__<field>'.
Dev sets, MRL stride and sweep frames mirror v11_run (sweep: field-of-view axis only, as the post hoc baselines).
Processes run one backbone each, sequentially over data sets.
"""
import common
import time, json, argparse
import numpy as np, torch
import phase0_predict as PP
import mh_canon_v12 as V
import mh_run as MR
import scale_sweep as S

OUT = common.ROOT / 'research' / 'v12_dev_20261124'
DEV = ['openeds', 'neepu_halves', 'popeye', 'closed', 'excuse', 'else', 'meye', 'itmo', 'meyelens', 'pupilnet', 'mrl']
MRL_STRIDE = 3
METHODS = list(V.VARIANTS) + ['ms_seed']
FIELDS = ['found', 'found_any', 'found_fallback', 'centre', 'axes', 'conf', 'pick', 'pick_scale', 'forwards', 'used_fallback', 'n_cons', 'src_scale']


def make(backbone):
    if backbone == 'ritnet':
        import backbone_ritnet as BR
        b = BR.RITnet(); d = BR.source_scale(b)['median']
    else:
        import backbones as BB
        b = BB.DeepVOG(backbone); d = MR.d_src()
    return V.MHCanonV12(b, d, with_ms=True), d


def code_sha():
    import hashlib
    here = common.ROOT / 'experiments' / 'v2_geometry_consistency'
    return json.dumps({n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in
                       ['v12_run.py', 'mh_canon_v12.py', 'mh_canon_v11.py', 'mh_canon.py', 'backbones.py', 'backbone_ritnet.py', 'scale_sweep.py']})


def pack(rs):
    return {f'{m}__{k}': np.array([np.asarray(r[m][k], np.float64) if k in ('centre', 'axes') else r[m][k] for r in rs]) for m in METHODS for k in FIELDS}


def dev_job(m, d, backbone, ds, limit=None):
    dest = OUT / ('smoke' if limit else 'dev') / backbone / f'{ds}.npz'
    if dest.exists() and not limit: return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True); rs = []; idx = []; shapes = []; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if limit is not None and len(idx) >= limit: break
        if ds == 'mrl' and i % MRL_STRIDE: continue
        rs.append(m(im)); idx.append(i); shapes.append(im.shape)
        if len(idx) % 1000 == 0: print('V12', backbone, ds, len(idx), round(time.time() - t), flush=True)
    np.savez_compressed(dest, idx=np.array(idx), shapes=np.array(shapes), seconds=time.time() - t, d_src=d, code_sha256=code_sha(), **pack(rs))
    print('V12_DONE', backbone, ds, len(idx), round(time.time() - t), flush=True); return str(dest)


def sweep_job(m, d, backbone, ds):
    dest = OUT / 'sweep' / backbone / f'{ds}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    idx = S.eval_set(ds); want = set(idx.tolist()); c, _, _ = S.gt_native(ds); conds = [(a, k) for a, k in S.CONDS if a == 'fov']
    rs, gts = [], []; n = 0; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if i not in want: continue
        for kind, k in conds:
            x, g = S.transform(im, c[i], kind, k); rs.append(m(x)); gts.append(g)
        n += 1
        if n % 100 == 0: print('V12SWEEP', backbone, ds, n, len(idx), round(time.time() - t), flush=True)
        if n >= len(idx): break
    arr = {k: v.reshape(len(idx), len(conds), *v.shape[1:]) for k, v in pack(rs).items()}
    np.savez_compressed(dest, idx=idx, conds=np.array([f'{a}{k}' for a, k in conds]), gt=np.array(gts).reshape(len(idx), len(conds), 2),
                        seconds=time.time() - t, d_src=d, code_sha256=code_sha(), **arr)
    print('V12SWEEP_DONE', backbone, ds, round(time.time() - t), flush=True); return str(dest)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--what', required=True, choices=['dev', 'sweep', 'smoke', 'all'])
    ap.add_argument('--backbone', required=True, choices=['original', 'ritnet']); ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--threads', type=int, default=4); a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.backends.cudnn.benchmark = False
    print('TORCH', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', a.backbone, flush=True)
    m, d = make(a.backbone)
    if a.what == 'smoke':
        for ds in ['openeds', 'excuse']: print('SAVED', dev_job(m, d, a.backbone, ds, limit=20), flush=True)
        return
    if a.what in ('sweep', 'all'):
        for ds in (a.datasets or S.DATASETS): print('SAVED', sweep_job(m, d, a.backbone, ds), flush=True)
    if a.what in ('dev', 'all'):
        for ds in (a.datasets or DEV): print('SAVED', dev_job(m, d, a.backbone, ds), flush=True)
    print('V12_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
