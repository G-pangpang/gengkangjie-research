"""Phase-1 controlled scale sweep (development data; design pre-registered in scale_sweep_protocol.json).

Same images, synthetic camera changes with exactly known ground-truth mapping:
  FOV axis  f in FOV:  canvas size unchanged.  f<1: image shrunk by f (INTER_AREA) and pasted in the
                       centre of a canvas filled with the image median (wider field of view, fewer pupil
                       pixels).  f>1: image enlarged by f (INTER_LINEAR), centre crop (narrower FOV).
  RES axis  r in RES:  whole image downsampled by r (INTER_AREA): same field of view, fewer pixels.
                       Under letterbox the network view of a RES image has the SAME pupil view-scale as
                       r=1 (only blur), so RES isolates resolution while FOV changes view-scale + resolution.
Methods (all from one frozen MH-Canon v1.0 call): H0 legacy, H1 letterbox, A, B, MH-Canon.
Errors are reported in ORIGINAL-image pixels (error / k) and relative to the GT pupil diameter (OpenEDS).
"""
import common
import sys, json, time, argparse, hashlib
from pathlib import Path
import numpy as np, cv2, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import phase0_predict as PP
import mh_canon as MH
import backbones as BB
import mh_run as R
OUT = R.OUT1 / 'scale_sweep'
FOV = [0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
RES = [0.25, 0.35, 0.5]
CONDS = [('fov', f) for f in FOV] + [('res', r) for r in RES]
DATASETS = ['openeds', 'excuse']
MODELS = ['original', 'replay_s0']
STRIDE = 4


def gt_native(ds):
    """GT centres in native pixels and a validity mask (labels: evaluation / fixed eval-set definition only)."""
    if ds == 'openeds':
        ref = np.load(common.ROOT / 'research/p1_confirmation_20261103/openeds/references.npz')
        D = 2 * np.sqrt(np.maximum(ref['pupil_area'], 0) / np.pi)
        return ref['centers'].astype(float), ref['pupil_area'] > 0, D
    import phase0_eval as E
    ref, sub, sensor = E.R.V.cohort(ds)
    sh = E.load('original', ds)['shapes']; W = sh[:, 1].astype(float)
    sc = 640 / W   # non-square 4:3 sets: canonical = (x+.5)*640/W - .5
    c = (ref['centers'] + .5) / sc[:, None] - .5
    return c, ref['valid'].astype(bool), np.full(len(c), np.nan)


def transform(im, c, kind, k):
    H, W = im.shape
    if kind == 'res':
        w, h = max(1, round(W * k)), max(1, round(H * k))
        out = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        return out, (c + .5) * np.array([w / W, h / H]) - .5
    if k == 1.0:
        return im.copy(), c.copy()
    w, h = max(1, round(W * k)), max(1, round(H * k))
    if k < 1:
        small = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        canvas = np.full_like(im, int(np.median(im)))
        x0, y0 = (W - w) // 2, (H - h) // 2
        canvas[y0:y0 + h, x0:x0 + w] = small
        return canvas, (c + .5) * np.array([w / W, h / H]) - .5 + np.array([x0, y0])
    big = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    x0, y0 = (w - W) // 2, (h - H) // 2
    return np.ascontiguousarray(big[y0:y0 + H, x0:x0 + W]), (c + .5) * np.array([w / W, h / H]) - .5 - np.array([x0, y0])


def eval_set(ds):
    """Fixed before prediction: every STRIDE-th valid frame whose GT centre stays >=5% of the
    image size away from the border at the strongest zoom-in (f=2), so all conditions share one frame set."""
    c, valid, D = gt_native(ds)
    sh = np.load(common.OUT / 'preds' / 'original' / f'{ds}.npz')['shapes']
    idx = []
    for i in range(0, len(c), STRIDE):
        if not valid[i]: continue
        H, W = sh[i]; cz = (c[i] + .5) * 2 - .5 - np.array([(2 * W - W) // 2, (2 * H - H) // 2])
        if (cz[0] >= .05 * W) and (cz[0] <= .95 * W) and (cz[1] >= .05 * H) and (cz[1] <= .95 * H): idx.append(i)
    return np.array(idx)


def job(model, ds):
    torch.set_num_threads(2)
    dest = OUT / model / f'{ds}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    idx = eval_set(ds); want = set(idx.tolist()); c, _, _ = gt_native(ds)
    m = MH.MHCanon(BB.DeepVOG(model), R.d_src()); t = time.time()
    keys = ['centre', 'found', 'found_pupil', 'centre3', 'pv3', 'conf3', 'pick', 'found_h0', 'found_h1', 'pv_h1', 'centre_h1', 'forwards']
    acc = {k: [] for k in keys + ['gt']}; n = 0
    for i, im in enumerate(PP.frames(ds)):
        if i not in want: continue
        for kind, k in CONDS:
            x, g = transform(im, c[i], kind, k); r = m(x)
            for kk in keys: acc[kk].append(r[kk])
            acc['gt'].append(g)
        n += 1
        if n % 100 == 0: print('SWEEP', model, ds, n, len(idx), round(time.time() - t), flush=True)
    arr = {k: np.array(v).reshape(len(idx), len(CONDS), *np.array(v).shape[1:]) for k, v in acc.items()}
    np.savez_compressed(dest, idx=idx, conds=np.array([f'{a}{b}' for a, b in CONDS]), **arr)
    print('SWEEP_DONE', model, ds, round(time.time() - t), flush=True); return str(dest)


def protocol():
    H = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    spec = dict(date='2026-11-04', status='pre-registered before any sweep prediction; development data (OpenEDS, ExCuSe seen in Phase 0)',
                conditions=CONDS, datasets=DATASETS, models=MODELS, stride=STRIDE, eval_set='every 4th valid frame whose GT centre stays >=5% inside the frame at f=2 (labels define the frame set only, identical for every method/condition)',
                fill='zoom-out canvas filled with the image median grey', metrics=['detection rate (method acceptance flag)', 'C5_orig: error/k <= 5 original px (misses count as failures)', 'C2_orig', 'OpenEDS: error/(k*D_gt) <= 0.1'],
                hypotheses={'Ha': 'H0 and H1 C5_orig drop as f decreases below 1 (view-scale sensitivity of the fixed-input backbone)',
                            'Hb': 'MH-Canon loses less than half of the H1 drop between f=1 and f=0.5 (both models, both datasets)',
                            'Hc': 'at matched pupil pixel size, MH-Canon on the FOV axis is within 5pp of H1 on the RES axis (MH removes the view-scale component, leaving resolution)'},
                code_sha256={n: H(Path(__file__).parent / n) for n in ['scale_sweep.py', 'mh_canon.py', 'backbones.py']})
    f = OUT / 'scale_sweep_protocol.json'; OUT.mkdir(parents=True, exist_ok=True)
    if f.exists(): assert json.loads(f.read_text(encoding='utf8')) == json.loads(json.dumps(spec)), 'sweep protocol changed'
    else: common.dump(f, spec)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--preview', action='store_true'); a = ap.parse_args()
    if a.preview:   # write a few transformed views for visual QA (no prediction)
        (OUT / 'qa').mkdir(parents=True, exist_ok=True)
        for ds in DATASETS:
            c, _, _ = gt_native(ds); i0 = int(eval_set(ds)[3])
            for i, im in enumerate(PP.frames(ds)):
                if i != i0: continue
                for kind, k in CONDS:
                    x, g = transform(im, c[i], kind, k); v = cv2.cvtColor(x, cv2.COLOR_GRAY2BGR); cv2.circle(v, tuple(int(round(t)) for t in g), 3, (0, 0, 255), -1)
                    cv2.imencode('.png', v)[1].tofile(str(OUT / 'qa' / f'{ds}_{kind}{k}.png'))
                break
        return
    protocol()
    jobs = [(m, ds) for ds in DATASETS for m in MODELS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(job, m, ds): (m, ds) for m, ds in jobs}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('SWEEP_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
