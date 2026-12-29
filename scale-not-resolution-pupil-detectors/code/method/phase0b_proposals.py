"""Phase-0b: second proposal for consistency-based proposal selection.

Proposal A (already saved): pass-1 = letterbox (g1) -> g2 crop -> 7 ESC views.
Proposal B (this script):   pass-1 = legacy anisotropic g0 output -> same g2 crop rule -> same 7 ESC views.
Selection between A and B is done offline by the label-free ESC score.
Saved arrays use indices: 0 = g2 view from proposal B, 1..7 = ESC views.
"""
import common
import sys, time, argparse
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import phase0_predict as PP
OUT = common.OUT / 'preds_b'


def image(R, im, prev):
    """prev: saved row of phase-0 (found, pv, ell, scale) for this image."""
    H, W = im.shape; n = 8
    found = np.zeros(n, bool); pv = np.zeros(n, bool); conf = np.full(n, np.nan); ell = np.full((n, 4), np.nan); scale = np.full(n, np.nan)
    pv0, e0 = prev
    if not pv0 or not np.isfinite(e0).all():
        return found, pv, conf, ell, scale
    s1 = PP.lb_params(H, W)[0]
    d0 = float(np.max(e0[2:4])); s2 = R.d_src / max(d0, 1e-3); s2 = min(max(s2, s1), max(PP.MAX_UP, s1))
    c0 = e0[:2]
    ux, uy = PP.crop_params(H, W, c0, s2); prm = (s2, s2, ux, uy)
    f, p, c, e = R.run(PP.make_view(im, *prm)); found[0], pv[0], conf[0] = f, p, c; scale[0] = s2
    if p: ell[0] = PP.back(e[:4], *prm)
    c2 = ell[0, :2] if p and np.isfinite(ell[0, :2]).all() else c0
    u0x, u0y = PP.crop_params(H, W, c2, s2, clamp=False); cw = PP.VW / s2
    views = [(s2, u0x + PP.SHIFT * cw, u0y, False), (s2, u0x - PP.SHIFT * cw, u0y, False), (s2, u0x, u0y + PP.SHIFT * cw, False), (s2, u0x, u0y - PP.SHIFT * cw, False)]
    for zf in PP.ZOOM:
        sz = s2 * zf; zx, zy = PP.crop_params(H, W, c2, sz, clamp=False); views.append((sz, zx, zy, False))
    views.append((s2, u0x, u0y, True))
    for k, (sv, vx, vy, fl) in enumerate(views):
        prm = (sv, sv, vx, vy); f, p, c, e = R.run(PP.make_view(im, *prm, flip=fl)); found[1 + k], pv[1 + k], conf[1 + k] = f, p, c; scale[1 + k] = sv
        if p: ell[1 + k] = PP.back(e[:4], *prm, flip=fl)
    return found, pv, conf, ell, scale


def job(model, ds, d_src):
    torch.set_num_threads(2)
    dest = OUT / model / f'{ds}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = common.OUT / 'preds' / model / f'{ds}.npz'
    prev = np.load(src) if src.exists() else None   # otherwise recompute legacy g0 (deterministic, identical)
    R = PP.Runner(model, d_src); acc = {k: [] for k in ['found', 'pupilvalid', 'conf', 'ellipse', 'scale']}; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if not PP.esc_frame(ds, i):
            out = (np.zeros(8, bool), np.zeros(8, bool), np.full(8, np.nan), np.full((8, 4), np.nan), np.full(8, np.nan))
        else:
            if prev is not None: g0 = (bool(prev['pupilvalid'][i, 0]), prev['ellipse'][i, 0])
            else:
                r = R.de.detect(im); g0 = (bool(r['pupilvalid']), np.asarray(r['ellipse'][:4], np.float64))
            out = image(R, im, g0)
        for k, v in zip(acc, out): acc[k].append(v)
        if (i + 1) % 1000 == 0: print('P0B', model, ds, i + 1, round(time.time() - t), flush=True)
    np.savez_compressed(dest, **{k: np.array(v) for k, v in acc.items()})
    print('P0B_DONE', model, ds, round(time.time() - t), flush=True); return str(dest)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('datasets', nargs='+'); ap.add_argument('--workers', type=int, default=1); a = ap.parse_args()
    d_src = PP.source_scale()['median']
    jobs = [(m, ds) for ds in a.datasets for m in ['original', 'replay_s0']]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for fut in as_completed([pool.submit(job, m, ds, d_src) for m, ds in jobs]): print('SAVED', fut.result(), flush=True)


if __name__ == '__main__':
    main()
