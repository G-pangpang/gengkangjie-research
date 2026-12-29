"""Third detector in the scale-canonicalization framework: PuRe (development data only).

Protocol: research/third_detector_pure_20261128/试验协议.md, written and hashed before any prediction of this script.
Prediction reads no labels (the sweep reuses scale_sweep's frame set and mapped ground truth, identical for every method).
Every image gets one PuRe call on the whole image (H0) and seven calls on 320x240 views rendered around the H0 centre:
  L0.6 L1.7 L2.9 L4.9   exhaustive ladder, zoom x s1 (s1 = scale that fits the whole image into 320x240)
  G1 G3                 size-guided, s = m * D_SRC / H0 major axis (only when H0 is valid)
  F3                    fixed re-crop, 3 x s1
All raw candidates are stored; arbitration and scoring are in pure_canon_eval.py.
  python pure_canon.py smoke
  python pure_canon.py run [--workers 3]
"""
import common
import pure_env as PE
import sys, json, time, argparse, hashlib
from pathlib import Path
import numpy as np, cv2
from concurrent.futures import ProcessPoolExecutor, as_completed
import phase0_predict as PP
import pure_baseline as PB
import scale_sweep as SS

OUT = common.ROOT / 'research' / 'third_detector_pure_20261128'
VW, VH = 320, 240
DIAG = float(np.hypot(VW, VH))
D_MIN = (2 * DIAG / 3) * (2.0 / 27.6); D_MAX = DIAG * (8.0 / 27.6); D_SRC = float(np.sqrt(D_MIN * D_MAX))   # PuRe::estimateParameters
LADDER = [0.6, 1.7, 2.9, 4.9]; RUNGS = [1, 3]; FIXED = 3.0; S_MAX = 6.0; FLOOR = 0.5
VIEWS = [f'L{z}' for z in LADDER] + [f'G{m}' for m in RUNGS] + ['F3']
DATASETS = list(PB.DATASETS)


def H(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hashes(): return {n: H(Path(__file__).parent / n) for n in ['pure_canon.py', 'pure_canon_eval.py', 'pure_env.py', 'pure_baseline.py', 'phase0_predict.py', 'scale_sweep.py']}


def render(im, cx, cy, s):
    """View pixel u = s * (x + .5 - x0) - .5 with (cx, cy) at the view centre; median fill; INTER_AREA pre-shrink when s < .75."""
    Hh, W = im.shape; med = int(np.median(im)); x0 = cx + .5 - VW / (2 * s); y0 = cy + .5 - VH / (2 * s)
    if s < .75:
        w, h = max(1, round(W * s)), max(1, round(Hh * s)); src = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA); ax, ay = s * W / w, s * Hh / h
    else:
        src = im; ax = ay = s
    M = np.array([[ax, 0, ax * .5 - s * x0 - .5], [0, ay, ay * .5 - s * y0 - .5]], np.float64)
    return cv2.warpAffine(src, M, (VW, VH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=med), x0, y0


def pure(det, im):
    p = det.run(np.ascontiguousarray(im)); return np.array(p.center, float), np.array(p.size, float), float(p.confidence)


def h0(det, im):
    """PuRe on the whole image; acceptance 'any' and half-pixel fix exactly as pure_eval.found_centre."""
    Hh, W = im.shape; c, sz, conf = pure(det, im); s = PB.internal_scale('PuRe', Hh, W)
    ok = bool((sz > 0).all() and (c > 0).all()); c = c + (.5 / s - .5)
    ok = ok and bool(np.isfinite(c).all() and -.5 <= c[0] <= W - .5 and -.5 <= c[1] <= Hh - .5)
    return ok, c, float(sz.max()), conf


def view(det, im, cx, cy, s):
    Hh, W = im.shape; v, x0, y0 = render(im, cx, cy, s); c, sz, conf = pure(det, v)
    ok = bool((sz > 0).all() and (c > 0).all() and np.isfinite(c).all() and -.5 <= c[0] <= VW - .5 and -.5 <= c[1] <= VH - .5)
    n = np.array([(c[0] + .5) / s + x0 - .5, (c[1] + .5) / s + y0 - .5])
    ok = ok and bool(np.isfinite(n).all() and -.5 <= n[0] <= W - .5 and -.5 <= n[1] <= Hh - .5)
    return ok, n, float(sz.max()) / s, conf


def scales(Hh, W, ok0, d0):
    s1 = min(VW / W, VH / Hh); out = [min(z * s1, S_MAX) for z in LADDER]
    out += [float(np.clip(m * D_SRC / d0, FLOOR * s1, S_MAX)) if (ok0 and d0 > 0) else np.nan for m in RUNGS]
    return out + [min(FIXED * s1, S_MAX)]


def detect(det, im):
    Hh, W = im.shape; t = time.perf_counter(); ok0, c0, d0, f0 = h0(det, im)
    seed = c0 if ok0 else np.array([(W - 1) / 2, (Hh - 1) / 2]); sc = scales(Hh, W, ok0, d0)
    r = dict(h0_ok=ok0, h0_centre=c0, h0_d=d0, h0_conf=f0, v_ok=[], v_centre=[], v_d=[], v_conf=[], v_s=sc)
    for s in sc:
        if np.isfinite(s): ok, n, d, f = view(det, im, seed[0], seed[1], s)
        else: ok, n, d, f = False, np.array([np.nan, np.nan]), np.nan, np.nan
        r['v_ok'].append(ok); r['v_centre'].append(n); r['v_d'].append(d); r['v_conf'].append(f)
    r['ms'] = 1e3 * (time.perf_counter() - t); return r


KEYS = ['h0_ok', 'h0_centre', 'h0_d', 'h0_conf', 'v_ok', 'v_centre', 'v_d', 'v_conf', 'v_s', 'ms']


def pack(rows, prefix):
    return {k: np.array([r[k] for r in rows]).reshape(*prefix, *np.array(rows[0][k]).shape) for k in KEYS}


def dev_job(ds, limit=None):
    cv2.setNumThreads(1); dest = OUT / 'dev' / f'{ds}.npz'
    if dest.exists() and not limit: return str(dest)
    det = PB.make('pure'); rows = []; shapes = []; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if limit and i >= limit: break
        rows.append(detect(det, im)); shapes.append(im.shape)
        if (i + 1) % 2000 == 0: print('CANON', ds, i + 1, round(time.time() - t), flush=True)
    if limit: return rows
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, shapes=np.array(shapes), views=np.array(VIEWS), seconds=time.time() - t, code_sha256=json.dumps(code_hashes()), **pack(rows, (len(rows),)))
    print('CANON_DONE', ds, len(rows), round(time.time() - t), flush=True); return str(dest)


def sweep_job(ds):
    cv2.setNumThreads(1); dest = OUT / 'sweep' / f'{ds}.npz'
    if dest.exists(): return str(dest)
    idx = SS.eval_set(ds); want = set(idx.tolist()); c, _, _ = SS.gt_native(ds); det = PB.make('pure'); rows = []; gts = []; shp = []; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if i not in want: continue
        for kind, k in SS.CONDS:
            x, g = SS.transform(im, c[i], kind, k); rows.append(detect(det, x)); gts.append(g); shp.append(x.shape)
    n = len(idx); nc = len(SS.CONDS); assert len(rows) == n * nc
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, idx=idx, conds=np.array([f'{a}{b}' for a, b in SS.CONDS]), gt=np.array(gts).reshape(n, nc, 2), shapes=np.array(shp).reshape(n, nc, 2),
                        views=np.array(VIEWS), seconds=time.time() - t, code_sha256=json.dumps(code_hashes()), **pack(rows, (n, nc)))
    print('CANON_SWEEP_DONE', ds, n, round(time.time() - t), flush=True); return str(dest)


def smoke():
    print('D_MIN', round(D_MIN, 3), 'D_MAX', round(D_MAX, 3), 'D_SRC', round(D_SRC, 3), 'views', VIEWS)
    rng = np.random.default_rng(0); worst = 0.0   # geometry: a bright dot must land where the view convention says, at every scale
    for s in [0.2, 0.5, 0.74, 0.76, 1.0, 2.3, 6.0]:
        for _ in range(20):
            Hh, W = int(rng.integers(120, 700)), int(rng.integers(160, 900)); im = np.zeros((Hh, W), np.uint8)
            r = max(2, int(np.ceil(3 / s))); px, py = int(rng.integers(r + 2, W - r - 2)), int(rng.integers(r + 2, Hh - r - 2)); cv2.circle(im, (px, py), r, 255, -1)
            v, x0, y0 = render(im, px + rng.uniform(-5, 5), py + rng.uniform(-5, 5), s); ys, xs = np.nonzero(v > 127)
            if len(xs) == 0: continue
            u = np.array([np.average(xs, weights=v[ys, xs].astype(float)), np.average(ys, weights=v[ys, xs].astype(float))])
            back = np.array([(u[0] + .5) / s + x0 - .5, (u[1] + .5) / s + y0 - .5]); worst = max(worst, float(np.abs(back - [px, py]).max()) * min(s, 1.0))
    print('GEOMETRY worst error (view px or native px, the smaller unit)', round(worst, 3)); assert worst < 0.6, worst
    for ds in ['openeds', 'excuse', 'mrl']:
        rows = dev_job(ds, limit=3)
        for r in rows: print(ds, 'H0', r['h0_ok'], np.round(r['h0_centre'], 1), round(r['h0_d'], 1), round(r['h0_conf'], 2), '| views ok', [int(x) for x in r['v_ok']], 'conf', np.round(r['v_conf'], 2), 's', np.round(r['v_s'], 2), 'ms', round(r['ms'], 1))
    print('SMOKE_DONE')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['smoke', 'run']); ap.add_argument('--workers', type=int, default=3); a = ap.parse_args()
    if a.cmd == 'smoke': return smoke()
    f = OUT / 'run_time_code_sha256.json'
    if not f.exists(): common.dump(f, dict(code=code_hashes(), provenance=PE.provenance(), d_min=D_MIN, d_max=D_MAX, d_src=D_SRC, ladder=LADDER, rungs=RUNGS, fixed=FIXED, s_max=S_MAX, floor=FLOOR))
    jobs = [(sweep_job, ds) for ds in SS.DATASETS] + [(dev_job, ds) for ds in DATASETS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(fn, ds): (fn.__name__, ds) for fn, ds in jobs}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('CANON_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
