"""Phase-0 geometry / self-consistency predictions with frozen backbones.

Every non-legacy variant builds an explicit 320x240 view (the frozen network's
native input size) from the native image with a known affine map, runs the
frozen detector on it (its internal resize is then the identity), and maps the
ellipse back to native pixels.  No target labels are read here.

Variants (index in the saved arrays):
 0 g0    legacy frozen pipeline: detect(native)  (anisotropic resize inside)
 1 g0w   explicit anisotropic warp to 320x240, ellipse fit at 320x240
 2 g1    isotropic letterbox (replicate border), whole image
 3 g2    pupil-scale canonical crop around pass-1 (g1) centre
 4..10   ESC views around the g2 crop: shift +-x, +-y (12.5% of crop width),
         scale x0.8 / x1.25, horizontal flip of the g2 view
"""
import common
import sys, time, json, zipfile, hashlib, argparse
from pathlib import Path
import numpy as np, cv2, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import p1_confirmation_predict as C
import p1_external_predict as EX
A = C.A; D = C.D; P = C.P; L = C.L
OUT = common.OUT
VW, VH = 320, 240
VARIANTS = ['g0', 'g0w', 'g1', 'g2', 'sx+', 'sx-', 'sy+', 'sy-', 'zin', 'zout', 'flip']
HIST = list(D.F.DATASETS) + ['mrl']
EXT = ['openeds', 'popeye', 'neepu_halves', 'closed']
MODELS = ['original', 'half_s0', 'replay_s0', 'replay_s1', 'replay_s2']
SHIFT = 0.125; ZOOM = (0.8, 1.25); MAX_UP = 6.0


def model_path(name):
    if name == 'original':
        return D.F.OFF / 'threedeepvog/models/SegResNet_weights.pth'
    kind, s = name.rsplit('_s', 1)
    p = Path(C.path(int(s), kind))
    # manifests written before the 2026-11-04 relocation hold the previous root (WORKSPACE_RELOCATION.json)
    prev = Path(r'<workstation>')
    if not p.exists() and p.is_relative_to(prev) and not p.is_relative_to(common.ROOT):
        p = common.ROOT / p.relative_to(prev)
    assert p.exists(), p
    return p


def frames(ds):
    """Yield native uint8 grayscale images (no labels)."""
    if ds in HIST:
        for im, _, sc, off in P.P.rows(ds):
            yield im
    elif ds in ['openeds', 'popeye']:
        for im, _, _ in EX.frames(ds):
            yield im
    elif ds == 'neepu_halves':
        folder = common.ROOT / 'research/p1_device_fair_20261104/neepu/halves'
        for r in json.loads((folder / 'inputs.json').read_text(encoding='utf8'))['records']:
            yield cv2.imdecode(np.fromfile(str(folder.parent / r['file']), np.uint8), 0)   # 'file' is relative to neepu/
    elif ds == 'closed':
        arc = zipfile.ZipFile(P.P.M.PARENT / 'mrl_images.zip')
        for r in D.E.js(L.S.OUT / 'closed_inputs.json'):
            b = arc.read(r['archive_name']); assert hashlib.sha256(b).hexdigest() == r['sha256']
            yield cv2.imdecode(np.frombuffer(b, np.uint8), 0)
        arc.close()
    else:
        raise KeyError(ds)


def make_view(im, sx, sy, u0x, u0y, flip=False):
    """View pixel = s*(x + .5 - u0) - .5 (u0 in continuous edge coordinates).
    Pre-shrinks with INTER_AREA when downsampling to avoid aliasing."""
    src = im; kx = ky = 1.0
    if min(sx, sy) < 0.75:
        H, W = im.shape
        nw, nh = max(1, int(round(W * sx))), max(1, int(round(H * sy)))
        src = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        kx, ky = nw / W, nh / H
    ax, ay = sx / kx, sy / ky          # remaining scale on the pre-shrunk image
    M = np.array([[ax, 0, ax * (.5 - u0x * kx) - .5], [0, ay, ay * (.5 - u0y * ky) - .5]], np.float64)
    v = cv2.warpAffine(src, M, (VW, VH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if flip: v = np.ascontiguousarray(v[:, ::-1])
    return v


def back(e, sx, sy, u0x, u0y, flip=False):
    e = np.array(e, np.float64).copy()
    if flip: e[0] = VW - 1 - e[0]
    out = np.full(4, np.nan)
    out[0] = (e[0] + .5) / sx + u0x - .5
    out[1] = (e[1] + .5) / sy + u0y - .5
    out[2] = e[2] / np.sqrt(sx * sy); out[3] = e[3] / np.sqrt(sx * sy)
    return out


def lb_params(H, W):
    s = min(VW / W, VH / H)
    return s, W / 2 - VW / 2 / s, H / 2 - VH / 2 / s


def crop_params(H, W, c, s, clamp=True):
    """Isotropic crop of view size at scale s centred on c (native pixel coords)."""
    cw, ch = VW / s, VH / s
    u0x, u0y = c[0] + .5 - cw / 2, c[1] + .5 - ch / 2
    if clamp:
        u0x = (W - cw) / 2 if cw >= W else min(max(u0x, 0.), W - cw)
        u0y = (H - ch) / 2 if ch >= H else min(max(u0y, 0.), H - ch)
    return u0x, u0y


ESC_MODELS = {'original', 'replay_s0'}   # ESC views only where E0.3 needs them (compute budget)
MRL_STRIDE = 3                           # MRL open set: ESC views / proposal B on every 3rd frame (index-based, label-free)


def esc_frame(ds, i):
    return ds != 'mrl' or i % MRL_STRIDE == 0


class Runner:
    def __init__(self, model, d_src):
        self.de = A.load(model_path(model)); self.d_src = d_src; self.esc = model in ESC_MODELS

    def run(self, v):
        r = self.de.detect(v)
        e = np.asarray(r['ellipse'], np.float64)
        return bool(r['found']), bool(r['pupilvalid']), float(r['confidence']), e

    def image(self, im, esc=True):
        H, W = im.shape
        n = len(VARIANTS)
        found = np.zeros(n, bool); pv = np.zeros(n, bool); conf = np.full(n, np.nan)
        ell = np.full((n, 4), np.nan); ran = np.zeros(n, bool); scale = np.full(n, np.nan)

        def put(i, res, prm, flip=False):
            f, p, c, e = res; found[i] = f; pv[i] = p; conf[i] = c; ran[i] = True
            if p: ell[i] = back(e[:4], *prm, flip=flip)
        # g0 legacy
        r = self.de.detect(im); found[0] = bool(r['found']); pv[0] = bool(r['pupilvalid']); conf[0] = float(r['confidence']); ran[0] = True
        if pv[0]: ell[0] = np.asarray(r['ellipse'][:4], np.float64)
        # g0w anisotropic explicit
        prm = (VW / W, VH / H, 0., 0.); put(1, self.run(make_view(im, *prm)), prm)
        # g1 letterbox
        s1, ux, uy = lb_params(H, W); prm = (s1, s1, ux, uy); put(2, self.run(make_view(im, *prm)), prm); scale[2] = s1
        if not pv[2]:
            return found, pv, conf, ell, ran, scale
        c1 = ell[2, :2]; d1 = float(np.nanmax(ell[2, 2:4]))
        s2 = self.d_src / max(d1, 1e-3)
        s2 = min(s2, max(MAX_UP, s1))   # at most 6x native upsampling (unless letterbox already exceeds it)
        if s2 > s1 * 1.0001:
            ux, uy = crop_params(H, W, c1, s2); prm2 = (s2, s2, ux, uy)
            put(3, self.run(make_view(im, *prm2)), prm2); scale[3] = s2
        else:  # crop would not zoom beyond the letterbox: g2 == g1 (no extra pass)
            s2 = s1; prm2 = (s1, s1, *lb_params(H, W)[1:])
            found[3], pv[3], conf[3], ell[3] = found[2], pv[2], conf[2], ell[2]; scale[3] = s1
        if not (self.esc and esc):
            return found, pv, conf, ell, ran, scale
        # ESC views around g2 crop, unclamped so every view is a distinct input
        c2 =ell[3, :2] if pv[3] and np.isfinite(ell[3, :2]).all() else c1
        u0x, u0y = crop_params(H, W, c2, s2, clamp=False)
        cw = VW / s2
        views = [(s2, u0x + SHIFT * cw, u0y, False), (s2, u0x - SHIFT * cw, u0y, False),
                 (s2, u0x, u0y + SHIFT * cw, False), (s2, u0x, u0y - SHIFT * cw, False)]
        for z in ZOOM:
            sz = s2 * z; zx, zy = crop_params(H, W, c2, sz, clamp=False); views.append((sz, zx, zy, False))
        views.append((s2, u0x, u0y, True))
        for k, (sv, vx, vy, fl) in enumerate(views):
            prm = (sv, sv, vx, vy); put(4 + k, self.run(make_view(im, *prm, flip=fl)), prm, flip=fl); scale[4 + k] = sv
        return found, pv, conf, ell, ran, scale


def source_scale():
    f = OUT / 'source_scale.json'
    if f.exists(): return json.loads(f.read_text(encoding='utf8'))
    from itmo_photometric import image_rows
    de = A.load(model_path('original'))
    majors = []
    for i, im in enumerate(image_rows('source')):
        if i % 8: continue
        H, W = im.shape; s1, ux, uy = lb_params(H, W)
        r = de.detect(make_view(im, s1, s1, ux, uy))
        if r['found']: majors.append(float(max(r['ellipse'][2:4])))
    out = dict(rule='median predicted pupil major axis (view px, 320x240) of ORIGINAL model on every 8th source image, letterboxed; no labels',
               n=len(majors), median=float(np.median(majors)), q25=float(np.percentile(majors, 25)), q75=float(np.percentile(majors, 75)))
    common.dump(f, out); return out


def job(model, ds, d_src, limit=None):
    torch.set_num_threads(2)
    dest = OUT / 'preds' / model / f'{ds}.npz'
    if dest.exists() and limit is None: return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    R = Runner(model, d_src); acc = {k: [] for k in ['found', 'pupilvalid', 'conf', 'ellipse', 'ran', 'scale']}; shapes = []
    t = time.time()
    for i, im in enumerate(frames(ds)):
        if limit is not None and i >= limit: break
        for k, v in zip(acc, R.image(im, esc=esc_frame(ds, i))): acc[k].append(v)
        shapes.append(im.shape)
        if (i + 1) % 1000 == 0: print('P0', model, ds, i + 1, round(time.time() - t), flush=True)
    arr = {k: np.array(v) for k, v in acc.items()}
    if limit is not None: dest = dest.with_name(f'{ds}_first{limit}.npz')
    np.savez_compressed(dest, shapes=np.array(shapes), variants=np.array(VARIANTS), **arr)
    print('P0_DONE', model, ds, len(shapes), round(time.time() - t), flush=True)
    return str(dest)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['scale', 'check', 'all'])
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--models', nargs='*'); ap.add_argument('--datasets', nargs='*'); a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    sc = source_scale(); print('SOURCE_SCALE', sc, flush=True)
    if a.mode == 'scale': return
    if a.mode == 'check':
        for m, ds in [('original', 'openeds'), ('replay_s0', 'openeds'), ('replay_s0', 'excuse')]:
            job(m, ds, sc['median'], limit=60)
        return
    proto = dict(date='2026-11-04', stage='v2 Phase-0 diagnostics (development data only)', models=MODELS, datasets=HIST + EXT,
                 variants=VARIANTS, d_src=sc, shift=SHIFT, zoom=ZOOM, max_upsample=MAX_UP, esc_models=sorted(ESC_MODELS),
                 notes='Frozen weights; detection flag semantics identical to frozen detect(); labels never read during prediction; P1 repair/verifier chain not applied (backbone-level diagnostics).',
                 code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if not a.models and not a.datasets: common.dump(OUT / 'predict_protocol.json', proto)
    order = EXT + [d for d in HIST if d != 'mrl'] + ['mrl']
    jobs = [(m, ds) for ds in order for m in MODELS if (not a.models or m in a.models) and (not a.datasets or ds in a.datasets)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for fut in as_completed([pool.submit(job, m, ds, sc['median']) for m, ds in jobs]): print('SAVED', fut.result(), flush=True)
    print('P0_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
