"""Real-context field-of-view sweep on the two public face cameras (footprint_public_20261211; criteria in 协议_W.md, written
before the first scored run).  Replaces the self-recorded half-face camera of A4 / L2 / N with MR-NIRP Car and IMVIA-NIR.

  python -I fov_pub_sweep.py <pkg> <mrnirp|imvia|smoke> <model> <out.npz>

  model = original | ritnet | pure | strain:<orig|T0|Ts|Tsp> | ellseg:<all|Fuhl|LPW|nvgaze|openeds|pupilnet|riteyes> | leyes:<author|fullfield>

The window loop is copied unchanged from work_tools/real_fov_sweep.py (same T, same seeds 1000 + item, same window rule, same
M1 rule); the detector hooks are copied unchanged from real_fov_sweep.py (original, ritnet, pure, strain) and
real_fov_sweep_nets.py (ellseg, leyes).  Only the data loader is new:
  every annotated half-frame whose pass-1 state is 'visible' is one pupil; its ellipse is mapped to the full frame with the
  x/y offset of annotation_key.json, and windows are cut from the FULL frame (640x640 MR-NIRP, 1280x1024 IMVIA, 8-bit as stored
  in the frozen frames.npz), so the window may contain the other eye and the face, as a wider lens would.
  cluster = participant.
Diagnostic analysis: windows are placed with the ANNOTATED pupil centre; not a deployable method.
Refuses to overwrite. Reads frozen frames and pass-1 annotations read-only; writes only <out.npz>.
"""
import sys, json, time
from pathlib import Path
pkg = Path(sys.argv[1]).resolve(); dev = sys.argv[2]; model = sys.argv[3]; outf = Path(sys.argv[4]).resolve()
assert pkg not in outf.parents and not outf.exists(), 'refusing to overwrite'
sys.path.insert(0, str(pkg))
from portable_runtime import install
install(pkg, 'scale')
import numpy as np, cv2
T = [6, 8, 10, 13, 16, 20, 26, 34, 44]
ROOT = Path(__file__).resolve().parents[1]
SRC = {'mrnirp': (ROOT / 'external_mrnirp_20261208' / 'test', 'D_pass1.jsonl'),
       'imvia': (ROOT / 'external_imvia_20261209' / 'test', 'E_pass1.jsonl')}

if dev in SRC:
    d, annf = SRC[dev]
    frames = np.load(d / 'frames.npz')['frames']
    key = json.loads((d / 'annotation' / 'annotation_key.json').read_text(encoding='utf8')) if (d / 'annotation' / 'annotation_key.json').exists() \
        else json.loads((d / 'annotation_key.json').read_text(encoding='utf8'))
    meta = json.loads((d / 'items_meta.json').read_text(encoding='utf8'))['items']
    rows = [json.loads(l) for l in (d / 'annotation' / 'annotations' / annf).read_text(encoding='utf8').splitlines() if l.strip()]
    ann = {}
    for r in rows: ann[r['item']] = r
    n = len(key); assert len(ann) == n and all(key[i]['item'] == i for i in range(n))
    A = []
    for i in range(n):
        r = ann[i]; kr = key[i]; e = dict(state=r['state'])
        if r['state'] == 'visible':
            cx, cy, w, h, ang = r['ellipse']; e['ellipse'] = [cx + kr['x_offset'], cy + kr['y_offset'], w, h, ang]
        A.append(e)
    getim = lambda k: frames[key[k]['k']]
    group = np.array([dev] * n); cluster = np.array([str(meta[key[i]['k']]['subject']) for i in range(n)])
else:
    assert dev == 'smoke'

import torch
torch.backends.cudnn.benchmark = False
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if model == 'pure':                                   # --- hook copied from real_fov_sweep.py
    import pure_baseline as PB, pure_canon as PC
    cv2.setNumThreads(1); det = PB.make('pure')
    def run(v):
        ok, c, d, f = PC.h0(det, v); return bool(ok), np.asarray(c, float), float(d)
elif model.startswith('strain:'):                     # --- hook copied from real_fov_sweep.py
    import strain as ST, adapt_pilot as AP
    from mh_canon import inside
    torch.set_num_threads(2); cv2.setNumThreads(1)
    _b = ST.load_models(AP.base_model(), ST.OUT)[model.split(':')[1]]
    def run(v):
        f0, p0, c0, e0 = _b.legacy(v); H_, W_ = v.shape
        ok0 = bool(f0) and bool(p0) and np.isfinite(e0[:4]).all() and bool(inside(e0[:2], H_, W_))
        return ok0, np.asarray(e0[:2], float), float(np.max(e0[2:4])) if ok0 else np.nan
elif model in ('original', 'ritnet'):                 # --- hook copied from real_fov_sweep.py
    import scale_baselines as SB
    torch.set_num_threads(2)
    b, d_src = SB.backbone('base' if model == 'original' else 'ritnet'); _run = SB.make_all(b, d_src, ['H0'])
    def run(v):
        r = _run(v)['H0']; ax = np.asarray(r['axes'], float)
        return bool(r['found']), np.asarray(r['centre'], float), float(np.nanmax(ax)) if np.isfinite(ax).any() else np.nan
else:                                                 # --- hooks copied from real_fov_sweep_nets.py
    torch.set_num_threads(2); cv2.setNumThreads(1)
    kind, name = model.split(':')
    if kind == 'ellseg':
        assert name in ('all', 'Fuhl', 'LPW', 'nvgaze', 'openeds', 'pupilnet', 'riteyes')
        src = pkg / 'shared' / 'third_party' / 'ellseg_source' / 'EllSeg-master'
        for k in ('models', 'utils', 'loss', 'helperfunctions', 'pytorchtools'):
            assert k not in sys.modules, k
        sys.path.insert(0, str(src)); np.int = int      # removed numpy alias used by the author source; no numerical change
        from models.RITnet_v3 import DenseNet2D
        net = DenseNet2D(); state = torch.load(src / 'weights' / f'{name}.git_ok', map_location='cpu', weights_only=True)
        net.load_state_dict(state['state_dict'], strict=True); net.to(DEVICE).eval()

        @torch.inference_mode()
        def run(v):
            h, w = v.shape; g = cv2.resize(v, (320, 240), interpolation=cv2.INTER_LANCZOS4)
            x = (g.astype(np.float32) - float(g.mean())) / max(float(g.std()), 1e-6)
            x = torch.from_numpy(x[None, None]).to(DEVICE)
            seg = net.dec(*net.enc(x)).argmax(1)[0].to(torch.uint8).cpu().numpy(); b = (seg == 2).astype(np.uint8)
            nc, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
            if nc < 2: return False, np.full(2, np.nan), np.nan
            m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)
            if len(c) < 5: return False, np.full(2, np.nan), np.nan
            (cx, cy), ax, _ = cv2.fitEllipse(c); sx, sy = w / 320, h / 240
            cen = np.array([(cx + .5) * sx - .5, (cy + .5) * sy - .5]); d = float(max(ax)) * sx
            okf = bool(np.isfinite(cen).all() and np.isfinite(d) and 0 <= cen[0] < w and 0 <= cen[1] < h)
            return okf, cen, d if okf else np.nan
    elif kind == 'leyes':
        assert name in ('author', 'fullfield') and DEVICE == 'cuda'
        for k in ('models', 'cv', 'dataset_loaders'):
            assert k not in sys.modules, k
        sys.path.insert(0, str(pkg / 'project' / 'experiments' / 'uda_pilot'))
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False   # FP32, as in the packaged re-run
        import p1_leyes as PL
        _d = PL.LEyes(name)
        def run(v):
            e, f = _d.detect(np.ascontiguousarray(v)); return bool(f['base']), np.asarray(e[:2], float), np.nan
    else:
        raise SystemExit('unknown model')

if dev == 'smoke':
    rng = np.random.default_rng(0)
    for (h, w, cx, cy, dd) in [(240, 320, 200, 100, 40), (600, 800, 300, 350, 110), (120, 160, 70, 50, 24)]:   # synthetic dark disc: coordinate mapping only
        s = np.full((h, w), 150, np.uint8); cv2.circle(s, (cx, cy), int(dd * 1.6), 90, -1); cv2.circle(s, (cx, cy), dd // 2, 15, -1)
        s = cv2.GaussianBlur(s, (0, 0), 1.2); r = run(s); print('disc', (h, w), 'true', (cx, cy, dd), 'got', r[0], np.round(r[1], 1).tolist(), None if not np.isfinite(r[2]) else round(r[2], 1), flush=True)
    print('SMOKE_OK', model, DEVICE, torch.__version__); sys.exit(0)

# --- window loop copied unchanged from real_fov_sweep.py
vis = [k for k in range(n) if A[k]['state'] == 'visible']
nv = len(vis); ok = np.zeros((nv, len(T)), bool); valid = np.zeros((nv, len(T)), bool); ratio = np.full((nv, len(T)), np.nan); win = np.zeros((nv, len(T), 4), int)
Dv = np.zeros(nv); t0 = time.time()
for j, k in enumerate(vis):
    im = getim(k); H, W = im.shape[:2]
    if im.ndim == 3: im = np.ascontiguousarray(im[..., 0])
    gx, gy = A[k]['ellipse'][:2]; D = max(A[k]['ellipse'][2:4]); Dv[j] = D; rng = np.random.default_rng(1000 + k)
    for ti, t in enumerate(T):
        wc = int(round(320 * D / t)); hc = int(round(0.75 * wc)); u = rng.uniform(-.2, .2, 2)
        if wc > W or hc > H or wc < 32: continue
        x0 = int(np.clip(round(gx + u[0] * wc - wc / 2), 0, W - wc)); y0 = int(np.clip(round(gy + u[1] * hc - hc / 2), 0, H - hc))
        if not (x0 + .1 * wc <= gx <= x0 + .9 * wc and y0 + .1 * hc <= gy <= y0 + .9 * hc): continue
        f, c, d = run(np.ascontiguousarray(im[y0:y0 + hc, x0:x0 + wc])); valid[j, ti] = True; win[j, ti] = (x0, y0, wc, hc)
        e = np.hypot(c[0] + x0 - gx, c[1] + y0 - gy) if f and np.isfinite(c).all() else np.inf
        ok[j, ti] = e <= .1 * D; ratio[j, ti] = d / D if f else np.nan
    if (j + 1) % 25 == 0: print(f'done {j + 1}/{nv}', round(time.time() - t0), flush=True)
outf.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(outf, T=np.array(T), item=np.array(vis), D=Dv, ok=ok, valid=valid, ratio=ratio, win=win, group=group[vis], cluster=cluster[vis], seconds=time.time() - t0)
print('SAVED', outf, 'pupils', nv, 'windows', int(valid.sum()), round(time.time() - t0), 's', flush=True)
