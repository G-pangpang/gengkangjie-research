"""IMVIA-NIR 试拍第 2 步（由 MR-NIRP pilot_run.py 改写：TOL 6 px，眼框最小尺寸网格按人脸约 2 倍放大为 32/40/48）：在 40 个试拍帧（01、02）上 (a) 按预列网格选定位器参数，(b) 跑全部方法确认流程，给出粗略数字。
参考点是 pilot_frames.py 按人脸框推出的最暗点（目测核对过），不是标注；判对用"中心距任一只眼的参考点 ≤ TOL px"，只作粗参考。

  python -I pilot_run.py <pkg> <pilot_out_dir>
"""
import sys, json, time, itertools
from pathlib import Path
import numpy as np, cv2, torch
pkg = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(pkg))
from portable_runtime import install
install(pkg, 'scale')
torch.set_num_threads(2); cv2.setNumThreads(2); torch.backends.cudnn.benchmark = False

TOL = 6.0
ims = np.load(OUT / 'pilot_frames.npz')['frames']; meta = json.loads((OUT / 'pilot_meta.json').read_text(encoding='utf8'))
items = meta['items']; n = len(ims); subj = np.array([it['subject'].split('_')[0] for it in items])
REF = np.array([[it['ref']['L'], it['ref']['R']] for it in items], float)          # n x 2 x 2


def cc(name):
    p = Path(cv2.data.haarcascades) / name
    fs = cv2.FileStorage(p.read_text(encoding='utf8'), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    c = cv2.CascadeClassifier(); assert c.read(fs.getFirstTopLevelNode()); return c


FACE, EYE = cc('haarcascade_frontalface_default.xml'), cc('haarcascade_eye.xml')
FALLBACK = {'L': (0.30, 0.38), 'R': (0.70, 0.38), 'w': 0.25}


def locate(im, face_mn, eye_min, band):
    """协议草案 §5 第 1–3 步。返回 {'L': (box, from_cascade), 'R': ...}，box = (x, y, w, h) 眼框；无人脸返回 None。"""
    f = FACE.detectMultiScale(im, scaleFactor=1.1, minNeighbors=face_mn, minSize=(80, 80))
    if not len(f): return None
    x, y, w, h = max(f, key=lambda r: r[2] * r[3]); y0, y1 = int(y + band[0] * h), int(y + band[1] * h); out = {}
    for side, (xa, xb) in (('L', (x, x + w // 2)), ('R', (x + w // 2, x + w))):
        sub = np.ascontiguousarray(im[y0:y1, xa:xb])
        e = EYE.detectMultiScale(sub, scaleFactor=1.1, minNeighbors=3, minSize=(eye_min, eye_min)) if sub.size else ()
        if len(e):
            ex, ey, ew, eh = max(e, key=lambda r: r[2]); out[side] = ((int(xa + ex), int(y0 + ey), int(ew), int(eh)), True)
        else:
            cx, cy, ew = x + FALLBACK[side][0] * w, y + FALLBACK[side][1] * h, FALLBACK['w'] * w
            out[side] = ((int(cx - ew / 2), int(cy - ew / 2), int(ew), int(ew)), False)
    return out


def crop_of(box, H, W):
    x, y, w, h = box; cw, ch = min(W, int(round(2.0 * w))), min(H, int(round(1.5 * w)))
    return int(np.clip(x + w / 2 - cw / 2, 0, W - cw)), int(np.clip(y + h / 2 - ch / 2, 0, H - ch)), cw, ch


def inside(box, p): x, y, w, h = box; return x <= p[0] <= x + w and y <= p[1] <= y + h


# (a) 网格
GRID = list(itertools.product([3, 5], [32, 40, 48], [(0.20, 0.55), (0.15, 0.50)]))
grid_res = []
for g in GRID:
    hits = {'L': 0, 'R': 0}; casc = {'L': 0, 'R': 0}; noface = 0
    for k in range(n):
        r = locate(ims[k], *g)
        if r is None: noface += 1; continue
        for si, s in enumerate('LR'):
            hits[s] += inside(r[s][0], REF[k, si]); casc[s] += r[s][1]
    grid_res.append(dict(face_minNeighbors=g[0], eye_minSize=g[1], band=g[2], hit_L=hits['L'] / n, hit_R=hits['R'] / n,
                         hit_mean=(hits['L'] + hits['R']) / (2 * n), cascade_L=casc['L'] / n, cascade_R=casc['R'] / n, no_face=noface))
best = max(range(len(GRID)), key=lambda i: (grid_res[i]['hit_mean'], -i))
g = GRID[best]; print('grid', json.dumps(grid_res[best]), flush=True)
LOC = [locate(im, *g) for im in ims]

# (b) 全部方法
import scale_baselines as SB, pure_baseline as PB, pure_canon as PC, pure_canon_eval as PV


def correct(found, cen):
    found = np.asarray(found, bool); cen = np.asarray(cen, float)
    e = np.min(np.linalg.norm(cen[:, None, :] - REF, axis=2), axis=1); e[~np.isfinite(e)] = 1e9
    return found & (e <= TOL)


res = {}; diam = {}
WHOLE = {'base': ['H0', 'v10', 'v11', 'ms_seed', 'recrop_z3'], 'ritnet': ['H0', 'v11', 'ms_seed']}
CROP = {'base': ['H0', 'v10', 'ms_seed'], 'ritnet': ['H0', 'ms_seed']}
t0 = time.time()
for bb in ('base', 'ritnet'):
    b, d = SB.backbone(bb); run = SB.make_all(b, d, sorted(set(WHOLE[bb]) | set(CROP[bb])))
    acc = {}
    for k, im in enumerate(ims):
        r = run(np.ascontiguousarray(im))
        for m in WHOLE[bb]:
            acc.setdefault(f'whole:{m}', []).append((bool(r[m]['found']), np.asarray(r[m]['centre'], float), float(np.nanmax(r[m]['axes'])) if r[m]['found'] else np.nan))
        if LOC[k] is None:
            for m in CROP[bb]: acc.setdefault(f'P:{m}', []).append((False, np.full(2, np.nan), np.nan))
            continue
        H, W = im.shape; outs = {}
        for s in 'LR':
            x0, y0, cw, ch = crop_of(LOC[k][s][0], H, W); rr = run(np.ascontiguousarray(im[y0:y0 + ch, x0:x0 + cw])); outs[s] = (rr, (x0, y0))
        for m in CROP[bb]:
            pick = 'L' if outs['L'][0][m]['found'] else 'R'; rr, off = outs[pick]
            acc.setdefault(f'P:{m}', []).append((bool(rr[m]['found']), np.asarray(rr[m]['centre'], float) + off, float(np.nanmax(rr[m]['axes'])) if rr[m]['found'] else np.nan))
        if (k + 1) % 20 == 0: print(f'{bb} done {k + 1}/{n}', round(time.time() - t0), flush=True)
    for key, v in acc.items():
        f = [a[0] for a in v]; c = np.stack([a[1] for a in v]); res[f'{bb}:{key}'] = correct(f, c); diam[f'{bb}:{key}'] = np.array([a[2] for a in v])
    del b; torch.cuda.empty_cache()

det = PB.make('pure'); rows = {'whole': [], 'P': []}
for k, im in enumerate(ims):
    rows['whole'].append(PC.detect(det, im))
    if LOC[k] is None: rows['P'].append(PC.detect(det, im)); continue
    H, W = im.shape; best_r = None
    for s in 'LR':
        x0, y0, cw, ch = crop_of(LOC[k][s][0], H, W); r = PC.detect(det, np.ascontiguousarray(im[y0:y0 + ch, x0:x0 + cw]))
        r['h0_centre'] = np.asarray(r['h0_centre'], float) + (x0, y0); r['v_centre'] = [np.asarray(c, float) + (x0, y0) for c in r['v_centre']]
        if best_r is None: best_r = r
        if s == 'L' and r['h0_ok']: break
    rows['P'].append(best_r)
for w in rows:
    M = PV.methods(PC.pack(rows[w], (n,)))
    for m in ('H0', 'L'): f, c = M[m]; res[f'pure:{w}:{m}'] = correct(f, c)
print('pure done', round(time.time() - t0), flush=True)

# EllSeg 全数据权重，整帧（与 work_tools/full_frame_ellseg.py 相同的流程）
src = pkg / 'shared' / 'third_party' / 'ellseg_source' / 'EllSeg-master'; sys.path.insert(0, str(src)); np.int = int
from models.RITnet_v3 import DenseNet2D
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
net = DenseNet2D(); net.load_state_dict(torch.load(src / 'weights' / 'all.git_ok', map_location='cpu', weights_only=True)['state_dict'], strict=True); net.to(DEV).eval()


@torch.inference_mode()
def ell(im):
    H, W = im.shape; s = min(320 / W, 240 / H); w2, h2 = int(round(W * s)), int(round(H * s))
    g = cv2.resize(im, (w2, h2), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4); left, top = (320 - w2) // 2, (240 - h2) // 2
    g = cv2.copyMakeBorder(g, top, 240 - h2 - top, left, 320 - w2 - left, cv2.BORDER_REPLICATE)
    x = torch.from_numpy(((g.astype(np.float32) - float(g.mean())) / max(float(g.std()), 1e-6))[None, None]).to(DEV)
    b = (net.dec(*net.enc(x)).argmax(1)[0] == 2).to(torch.uint8).cpu().numpy(); nc, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    if nc < 2: return False, np.full(2, np.nan)
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    if len(c) < 5: return False, np.full(2, np.nan)
    (cx, cy), ax, _ = cv2.fitEllipse(c); return True, np.array([(cx - left + .5) / s - .5, (cy - top + .5) / s - .5])


e = [ell(im) for im in ims]; res['ellseg_all:whole'] = correct([a[0] for a in e], np.stack([a[1] for a in e]))

summary = {'tol_px': TOL, 'grid': grid_res, 'chosen': dict(face_minNeighbors=g[0], eye_minSize=g[1], band=g[2]),
           'locator_from_cascade': {s: float(np.mean([L[s][1] for L in LOC if L])) for s in 'LR'},
           'rough_accuracy_pct': {k: {'all': round(float(v.mean()) * 100, 1), **{s: round(float(v[subj == s].mean()) * 100, 1) for s in np.unique(subj)}} for k, v in sorted(res.items())},
           'P_ms_seed_major_axis_median_px': {k: round(float(np.nanmedian(v)), 1) for k, v in diam.items() if k.endswith('P:ms_seed') or k.endswith('whole:H0')},
           'seconds': round(time.time() - t0)}
(OUT / 'pilot_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf8')
print(json.dumps(summary['rough_accuracy_pct'], ensure_ascii=False), flush=True)
print('locator', summary['chosen'], summary['locator_from_cascade'], flush=True)
print('axes', summary['P_ms_seed_major_axis_median_px'], flush=True)
