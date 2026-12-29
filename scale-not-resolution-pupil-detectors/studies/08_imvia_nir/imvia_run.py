"""IMVIA-NIR 检验集全部预测（冻结协议 §5）。由 MR-NIRP mrnirp_run.py 改写，只改定位器参数（试拍选定）与说明。标注开始前运行一次；输出存在就拒绝运行。

  run_local_rt.ps1 -Pkg <pkg> -Script imvia_run.py -ScriptArgs <test_dir>

方法（键名 = <检测器>:<流程>:<成员>）：
  整帧：base:whole:{H0,v10,v11,ms_seed,recrop_z3}；ritnet:whole:{H0,v11,ms_seed}；pure:whole:{H0,L}；ellseg_all:whole:H0
  定位裁剪：base:P:{ms_seed(主流程 P),H0(只裁剪),v10}；ritnet:P:{ms_seed,H0}；pure:P:{H0,L}
每帧每方法一个输出：先用图像左侧眼的裁剪，该方法在它上面没有报告瞳孔时才用右侧裁剪（逐方法判断）。
定位器参数由 IMVIA 试拍按网格选定：人脸 minNeighbors=3、眼 minSize=48、眼区 (0.20, 0.55)。
PuRe 的 P 按协议逐方法左→右（试拍脚本里只用了左侧裁剪，沿用 MR-NIRP 试拍脚本的写法，只影响试拍参考数字）。
"""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, cv2, torch
pkg = Path(sys.argv[1]).resolve(); T = Path(sys.argv[2]).resolve(); OUT = T / 'pred'
assert not (OUT / 'predictions.npz').exists(), 'predictions exist; run once'
ann_dir = T / 'annotation' / 'annotations'
assert not ann_dir.exists() or not any(ann_dir.glob('*.jsonl')), 'annotations already exist; predictions must be made before annotation'
sys.path.insert(0, str(pkg))
from portable_runtime import install
install(pkg, 'scale')
torch.set_num_threads(2); cv2.setNumThreads(2); torch.backends.cudnn.benchmark = False
OUT.mkdir(exist_ok=True)

ims = np.load(T / 'frames.npz')['frames']; n = len(ims)
meta = json.loads((T / 'items_meta.json').read_text(encoding='utf8')); assert len(meta['items']) == n


def cc(name):
    p = Path(cv2.data.haarcascades) / name
    fs = cv2.FileStorage(p.read_text(encoding='utf8'), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    c = cv2.CascadeClassifier(); assert c.read(fs.getFirstTopLevelNode()); return c


FACE, EYE = cc('haarcascade_frontalface_default.xml'), cc('haarcascade_eye.xml')
FALLBACK = {'L': (0.30, 0.38), 'R': (0.70, 0.38), 'w': 0.25}
FACE_MN, EYE_MIN, BAND = 3, 48, (0.20, 0.55)


def locate(im):
    """§5 第 1–3 步。返回 (face, {'L': (box, from_cascade), 'R': ...})；无人脸返回 (None, None)。"""
    f = FACE.detectMultiScale(im, scaleFactor=1.1, minNeighbors=FACE_MN, minSize=(80, 80))
    if not len(f): return None, None
    x, y, w, h = (int(v) for v in max(f, key=lambda r: r[2] * r[3])); y0, y1 = int(y + BAND[0] * h), int(y + BAND[1] * h); out = {}
    for side, (xa, xb) in (('L', (x, x + w // 2)), ('R', (x + w // 2, x + w))):
        sub = np.ascontiguousarray(im[y0:y1, xa:xb])
        e = EYE.detectMultiScale(sub, scaleFactor=1.1, minNeighbors=3, minSize=(EYE_MIN, EYE_MIN)) if sub.size else ()
        if len(e):
            ex, ey, ew, eh = max(e, key=lambda r: r[2]); out[side] = ((int(xa + ex), int(y0 + ey), int(ew), int(eh)), True)
        else:
            cx, cy, ew = x + FALLBACK[side][0] * w, y + FALLBACK[side][1] * h, FALLBACK['w'] * w
            out[side] = ((int(cx - ew / 2), int(cy - ew / 2), int(ew), int(ew)), False)
    return (x, y, w, h), out


def crop_of(box, H, W):
    x, y, w, h = box; cw, ch = min(W, int(round(2.0 * w))), min(H, int(round(1.5 * w)))
    return int(np.clip(x + w / 2 - cw / 2, 0, W - cw)), int(np.clip(y + h / 2 - ch / 2, 0, H - ch)), cw, ch


t0 = time.time()
LOC = [locate(im) for im in ims]
CROPS = [None if L[1] is None else {s: crop_of(L[1][s][0], *im.shape) for s in 'LR'} for L, im in zip(LOC, ims)]
print('located', sum(L[0] is not None for L in LOC), '/', n, round(time.time() - t0), 's', flush=True)

res = {}   # key -> dict(found, centre, major, side)


def put(key, k, found, centre, major=np.nan, side=''):
    d = res.setdefault(key, dict(found=np.zeros(n, bool), centre=np.full((n, 2), np.nan), major=np.full(n, np.nan), side=np.full(n, '', '<U1')))
    d['found'][k] = bool(found); d['centre'][k] = centre; d['major'][k] = major if found else np.nan; d['side'][k] = side


import scale_baselines as SB, pure_baseline as PB, pure_canon as PC, pure_canon_eval as PV
WHOLE = {'base': ['H0', 'v10', 'v11', 'ms_seed', 'recrop_z3'], 'ritnet': ['H0', 'v11', 'ms_seed']}
CROP = {'base': ['ms_seed', 'H0', 'v10'], 'ritnet': ['ms_seed', 'H0']}
ax = lambda r: float(np.nanmax(r['axes'])) if r['found'] else np.nan
for bb in ('base', 'ritnet'):
    b, d = SB.backbone(bb); run = SB.make_all(b, d, sorted(set(WHOLE[bb]) | set(CROP[bb])))
    for k, im in enumerate(ims):
        r = run(np.ascontiguousarray(im))
        for m in WHOLE[bb]: put(f'{bb}:whole:{m}', k, r[m]['found'], np.asarray(r[m]['centre'], float), ax(r[m]))
        if CROPS[k] is None:
            for m in CROP[bb]: put(f'{bb}:P:{m}', k, False, np.full(2, np.nan))
        else:
            outs = {}
            for s in 'LR':
                x0, y0, cw, ch = CROPS[k][s]; outs[s] = (run(np.ascontiguousarray(im[y0:y0 + ch, x0:x0 + cw])), (x0, y0))
            for m in CROP[bb]:
                s = 'L' if outs['L'][0][m]['found'] else 'R'; rr, off = outs[s]
                put(f'{bb}:P:{m}', k, rr[m]['found'], np.asarray(rr[m]['centre'], float) + off, ax(rr[m]), s)
        if (k + 1) % 20 == 0: print(f'{bb} done {k + 1}/{n}', round(time.time() - t0), 's', flush=True)
    del b, run; torch.cuda.empty_cache()

det = PB.make('pure'); rows = {'whole': [], 'L': [], 'R': []}


def shift(r, off):
    r['h0_centre'] = np.asarray(r['h0_centre'], float) + off; r['v_centre'] = [np.asarray(c, float) + off for c in r['v_centre']]; return r


for k, im in enumerate(ims):
    w = PC.detect(det, im); rows['whole'].append(w)
    for s in 'LR':
        if CROPS[k] is None: rows[s].append(PC.detect(det, im)); continue
        x0, y0, cw, ch = CROPS[k][s]; rows[s].append(shift(PC.detect(det, np.ascontiguousarray(im[y0:y0 + ch, x0:x0 + cw])), (x0, y0)))
    if (k + 1) % 50 == 0: print(f'pure done {k + 1}/{n}', round(time.time() - t0), 's', flush=True)
Mw, ML, MR = (PV.methods(PC.pack(rows[x], (n,))) for x in ('whole', 'L', 'R'))
for m in ('H0', 'L'):
    f, c = Mw[m]
    for k in range(n): put(f'pure:whole:{m}', k, f[k], np.asarray(c[k], float))
    for k in range(n):
        if CROPS[k] is None: put(f'pure:P:{m}', k, False, np.full(2, np.nan)); continue
        s = 'L' if ML[m][0][k] else 'R'; f, c = (ML if s == 'L' else MR)[m]; put(f'pure:P:{m}', k, f[k], np.asarray(c[k], float), side=s)

# EllSeg 全数据权重，整帧（与 work_tools/full_frame_ellseg.py、试拍相同的流程）
src = pkg / 'shared' / 'third_party' / 'ellseg_source' / 'EllSeg-master'; sys.path.insert(0, str(src)); np.int = int
from models.RITnet_v3 import DenseNet2D
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
wpath = src / 'weights' / 'all.git_ok'
net = DenseNet2D(); net.load_state_dict(torch.load(wpath, map_location='cpu', weights_only=True)['state_dict'], strict=True); net.to(DEV).eval()


@torch.inference_mode()
def ell(im):
    H, W = im.shape; s = min(320 / W, 240 / H); w2, h2 = int(round(W * s)), int(round(H * s))
    g = cv2.resize(im, (w2, h2), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4); left, top = (320 - w2) // 2, (240 - h2) // 2
    g = cv2.copyMakeBorder(g, top, 240 - h2 - top, left, 320 - w2 - left, cv2.BORDER_REPLICATE)
    x = torch.from_numpy(((g.astype(np.float32) - float(g.mean())) / max(float(g.std()), 1e-6))[None, None]).to(DEV)
    b = (net.dec(*net.enc(x)).argmax(1)[0] == 2).to(torch.uint8).cpu().numpy(); nc, lab, st, _ = cv2.connectedComponentsWithStats(b, 8)
    if nc < 2: return False, np.full(2, np.nan), np.nan
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    if len(c) < 5: return False, np.full(2, np.nan), np.nan
    (cx, cy), axs, _ = cv2.fitEllipse(c); return True, np.array([(cx - left + .5) / s - .5, (cy - top + .5) / s - .5]), float(max(axs)) / s


for k, im in enumerate(ims):
    f, c, a = ell(im); put('ellseg_all:whole:H0', k, f, c, a)
print('ellseg done', round(time.time() - t0), 's', flush=True)

save = {}
for key, d in res.items():
    kk = key.replace(':', '__')
    for f, v in d.items(): save[f'{kk}__{f}'] = v
loc_face = np.array([L[0] if L[0] else (-1, -1, -1, -1) for L in LOC], int)
loc_eye = np.array([[L[1][s][0] for s in 'LR'] if L[1] else [(-1,) * 4] * 2 for L in LOC], int)
loc_casc = np.array([[L[1][s][1] for s in 'LR'] if L[1] else [False, False] for L in LOC], bool)
np.savez(OUT / 'predictions.npz', loc_face=loc_face, loc_eye=loc_eye, loc_from_cascade=loc_casc, **save)
info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), n=n, methods=sorted(res), seconds=round(time.time() - t0),
            locator=dict(face_minNeighbors=FACE_MN, eye_minSize=EYE_MIN, band=BAND), torch=torch.__version__, cv2=cv2.__version__,
            gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            frames_sha256=hashlib.sha256((T / 'frames.npz').read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())   # 不汇总检出率：协议要求评分前不查看预测
(OUT / 'run_info.json').write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding='utf8')
h = hashlib.sha256((OUT / 'predictions.npz').read_bytes()).hexdigest()
(OUT / 'predictions.sha256.txt').write_text(f'{h}  predictions.npz\n', encoding='utf8')
print('saved', h, 'methods', len(res), flush=True)
