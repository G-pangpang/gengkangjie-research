"""MR-NIRP 试拍（协议草案 §5、§11 第 2 步）：只用试拍受试者 Subject1、Subject10、Subject16。
抽 20 个补光帧/人，转 8 位，按人脸框推出两眼的粗参考点（不是标注），导出 npz 和一张眼部缩略图供目测核对。
不运行任何被测瞳孔检测器。

  python -I pilot_frames.py <out_dir>
"""
import sys, zipfile, json, hashlib
from pathlib import Path
import numpy as np, cv2

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(r'<local>\datasets\MR-NIRP\Car')
PILOT = ['subject1_garage_still_940', 'subject10_garage_still_940', 'subject16_driving_still_940']
SEED = 20261208          # 试拍专用种子；检验集用 20261209
N_PER = 20
# 粗参考点相对人脸框的位置：由 2026-12-08 目测三人各一帧得到（左眼约 0.30–0.32 / 0.35–0.37，右眼约 0.67–0.71 / 0.34–0.39）
REL = {'L': (0.31, 0.36), 'R': (0.69, 0.36)}
WIN = (0.10, 0.08)       # 在推出点附近搜最暗点的半窗口（框宽的比例，x / y）

face_cc = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def to8(img):
    lo, hi = np.percentile(img, [1, 99.5])
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(np.uint8)


def face(u8):
    f = face_cc.detectMultiScale(u8, 1.1, 5, minSize=(80, 80))
    return tuple(int(v) for v in max(f, key=lambda r: r[2] * r[3])) if len(f) else None


def rough_ref(u8, fb):
    x, y, w, h = fb; g = cv2.GaussianBlur(u8, (5, 5), 0); out = {}
    for side, (rx, ry) in REL.items():
        cx, cy = x + rx * w, y + ry * h; ax, ay = WIN[0] * w, WIN[1] * h
        x0, x1 = int(max(0, cx - ax)), int(min(u8.shape[1], cx + ax)); y0, y1 = int(max(0, cy - ay)), int(min(u8.shape[0], cy + ay))
        sub = g[y0:y1, x0:x1]; yy, xx = np.unravel_index(np.argmin(sub), sub.shape)
        out[side] = (float(x0 + xx), float(y0 + yy))
    return out


rng = np.random.default_rng(SEED); frames, meta, sheet = [], [], []
for subj in PILOT:
    z = zipfile.ZipFile(ROOT / subj / 'NIR.zip'); names = sorted(n for n in z.namelist() if n.endswith('.pgm'))
    load = lambda n: cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_UNCHANGED)
    meds = [float(np.median(load(n))) for n in names[:6]]; ph = int(np.argmax(meds[:2])); bright = names[ph::2]
    ref_med = float(np.median([meds[i] for i in range(ph, 6, 2)]))
    blocks = np.array_split(np.arange(len(bright)), N_PER); n_dark = 0
    for b in blocks:
        order = rng.permutation(b)
        for i in order:
            raw = load(bright[i])
            if np.median(raw) >= 0.5 * ref_med: break
            n_dark += 1
        u8 = to8(raw); fb = face(u8); ref = rough_ref(u8, fb) if fb else None
        frames.append(u8); meta.append(dict(subject=subj, frame=bright[i], face=fb, ref=ref))
        if ref:
            x, y, w, h = fb; y0, y1 = int(y + 0.22 * h), int(y + 0.50 * h); x0, x1 = int(x + 0.10 * w), int(x + 0.90 * w)
            c = cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)
            for p in ref.values(): cv2.circle(c, (int(p[0]), int(p[1])), 2, (0, 0, 255), -1)
            sheet.append(cv2.resize(c[y0:y1, x0:x1], (320, 110), interpolation=cv2.INTER_AREA))
    print(subj, 'frames', len(names), 'bright phase', ph, 'n_bright', len(bright), 'dark rejected', n_dark, flush=True)

np.savez_compressed(OUT / 'pilot_frames.npz', frames=np.stack(frames))
(OUT / 'pilot_meta.json').write_text(json.dumps(dict(seed=SEED, rel=REL, win=WIN, items=meta), indent=1), encoding='utf8')
rows = [np.hstack(sheet[i:i + 4] + [np.zeros_like(sheet[0])] * (4 - len(sheet[i:i + 4]))) for i in range(0, len(sheet), 4)]
for k in range(0, len(rows), 5):
    (OUT / f'ref_sheet_{k // 5}.png').write_bytes(cv2.imencode('.png', np.vstack(rows[k:k + 5]))[1].tobytes())   # cv2.imwrite 不支持中文路径
print('faces found', sum(m['face'] is not None for m in meta), '/', len(meta))
