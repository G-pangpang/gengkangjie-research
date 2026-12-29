"""IMVIA-NIR 试拍第 1 步：只用试拍受试者 01、02（still）。每人按时间均分 20 块、每块随机 1 帧，转灰度，
按人脸框推出两眼的粗参考点（窗口内最暗点，不是标注），导出 npz 和眼部缩略图供目测核对。不运行任何被测瞳孔检测器。

  python -I pilot_frames.py <IMVIA 根目录> <out_dir>
"""
import sys, json
from pathlib import Path
import numpy as np, cv2

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
PILOT = ['01', '02']
SEED = 20261210          # 试拍专用种子；检验集另定
N_PER = 20
REL = {'L': (0.31, 0.38), 'R': (0.69, 0.38)}   # 由 MR-NIRP 试拍沿用，目测核对后可改（只影响粗参考）
WIN = (0.10, 0.08)
face_cc = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def face(g):
    f = face_cc.detectMultiScale(g, 1.1, 5, minSize=(150, 150))
    return tuple(int(v) for v in max(f, key=lambda r: r[2] * r[3])) if len(f) else None


def rough_ref(g, fb):
    x, y, w, h = fb; b = cv2.GaussianBlur(g, (7, 7), 0); out = {}
    for side, (rx, ry) in REL.items():
        cx, cy = x + rx * w, y + ry * h; ax, ay = WIN[0] * w, WIN[1] * h
        x0, x1 = int(max(0, cx - ax)), int(min(g.shape[1], cx + ax)); y0, y1 = int(max(0, cy - ay)), int(min(g.shape[0], cy + ay))
        sub = b[y0:y1, x0:x1]; yy, xx = np.unravel_index(np.argmin(sub), sub.shape); out[side] = (float(x0 + xx), float(y0 + yy))
    return out


rng = np.random.default_rng(SEED); frames, meta, sheet = [], [], []
for s in PILOT:
    cap = cv2.VideoCapture(str(ROOT / 'still' / s / 'vid.avi')); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for b in np.array_split(np.arange(n), N_PER):
        k = int(rng.choice(b)); cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read(); assert ok, (s, k)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); fb = face(g); ref = rough_ref(g, fb) if fb else None
        frames.append(g); meta.append(dict(subject=s, frame=k, face=fb, ref=ref))
        if ref:
            x, y, w, h = fb; y0, y1 = int(y + 0.22 * h), int(y + 0.52 * h); x0, x1 = int(x + 0.10 * w), int(x + 0.90 * w)
            c = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            for p in ref.values(): cv2.circle(c, (int(p[0]), int(p[1])), 3, (0, 0, 255), -1)
            sheet.append(cv2.resize(c[y0:y1, x0:x1], (400, 150), interpolation=cv2.INTER_AREA))
    print(s, 'frames', n, flush=True)

np.savez_compressed(OUT / 'pilot_frames.npz', frames=np.stack(frames))
(OUT / 'pilot_meta.json').write_text(json.dumps(dict(seed=SEED, rel=REL, win=WIN, items=meta), indent=1), encoding='utf8')
rows = [np.hstack(sheet[i:i + 4] + [np.zeros_like(sheet[0])] * (4 - len(sheet[i:i + 4]))) for i in range(0, len(sheet), 4)]
for k in range(0, len(rows), 5):
    (OUT / f'ref_sheet_{k // 5}.png').write_bytes(cv2.imencode('.png', np.vstack(rows[k:k + 5]))[1].tobytes())
print('faces found', sum(m['face'] is not None for m in meta), '/', len(meta))
