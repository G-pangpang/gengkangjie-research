"""Smoke checks for amodal_train.py (no formal training).
1) differentiable ellipse render vs cv2.ellipse raster (angle/axis convention) -> IoU
2) augmentation consistency: transformed image + masks + amodal target overlay (visual QA)
"""
import sys, math
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M

def main():
    ds = M.Frames('train', True); r = np.random.default_rng(0)
    # 1) render check on 200 random labelled frames (no augmentation)
    ious = []
    gx = torch.arange(160) * 4 + 1.5; gy = torch.arange(120) * 4 + 1.5
    for i in r.choice(np.where(ds.cat < 4)[0], 200, replace=False):
        L = ds.m['landmarks'][i]
        e = M.fit5(L[20:28]); p = torch.from_numpy(M.to_param(e))[None]
        soft = M.render(p, gx.float(), gy.float(), 0.3)[0].numpy() > 0.5
        big = np.zeros((480, 640), np.uint8); cv2.ellipse(big, ((float(e[0]), float(e[1])), (float(2 * e[2]), float(2 * e[3])), math.degrees(e[4])), 1, -1)
        ref = cv2.resize(big.astype(np.float32), (160, 120), interpolation=cv2.INTER_AREA) > 0.5
        ious.append((soft & ref).sum() / max((soft | ref).sum(), 1))
    print('render IoU vs cv2: median %.4f min %.4f' % (np.median(ious), np.min(ious)))
    # 2) augmentation QA
    tiles = []
    for k, i in enumerate(r.choice(np.where((ds.cat == 3) & np.isfinite(ds.m['amodal_target']).all(1))[0], 8, replace=False)):
        b = ds[(int(i), 1000 + k)]
        im = ((b['x'][0].numpy() * 0.25 + 0.45) * 255).clip(0, 255).astype(np.uint8)
        v = cv2.cvtColor(cv2.resize(im, (640, 480)), cv2.COLOR_GRAY2BGR)
        for ch, col in [(0, (0, 0, 255)), (1, (0, 255, 0)), (2, (255, 0, 255))]:
            mk = (cv2.resize(b['masks'][ch].numpy(), (640, 480)) > 0.5).astype(np.uint8)
            cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, cs, -1, col, 1)
        a = b['amod'].numpy()
        if np.isfinite(a).all():
            m = M.render(torch.from_numpy(a)[None], gx.float(), gy.float(), 0.3)[0].numpy()
            mk = (cv2.resize(m, (640, 480)) > 0.5).astype(np.uint8); cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(v, cs, -1, (0, 255, 255), 2); cv2.drawMarker(v, (int(a[0]), int(a[1])), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(v, f'idx{int(b["idx"])} cat{int(b["cat"])} gap{int(b["gap"])}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 0), 1)
        tiles.append(cv2.resize(v, (480, 360)))
    grid = np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, 8, 4)])
    out = M.OUT / 'qa'; out.mkdir(parents=True, exist_ok=True); cv2.imencode('.jpg', grid)[1].tofile(str(out / 'aug_state5.jpg')); print('wrote', out / 'aug_state5.jpg')

if __name__ == '__main__':
    main()
