"""Decode LPW (Tonsen et al. ETRA 2016; 22 subjects x 3 videos, 640x480, per-frame pupil-center labels) for the cross-dataset
non-regression check of the amodal study. Every 10th frame, grayscale, INTER_AREA to 320x240 (same as the IRE cache).
No model is run here. Output: data/cache/amodal_lpw/{images.npy, meta.npz}.
"""
import json
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]; SRC = ROOT / 'data/raw/LPW'; DST = ROOT / 'data/cache/amodal_lpw'; STEP = 10

def main():
    DST.mkdir(parents=True, exist_ok=True); ims, sub, vid, frame, gt = [], [], [], [], []
    vids = sorted(SRC.glob('*/*.avi'), key=lambda p: (int(p.parent.name), int(p.stem)))
    for p in vids:
        g = np.loadtxt(p.with_suffix('.txt')); cap = cv2.VideoCapture(str(p)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (640, 480) and n == len(g), p
        for i in range(n):
            ok, fr = cap.read(); assert ok, (p, i)
            if i % STEP: continue
            x, y = g[i]
            if not (0 < x < 640 and 0 < y < 480): continue
            ims.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA))
            sub.append(int(p.parent.name)); vid.append(int(p.stem)); frame.append(i); gt.append((x, y))
        cap.release(); print(p.parent.name, p.stem, n, len(ims), flush=True)
    np.save(DST / 'images.npy', np.stack(ims)); np.savez(DST / 'meta.npz', subject=np.array(sub), video=np.array(vid), frame=np.array(frame), center=np.array(gt, np.float32))
    (DST / 'manifest.json').write_text(json.dumps(dict(source=str(SRC), step=STEP, n=len(ims), subjects=int(len(set(sub))), videos=len(vids)), indent=1), encoding='utf8')

if __name__ == '__main__':
    main()
