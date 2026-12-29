"""Direction One: downstream blink-trace frame cache (decode only, no models). Protocol: research/amodal_occlusion_20261104/blink_prereg.json.
Episodes (per subject): maximal runs of non-clean label rows (clean = state 0, lid margin >= 8 px, valid pupil fit) containing >= 1 closed
row (states 1-4), bracketed by clean rows, <= 60 rows long. Every row of each episode +-10 rows is decoded from the original video exactly
like amodal_prepare.py (orientation, gray, 320x240 INTER_AREA).
Usage: amodal_blink_prepare.py val|test   -> data/cache/amodal_blink/{split}_images.npy, {split}_meta.npz, {split}_episodes.npy
"""
import sys, glob, json, math
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from amodal_prepare import lm, orient, margin, ellipse5, SPLIT, LAB, VID, ROOT
DST = ROOT / 'data/cache/amodal_blink'; MAXLEN, PAD = 60, 10

def subject_rows(sub):
    f = glob.glob(str(LAB / f'eye*_sub{sub}.txt')); assert len(f) == 1; stem = Path(f[0]).stem; a = np.loadtxt(f[0], skiprows=1)
    st = a[:, 1].astype(int); n = len(a); mg = np.full(n, np.nan, np.float32); lab = np.full((n, 5), np.nan, np.float32)
    for i in np.where((st == 0) | (st == 5))[0]:
        x = lm(a[i])
        if not np.isfinite(x).all(): continue
        mg[i] = margin(x)
        try: lab[i] = ellipse5(x[20:28])
        except cv2.error: pass
    clean = (st == 0) & (mg >= 8) & np.isfinite(lab[:, 0]); closed = (st >= 1) & (st <= 4)
    eps = []; i = 0
    while i < n:
        if not clean[i]:
            j = i
            while j < n and not clean[j]: j += 1
            if i > 0 and j < n and closed[i:j].any() and j - i <= MAXLEN:
                c = np.where(closed[i:j])[0] + i; eps.append((sub, i, j, c[0], c[-1]))
            i = j
        else: i += 1
    return stem, a, st, mg, lab, clean, eps

def main(split):
    DST.mkdir(parents=True, exist_ok=True); ims, meta, E = [], {k: [] for k in ['subject', 'row', 'ts', 'state', 'margin', 'label', 'clean', 'episode', 'd', 'ref_r']}, []
    for sub in SPLIT[split]:
        stem, a, st, mg, lab, clean, eps = subject_rows(sub); n = len(a)
        rr = np.sqrt(lab[:, 2] * lab[:, 3]); epi = np.full(n, -1); dd = np.full(n, -1); ref = np.full(n, np.nan, np.float32)
        want = np.zeros(n, bool)
        for k, (_, s, e, c0, c1) in enumerate(eps):
            eid = len(E) + k; rows = np.arange(s, e); epi[s:e] = eid; want[max(0, s - PAD):min(n, e + PAD)] = True
            cl = np.where((st[s:e] >= 1) & (st[s:e] <= 4))[0] + s
            for i in rows:
                dd[i] = int(np.min(np.abs(cl - i))); w = (i - (s - 1)) / (e - (s - 1)); ref[i] = (1 - w) * rr[s - 1] + w * rr[e]
        E += eps; rows = np.where(want)[0]
        cap = cv2.VideoCapture(str(VID / (stem + '.mp4'))); fps = cap.get(cv2.CAP_PROP_FPS); frames = np.round(a[rows, 0] * fps).astype(int)
        need = set(frames.tolist()); got = {}; cur = 0; last = max(need)
        while cur <= last:
            if not cap.grab(): break
            if cur in need: ok, im = cap.retrieve(); got[cur] = cv2.resize(cv2.cvtColor(orient(im, stem), cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA)
            cur += 1
        cap.release(); keep = np.array([f in got for f in frames]); rows = rows[keep]
        ims += [got[f] for f in frames[keep]]
        for k, v in [('subject', np.full(len(rows), sub)), ('row', rows), ('ts', a[rows, 0]), ('state', st[rows]), ('margin', mg[rows]), ('label', lab[rows]),
                     ('clean', clean[rows]), ('episode', epi[rows]), ('d', dd[rows]), ('ref_r', ref[rows])]: meta[k].append(np.asarray(v))
        print(split, sub, 'episodes', len(eps), 'rows', len(rows), 'missing', int((~keep).sum()), flush=True)
    np.save(DST / f'{split}_images.npy', np.stack(ims)); np.savez_compressed(DST / f'{split}_meta.npz', **{k: np.concatenate(v) for k, v in meta.items()})
    np.save(DST / f'{split}_episodes.npy', np.array(E, np.int64)); (DST / f'{split}_manifest.json').write_text(json.dumps(dict(n=len(ims), episodes=len(E), maxlen=MAXLEN, pad=PAD), indent=1), encoding='utf8')

if __name__ == '__main__':
    main(sys.argv[1])
