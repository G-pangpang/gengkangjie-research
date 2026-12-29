"""Amodal-occlusion study: frame cache preparation (decode only, no training).
Fixed person split (decided BEFORE any model training of this study):
  TEST (reserved, untouched during development): 3, 6, 9, 12, 16, 19
  VAL: 5, 10, 18          TRAIN: 1, 2, 4, 7, 8, 11, 13, 14, 17
Frame selection per subject (deterministic):
  all state-5 frames; all state-0 frames whose pupil landmarks are < 4 px from / beyond the eyelid margin ("touch");
  every 10th clean state-0 frame (margin >= 4); every 4th frame of states 1-4 (no visible pupil; used for rejection only).
Per frame we store the 320x240 image (INTER_AREA), official 28 landmarks (native px, 0-based), state, lid margin and the
temporal-transfer amodal target: pupil ellipse of the nearest CLEAN frame (margin >= 8 px) within +-2 rows, with its gap.
Outputs: data/cache/amodal_ire/{split}_images.npy (uint8 N,240,320) and {split}_meta.npz ; manifest.json
"""
import glob, json, hashlib, time
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'data/cache/IREye4Task_labels'; VID = ROOT / 'data/cache/IREye4Task'
OUT = ROOT / 'data/cache/amodal_ire'
SPLIT = {'test': [3, 6, 9, 12, 16, 19], 'val': [5, 10, 18], 'train': [1, 2, 4, 7, 8, 11, 13, 14, 17]}

def lm(row): return (np.column_stack((row[2:30], row[30:58])) - 1.0).astype(np.float32)
def orient(im, stem): return cv2.flip(im, 0) if stem.startswith('eye0') else im
def margin(L):
    poly = L[0:12].reshape(-1, 1, 2)
    return min(cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in L[20:28])
def ellipse5(pts):
    (cx, cy), (w, h), a = cv2.fitEllipse(pts); return np.array([cx, cy, w / 2, h / 2, np.deg2rad(a)], np.float32)

def select(a):
    st = a[:, 1].astype(int); n = len(a); m = np.full(n, np.nan, np.float32); L = np.full((n, 28, 2), np.nan, np.float32)
    for i in np.where((st == 0) | (st == 5))[0]:
        x = lm(a[i])
        if np.isfinite(x).all(): L[i] = x; m[i] = margin(x)
    clean8 = (st == 0) & (m >= 8)
    sel = np.zeros(n, bool)
    sel |= st == 5
    sel |= (st == 0) & (m < 4)
    ci = np.where((st == 0) & (m >= 4))[0]; sel[ci[::10]] = True
    ni = np.where((st >= 1) & (st <= 4))[0]; sel[ni[::4]] = True
    rows = np.where(sel)[0]
    tgt = np.full((len(rows), 5), np.nan, np.float32); gap = np.zeros(len(rows), np.int8)
    for k, i in enumerate(rows):
        if st[i] not in (0, 5): continue
        for d in (0, 1, -1, 2, -2):
            j = i + d
            if 0 <= j < n and clean8[j]:
                try: tgt[k] = ellipse5(L[j, 20:28]); gap[k] = d
                except cv2.error: pass
                break
    return rows, st, m, L, tgt, gap

def main():
    OUT.mkdir(parents=True, exist_ok=True); man = dict(split=SPLIT, doc=__doc__, subjects={})
    t0 = time.time()
    for split, subs in SPLIT.items():
        ims, meta = [], {k: [] for k in ['subject', 'row', 'ts', 'state', 'margin', 'landmarks', 'amodal_target', 'target_gap']}
        for s in subs:
            f = glob.glob(str(LAB / f'eye*_sub{s}.txt')); assert len(f) == 1; stem = Path(f[0]).stem
            a = np.loadtxt(f[0], skiprows=1); rows, st, m, L, tgt, gap = select(a)
            cap = cv2.VideoCapture(str(VID / (stem + '.mp4'))); fps = cap.get(cv2.CAP_PROP_FPS); nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frames = np.round(a[rows, 0] * fps).astype(int); order = np.argsort(frames, kind='stable')
            got = {}; cur = 0; want = set(frames.tolist()); last = max(want)
            while cur <= last:
                ok = cap.grab()
                if not ok: break
                if cur in want:
                    ok, im = cap.retrieve(); got[cur] = cv2.resize(cv2.cvtColor(orient(im, stem), cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA)
                cur += 1
            cap.release()
            keep = np.array([fr in got for fr in frames])
            for k in np.where(keep)[0]:
                ims.append(got[frames[k]])
            for name, v in [('subject', np.full(len(rows), s)), ('row', rows), ('ts', a[rows, 0]), ('state', st[rows]), ('margin', m[rows]),
                            ('landmarks', L[rows]), ('amodal_target', tgt), ('target_gap', gap)]:
                meta[name].append(np.asarray(v)[keep])
            man['subjects'][s] = dict(stem=stem, label_rows=len(a), video_frames=nfr, fps=fps, selected=int(len(rows)), decoded=int(keep.sum()),
                                      state_counts={int(k): int((st[rows][keep] == k).sum()) for k in range(6)},
                                      with_amodal_target=int(np.isfinite(tgt[keep, 0]).sum()))
            print(split, s, man['subjects'][s], round(time.time() - t0), flush=True)
        arr = np.stack(ims); np.save(OUT / f'{split}_images.npy', arr)
        np.savez_compressed(OUT / f'{split}_meta.npz', **{k: np.concatenate(v) for k, v in meta.items()})
        man[f'{split}_images_sha256'] = hashlib.sha256(arr.tobytes()).hexdigest(); man[f'{split}_n'] = int(len(arr))
        del ims, arr
    (OUT / 'manifest.json').write_text(json.dumps(man, indent=1, default=str), encoding='utf8')
    print('DONE', round(time.time() - t0))

if __name__ == '__main__':
    main()
