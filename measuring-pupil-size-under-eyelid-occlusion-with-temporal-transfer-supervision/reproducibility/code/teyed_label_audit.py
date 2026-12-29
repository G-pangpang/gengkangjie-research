"""Direction One: are TEyeD pupil labels amodal under eyelid occlusion? Annotation-only audit (no images, no models).
Reads data/cache/teyed_peek/*/ANNOTATIONS/*.txt (from teyed_peek.py). For each frame with valid pupil and lid:
  vis = fraction of the labelled pupil ellipse (pupil_eli) inside the eyelid polygon (lid_lm_2D, closed);
  r   = sqrt(w*h)/2 relative to the median r of nearby frames with vis >= 0.99 (+-30 frames).
If labels were modal (like IREye4Task state5), occluded frames would have vis ~ 1 and shrinking r. If amodal, vis < 1 with r ~ 1.
Writes research/amodal_occlusion_20261104/teyed_audit/label_audit.json.
"""
import json, glob
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]; SRC = ROOT / 'data/cache/teyed_peek'; OUT = ROOT / 'research/amodal_occlusion_20261104/teyed_audit'

def read(p, ncol=None):
    rows = []
    for ln in open(p, encoding='utf8', errors='replace').read().splitlines()[1:]:
        v = [x for x in ln.strip().split(';') if x != '']
        if v: rows.append([float(x) for x in v])
    return rows

def main():
    OUT.mkdir(parents=True, exist_ok=True); res = {}
    for pe in sorted(glob.glob(str(SRC / '*/ANNOTATIONS/*pupil_eli.txt'))):
        stem = pe[:-len('pupil_eli.txt')]; name = Path(stem).name.replace('.mp4', '')
        E = {int(r[0]): r[1:6] for r in read(pe)}; LID = {int(r[0]): np.array(r[2:]).reshape(-1, 2) for r in read(stem + 'lid_lm_2D.txt')}
        VP = {int(r[0]): int(r[1]) for r in read(stem + 'validity_pupil.txt')}; VL = {int(r[0]): int(r[1]) for r in read(stem + 'validity_lid.txt')}
        frames = sorted(set(E) & set(LID)); vis = np.full(len(frames), np.nan); rad = np.full(len(frames), np.nan)
        W = int(max(max(e[1] + e[3] for e in E.values()), max(l[:, 0].max() for l in LID.values()))) + 50
        H = int(max(max(e[2] + e[4] for e in E.values()), max(l[:, 1].max() for l in LID.values()))) + 50
        for k, f in enumerate(frames):
            if VP.get(f, 0) != 1 or VL.get(f, 0) != 1: continue
            ang, cx, cy, w, h = E[f]
            if w <= 1 or h <= 1: continue
            m1 = np.zeros((H, W), np.uint8); cv2.ellipse(m1, ((cx, cy), (w, h), ang), 1, -1)
            m2 = np.zeros((H, W), np.uint8); cv2.fillPoly(m2, [np.round(LID[f]).astype(np.int32)], 1)
            a = m1.sum(); vis[k] = (m1 & m2).sum() / a if a else np.nan; rad[k] = np.sqrt(w * h) / 2
        rel = np.full(len(frames), np.nan)
        for k in range(len(frames)):
            if not np.isfinite(rad[k]): continue
            lo, hi = max(0, k - 30), min(len(frames), k + 31); ref = rad[lo:hi][(vis[lo:hi] >= 0.99)]
            if len(ref) >= 5: rel[k] = rad[k] / np.median(ref)
        ok = np.isfinite(vis)
        bins = [(0.99, 1.01), (0.9, 0.99), (0.75, 0.9), (0.5, 0.75), (0.0, 0.5)]
        res[name] = dict(n_frames=len(frames), n_valid=int(ok.sum()), lid_points=int(len(next(iter(LID.values())))),
                         invalid_pupil=int(sum(VP.get(f, 0) != 1 for f in frames)),
                         by_visible_fraction={f'{lo}-{hi}': dict(n=int(((vis >= lo) & (vis < hi)).sum()),
                                                                rel_radius_median=float(np.nanmedian(rel[(vis >= lo) & (vis < hi)])) if ((vis >= lo) & (vis < hi) & np.isfinite(rel)).sum() else None)
                                             for lo, hi in bins})
        print(name, json.dumps(res[name]['by_visible_fraction']), 'invalid pupil', res[name]['invalid_pupil'], flush=True)
        np.savez_compressed(OUT / f'{name}_vis.npz', frames=np.array(frames), vis=vis, rad=rad, rel=rel)
    (OUT / 'label_audit.json').write_text(json.dumps(res, indent=1), encoding='utf8')

if __name__ == '__main__':
    main()
