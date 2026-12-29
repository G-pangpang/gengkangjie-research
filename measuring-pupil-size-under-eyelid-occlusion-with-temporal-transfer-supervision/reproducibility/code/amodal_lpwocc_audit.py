"""Direction One: audit TEyeD's LPW annotations before defining the LPW external-occlusion benchmark (labels + images; NO models).
- alignment: TEyeD pupil-ellipse center vs LPW human center (per frame)
- lid structure: number of lid landmarks, upper chain (smaller y at the pupil x)
- occlusion: fraction of the TEyeD pupil ellipse above the upper-lid curve (occ) and the vertical margin of the ellipse top to the lid
- amodality: TEyeD radius on occluded frames relative to clean frames within +-30 frames
- blink statistics; QA mosaics of occluded frames with overlays
Output: research/amodal_occlusion_20261104/lpwocc/audit.json, per-video npz, qa_*.jpg
"""
import json, glob
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]; ANN = ROOT / 'data/cache/teyed_lpw/LPW/ANNOTATIONS'; RAW = ROOT / 'data/raw/LPW'
OUT = ROOT / 'research/amodal_occlusion_20261104/lpwocc'

def table(p, skip_until='FRAME'):
    lines = open(p, encoding='utf8', errors='replace').read().splitlines(); k = next(i for i, l in enumerate(lines) if l.startswith(skip_until)); rows = []
    for ln in lines[k + 1:]:
        v = [x for x in ln.strip().split(';') if x != '']
        if v: rows.append([float(x) for x in v])
    return rows

def load(s, v):
    st = ANN / f'LPW_{s}_{v}.mp4'
    E = np.array([r[1:6] for r in table(str(st) + 'pupil_eli.txt')], np.float64)                     # angle,cx,cy,w,h
    L = [np.array(r[2:]).reshape(-1, 2) for r in table(str(st) + 'lid_lm_2D.txt')]
    VP = np.array([r[1] for r in table(str(st) + 'validity_pupil.txt')]); VL = np.array([r[1] for r in table(str(st) + 'validity_lid.txt')])
    EM = {int(r[0]): int(r[1]) for r in table(str(st) + 'eye_movements.txt')}; em = np.array([EM.get(i + 1, 0) for i in range(len(E))])
    mp = MAP[f'{s}_{v}']; G = np.loadtxt(RAW / str(mp['lpw_subject']) / f"{mp['lpw_video']}.txt"); return E, L, VP, VL, em, G

# TEyeD LPW_{s}_{k} -> local LPW video: TEyeD numbers subjects in lexicographic folder order (1,10,11,..,19,2,20,..,9);
# matched globally by per-frame center agreement (median 1.5 px; second-best >= 25.6 px; 66/66 unique; equal frame counts).
MAP = json.loads((ROOT / 'data/cache/teyed_lpw/lpw_mapping.json').read_text(encoding='utf8'))

def upper_chain(lid):
    n = len(lid) // 2; a, b = lid[:n], lid[n:]
    return a if a[:, 1].mean() < b[:, 1].mean() else b

def occ_measure(e, lid):
    """fraction of ellipse boundary points above the upper-lid curve, and signed margin (lid_y - top_y) at the pupil column."""
    ang, cx, cy, w, h = e; up = upper_chain(lid); up = up[np.argsort(up[:, 0])]
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False); ca, sa = np.cos(np.radians(ang)), np.sin(np.radians(ang))
    x = cx + w / 2 * np.cos(t) * ca - h / 2 * np.sin(t) * sa; y = cy + w / 2 * np.cos(t) * sa + h / 2 * np.sin(t) * ca
    ly = np.interp(x, up[:, 0], up[:, 1], left=np.nan, right=np.nan)
    above = (y < ly); occ = float(np.mean(above[np.isfinite(ly)])) if np.isfinite(ly).any() else np.nan
    margin = float(np.nanmin(y - ly)) if np.isfinite(ly).any() else np.nan     # >0: whole ellipse below the lid
    return occ, margin

def main():
    OUT.mkdir(parents=True, exist_ok=True); res = {}; allrows = []
    for s in range(1, 23):
        for v in range(1, 4):
            E, L, VP, VL, em, G = load(s, v); n = len(E); occ = np.full(n, np.nan); mar = np.full(n, np.nan)
            for i in range(n):
                if VP[i] == 1 and VL[i] == 1 and E[i, 3] > 1: occ[i], mar[i] = occ_measure(E[i], L[i])
            r = np.sqrt(E[:, 3] * E[:, 4]) / 2; clean = (VP == 1) & (VL == 1) & (mar >= 8) & (em != 2)
            rel = np.full(n, np.nan)
            for i in range(n):
                lo, hi = max(0, i - 30), min(n, i + 31); ref = r[lo:hi][clean[lo:hi]]
                if len(ref) >= 5 and VP[i] == 1: rel[i] = r[i] / np.median(ref)
            dc = np.linalg.norm(E[:, 1:3] - G, axis=1)
            np.savez_compressed(OUT / f'lpw_{s}_{v}.npz', occ=occ, margin=mar, clean=clean, rel=rel, radius=r, vp=VP, vl=VL, em=em, dcenter=dc)
            res[f'{s}_{v}'] = dict(n=n, lid_points=int(len(L[0])), invalid_pupil=int((VP != 1).sum()), blink=int((em == 2).sum()), clean=int(clean.sum()),
                                   occ_ge_0_1=int((occ >= 0.1).sum()), occ_ge_0_3=int((occ >= 0.3).sum()), occ_ge_0_5=int((occ >= 0.5).sum()),
                                   center_vs_lpw_clean_med=float(np.median(dc[clean])) if clean.any() else None)
            allrows.append((occ, rel, dc, clean))
    occ = np.concatenate([a[0] for a in allrows]); rel = np.concatenate([a[1] for a in allrows]); dc = np.concatenate([a[2] for a in allrows]); cl = np.concatenate([a[3] for a in allrows])
    summ = dict(frames=int(len(occ)), clean=int(cl.sum()), center_vs_lpw_clean_median_px=float(np.median(dc[cl])),
                by_occ={f'{lo}-{hi}': dict(n=int(((occ >= lo) & (occ < hi)).sum()), rel_radius_med=float(np.nanmedian(rel[(occ >= lo) & (occ < hi)])) if ((occ >= lo) & (occ < hi)).any() else None,
                                           center_vs_lpw_med=float(np.nanmedian(dc[(occ >= lo) & (occ < hi)])) if ((occ >= lo) & (occ < hi)).any() else None)
                        for lo, hi in [(0.0, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 1.01)]})
    (OUT / 'audit.json').write_text(json.dumps(dict(summary=summ, videos=res), indent=1), encoding='utf8'); print(json.dumps(summ, indent=1))
    print('lid points', {v['lid_points'] for v in res.values()}, 'videos with >=50 occ>=0.3 frames:', sum(v['occ_ge_0_3'] >= 50 for v in res.values()),
          'subjects with any occ>=0.3:', len({k.split('_')[0] for k, v in res.items() if v['occ_ge_0_3'] > 0}))

if __name__ == '__main__':
    main()
