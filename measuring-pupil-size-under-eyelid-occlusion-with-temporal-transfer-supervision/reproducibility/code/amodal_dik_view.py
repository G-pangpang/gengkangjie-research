"""Direction One: POST-HOC qualitative view of DK-Occ occluded frames (failure analysis; no metrics, no decisions).
Rows 1-2: small-pupil subjects (radius quartile Q1 in dkocc/posthoc.json), row 3: large-pupil subjects (Q4). Fixed seed.
Green = reference (TEyeD ellipse of nearest clean frame), yellow = TEyeD label on this frame, red = tts_s0, blue = ellseg_tts_s0, magenta = EllSeg zero-shot.
Output: research/amodal_occlusion_20261104/dkocc/view_small_vs_large.jpg
"""
import sys, json, math
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2
from amodal_dik_eval import DS, C
D = M.OUT / 'dkocc'

def ell(p, s):   # param (640 frame) -> cv2 ellipse on the 320x240 image scaled by s
    cx, cy, rho, ex, ey = [float(v) for v in p]; eps = min(math.hypot(ex, ey), 0.9); ab = math.exp(2 * rho); a = math.sqrt(ab / (1 - eps)); b = a * (1 - eps); t = math.degrees(math.atan2(ey, ex) / 2)
    return ((cx / 2 * s, cy / 2 * s), (2 * a / 2 * s, 2 * b / 2 * s), t)

def main():
    P = json.loads((D / 'posthoc.json').read_text(encoding='utf8')); mz = np.load(C / 'meta.npz'); m = {k: mz[k] for k in mz.files}
    sc = 640 / m['hw'][:, 0]; rr = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * sc
    rad = {str(t): float(np.median(rr[(m['subject'] == t) & (m['kind'] == 'clean')])) for t in np.unique(m['subject']) if ((m['subject'] == t) & (m['kind'] == 'clean')).any()}
    lo, hi = P['by_radius_quartile']['Q1']['radius_range'][1], P['by_radius_quartile']['Q4']['radius_range'][0]
    rng = np.random.default_rng(7); occ = m['kind'] == 'occ'
    small = np.where(occ & np.isin(m['subject'], [t for t, r in rad.items() if r <= lo]))[0]; large = np.where(occ & np.isin(m['subject'], [t for t, r in rad.items() if r >= hi]))[0]
    idx = np.concatenate([rng.choice(small, 8, replace=False), rng.choice(large, 4, replace=False)]); ds = DS()
    preds = {}
    for name, kind in [('tts_s0', 'unet'), ('ellseg_tts_s0', 'ellseg'), ('zs', 'ellseg')]:
        if name == 'zs': net = M2.EllSegNet().cuda()
        else:
            net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(0)).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / name / 'best.pt', weights_only=True))
        preds[name] = M2.predict2(net, ds, idx, kind)['pupil']; del net; torch.cuda.empty_cache()
    S = 2; tiles = []
    for k, j in enumerate(idx):
        im = cv2.resize(cv2.cvtColor(np.array(ds.ims[j]), cv2.COLOR_GRAY2BGR), (640, 480), interpolation=cv2.INTER_NEAREST); s = 320 / m['hw'][j][0] * S
        for e, col in [(m['ref'][j], (0, 255, 0)), (m['label'][j], (0, 255, 255))]:
            cx, cy, a, b, ang = [float(v) for v in e]; cv2.ellipse(im, ((cx * s, cy * s), (2 * a * s, 2 * b * s), ang), col, 1)
        for name, col in [('tts_s0', (0, 0, 255)), ('ellseg_tts_s0', (255, 0, 0)), ('zs', (255, 0, 255))]:
            cv2.ellipse(im, ell(preds[name][k], S), col, 1)
        r_ref = math.sqrt(m['ref'][j][2] * m['ref'][j][3]) * sc[j]; d = {n: (math.exp(preds[n][k][2]) / r_ref - 1) * 100 for n in preds}
        cv2.putText(im, f"{m['subject'][j]} occ={m['occ'][j]:.2f} r640={r_ref:.0f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(im, f"tts {d['tts_s0']:+.0f}%  ell_tts {d['ellseg_tts_s0']:+.0f}%  zs {d['zs']:+.0f}%", (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(im)
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
    (D / 'view_small_vs_large.jpg').write_bytes(cv2.imencode('.jpg', grid, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()); print('saved', idx.tolist())

if __name__ == '__main__':
    main()
