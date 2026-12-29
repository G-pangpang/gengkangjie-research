"""Non-trained baselines on the SAME VAL subset / reference as amodal_train.py (VAL subjects only; TEST untouched).
  label_modal : official landmark ellipse of the frame itself (modal definition)
  ellseg_all / ellseg_openeds : EllSeg author checkpoints, zero-shot, largest pupil component -> ellipse fit
Also: reference-noise control during eyelid motion (labels only, TRAIN+VAL subjects):
  clean->clean pairs at gap 1/2 whose eyelid margin changes by >= 3 px between the two frames.
Writes research/amodal_occlusion_20261104/baselines_val.json
"""
import sys, json, math, glob
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
ROOT = M.ROOT; OUT = M.OUT

class EllSeg:
    def __init__(self, w):
        src = ROOT / 'third_party/ellseg_source/EllSeg-master'; sys.path.insert(0, str(src)); np.int = int
        from models.RITnet_v3 import DenseNet2D
        self.net = DenseNet2D(); st = torch.load(src / f'weights/{w}.git_ok', map_location='cpu', weights_only=True)
        self.net.load_state_dict(st['state_dict'], strict=True); self.net.cuda().eval()
    @torch.inference_mode()
    def __call__(self, ims320):
        xs = [((g.astype(np.float32) - g.mean()) / max(g.std(), 1e-6)) for g in ims320]
        x = torch.from_numpy(np.stack(xs)[:, None]).cuda(); s4, s3, s2, s1, lat = self.net.enc(x); lg = self.net.dec(s4, s3, s2, s1, lat)
        seg = lg.argmax(1).cpu().numpy(); out = np.full((len(ims320), 5), np.nan, np.float32)
        for k in range(len(seg)):
            mk = (seg[k] == 2).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(mk, 8)
            if n < 2: continue
            c = max(cv2.findContours((lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
            if len(c) < 5: continue
            (ex, ey), (w, h), a = cv2.fitEllipse(c)
            # 320x240 pixel centre q -> native 2q+0.5
            out[k] = M.to_param(np.array([2 * ex + 0.5, 2 * ey + 0.5, w, h, math.radians(a)]))
        return out

def lid_motion_floor():
    res = {}
    for split in ['train', 'val']:
        for s in M.json.loads((M.DATA / 'manifest.json').read_text(encoding='utf8'))['split'][split]:
            f = glob.glob(str(ROOT / f'data/cache/IREye4Task_labels/eye*_sub{s}.txt'))[0]; a = np.loadtxt(f, skiprows=1); st = a[:, 1].astype(int)
            L = np.stack([a[:, 2:30], a[:, 30:58]], 2) - 1.0; n = len(a); m = np.full(n, np.nan); E = np.full((n, 3), np.nan)
            cand = np.where(st == 0)[0]
            for i in cand:
                if not np.isfinite(L[i]).all(): continue
                poly = L[i, 0:12].astype(np.float32).reshape(-1, 1, 2)
                m[i] = min(cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in L[i, 20:28])
                try: (cx, cy), (w, h), _ = cv2.fitEllipse(L[i, 20:28].astype(np.float32)); E[i] = [cx, cy, math.sqrt(w * h) / 2]
                except cv2.error: pass
            clean = (st == 0) & (m >= 8)
            # upper-lid motion proxy: vertical change of eyelid polygon centroid-top (mean y of points 0..12 upper half is order-dependent) -> use margin change
            for k in (1, 2):
                i = np.where(clean[:-k] & clean[k:])[0]
                moving = np.abs(m[i + k] - m[i]) >= 3
                d = np.linalg.norm(E[i + k, :2] - E[i, :2], axis=1); dr = np.abs(E[i + k, 2] / E[i, 2] - 1)
                for name, mk in [('still', ~moving), ('lid_moving', moving)]:
                    key = f'gap{k}_{name}'; res.setdefault(key, [[], []]); res[key][0] += d[mk].tolist(); res[key][1] += dr[mk].tolist()
    return {k: dict(n=len(v[0]), center_med=float(np.median(v[0])), center_p90=float(np.quantile(v[0], .9)), center_le5=float(np.mean(np.array(v[0]) <= 5) * 100),
                    absdiam_med=float(np.median(v[1]) * 100)) for k, v in res.items() if len(v[0])}

def main():
    va = M.Frames('val', False); idx = M.val_subset(va); ims = np.load(M.DATA / 'val_images.npy', mmap_mode='r')
    out = {}
    lab = np.stack([M.to_param(M.fit5(va.m['landmarks'][i][20:28])) if np.isfinite(va.m['landmarks'][i]).all() else np.full(5, np.nan, np.float32) for i in idx])
    out['label_modal'] = M.metrics(dict(pupil=lab, presence=np.ones(len(idx))), va, idx)
    for w in ['all', 'openeds']:
        es = EllSeg(w); P = np.concatenate([es([np.array(ims[i]) for i in idx[s:s + 32]]) for s in range(0, len(idx), 32)])
        # missing detections count as failures: put them far away
        miss = ~np.isfinite(P).all(1); P[miss] = np.array([-1000, -1000, 0, 0, 0], np.float32)
        out[f'ellseg_{w}'] = M.metrics(dict(pupil=P, presence=np.ones(len(idx))), va, idx); out[f'ellseg_{w}']['missing'] = int(miss.sum())
        del es; torch.cuda.empty_cache()
    out['reference_floor_lid_motion'] = lid_motion_floor()
    (OUT / 'baselines_val.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    for k in ['label_modal', 'ellseg_all', 'ellseg_openeds']:
        print(k, {c: (round(out[k][c]['macro']['C5'], 1), round(out[k][c]['macro']['absdiam'], 1)) for c in ['clean', 'mid', 'touch', 'state5'] if c in out[k]})
    print(json.dumps(out['reference_floor_lid_motion'], indent=1))

if __name__ == '__main__':
    main()
