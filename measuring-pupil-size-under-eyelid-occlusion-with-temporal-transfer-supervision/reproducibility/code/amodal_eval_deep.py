"""Deep-occlusion diameter evaluation (independent of the +-2-row TTS targets).
For each occluded frame (state5 or state0 with margin<4) in the cache whose occlusion episode is bracketed by CLEAN frames
(margin>=8) before and after, with total bracket span <= 30 rows (0.5 s @60Hz), the reference mean-radius (sqrt(ab)) is the
linear interpolation of the two bracketing clean labels. Centers are NOT interpolated (eye moves during lid motion).
Reported by distance (rows) to the nearest clean frame: 1-2 (TTS-supervised range), 3-6, 7-15.
Noise floor: the same interpolation applied to clean frames that sit between two other clean frames at the same spans.
Usage: amodal_eval_deep.py val            (TEST only with --allow-test and final_freeze.json present)
"""
import sys, json, glob, math, argparse
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2
BINS = [(1, 2), (3, 6), (7, 15)]

def labels(sub):
    f = glob.glob(str(M.ROOT / f'data/cache/IREye4Task_labels/eye*_sub{sub}.txt'))[0]; a = np.loadtxt(f, skiprows=1); st = a[:, 1].astype(int)
    L = np.stack([a[:, 2:30], a[:, 30:58]], 2) - 1.0; n = len(a); m = np.full(n, np.nan); r = np.full(n, np.nan)
    for i in np.where(st == 0)[0]:
        if not np.isfinite(L[i]).all(): continue
        poly = L[i, 0:12].astype(np.float32).reshape(-1, 1, 2); m[i] = min(cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in L[i, 20:28])
        try: (_, _), (w, h), _ = cv2.fitEllipse(L[i, 20:28].astype(np.float32)); r[i] = math.sqrt(w * h) / 2
        except cv2.error: pass
    return st, (st == 0) & (m >= 8) & np.isfinite(r), r

def build(ds):
    sel, ref, dist, kind = [], [], [], []
    for s in np.unique(ds.m['subject']):
        st, clean, r = labels(int(s)); ci = np.where(clean)[0]
        rows = ds.m['row']; mk = np.where(ds.m['subject'] == s)[0]
        for j in mk:
            i = int(rows[j]); c = ds.cat[j]
            if c in (2, 3):
                b = ci[ci < i]; a_ = ci[ci > i]
                if len(b) == 0 or len(a_) == 0: continue
                tb, ta = b[-1], a_[0]
                if ta - tb > 30: continue
                w = (i - tb) / (ta - tb); sel.append(j); ref.append((1 - w) * r[tb] + w * r[ta]); dist.append(min(i - tb, ta - i)); kind.append(int(c))
            elif c == 0 and clean[i]:
                # floor: pretend this clean frame is hidden; bracket by clean frames at random spans d before/after
                for d in (2, 5, 10):
                    if i - d >= 0 and i + d < len(clean) and clean[i - d] and clean[i + d]:
                        sel.append(j); ref.append(0.5 * (r[i - d] + r[i + d])); dist.append(-d); kind.append(0); break
    return np.array(sel), np.array(ref), np.array(dist), np.array(kind)

def run_preds(ds, idx, run):
    spec = json.loads((run / 'complete.json').read_text(encoding='utf8'))
    arm = spec['arm']; kind = 'ellseg' if arm.startswith('ellseg') else 'unet'
    net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda()
    net.load_state_dict(torch.load(run / 'best.pt', weights_only=True)); return M2.predict2(net, ds, idx, kind)['pupil']

def summarize(P, ds, sel, ref, dist, kind):
    rr = np.exp(P[:, 2]); e = np.abs(rr / ref - 1) * 100; sub = ds.m['subject'][sel]; out = {}
    def macro(mk):
        v = [np.median(e[mk & (sub == s)]) for s in np.unique(sub) if (mk & (sub == s)).sum() >= 5]
        return dict(n=int(mk.sum()), absdiam_med_macro=float(np.mean(v)) if v else None, within5pct=float(np.mean(e[mk] <= 5) * 100) if mk.any() else None)
    for lo, hi in BINS:
        for k, nm in [(3, 'state5'), (2, 'touch')]:
            out[f'{nm}_d{lo}-{hi}'] = macro((kind == k) & (dist >= lo) & (dist <= hi))
    for d in (2, 5, 10): out[f'floor_clean_span{d}'] = macro((kind == 0) & (dist == -d))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('split'); ap.add_argument('--allow-test', action='store_true'); a = ap.parse_args()
    if a.split == 'test': assert a.allow_test and (M.OUT / 'final_freeze.json').exists(), 'TEST locked'
    ds = M.Frames(a.split, False); sel, ref, dist, kind = build(ds); print('frames', len(sel), {k: int((kind == k).sum()) for k in [0, 2, 3]}, flush=True)
    res = {}
    lab = np.stack([M.to_param(M.fit5(ds.m['landmarks'][j][20:28])) for j in sel]); res['label_modal'] = summarize(lab, ds, sel, ref, dist, kind)
    for w in ['all']:
        es = M2.EllSegNet(); es.net.load_state_dict(torch.load(M.ROOT / f'third_party/ellseg_source/EllSeg-master/weights/{w}.git_ok', weights_only=True)['state_dict']); es.cuda()
        res[f'ellseg_{w}_zeroshot'] = summarize(M2.predict2(es, ds, sel, 'ellseg')['pupil'], ds, sel, ref, dist, kind); del es
    for run in sorted((M.OUT / 'runs').glob('*_s[0-9]')):
        if not (run / 'complete.json').exists(): continue
        res[run.name] = summarize(run_preds(ds, sel, run), ds, sel, ref, dist, kind); print(run.name, {k: v['absdiam_med_macro'] for k, v in res[run.name].items() if k.startswith('state5')}, flush=True)
    (M.OUT / f'deep_eval_{a.split}.json').write_text(json.dumps(res, indent=1), encoding='utf8')

if __name__ == '__main__':
    main()
