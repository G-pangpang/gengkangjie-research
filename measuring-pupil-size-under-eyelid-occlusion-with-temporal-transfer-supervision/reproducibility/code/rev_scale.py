"""S1 (revision_prereg.json): causal pupil-size test by controlled down-scaling of IRE frames. Cached 320x240 images are scaled
by s about the image centre (BORDER_REFLECT101, as in training augmentation); references are transformed identically.
Clean frames (own label, gap 0; <= 300 per subject, seed 2026) and all heavily occluded frames with a reference.
Usage: rev_scale.py val | test   (test runs once; refuses to overwrite)."""
import sys, json, time, argparse
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2, rev_common as C

SCALES = [1.0, 0.8, 0.65, 0.5]; ARMS = ['tts', 'cond', 'synth']

def frames(split):
    ds = C.dataset(split); r = np.random.default_rng(C.RNG_SEED); sel = []
    ok = np.isfinite(ds.m['amodal_target']).all(1) & ds.valid
    for s in np.unique(ds.m['subject']):
        c = np.where((ds.m['subject'] == s) & (ds.cat == 0) & ok & (ds.m['target_gap'] == 0))[0]; sel += list(r.choice(c, min(300, len(c)), replace=False))
        sel += list(np.where((ds.m['subject'] == s) & (ds.cat == 3) & ok)[0])
    return ds, np.sort(np.array(sel))

@torch.no_grad()
def run(net, ims, kind, bs=64):
    net.eval(); P = []
    if kind == 'ellseg': bs = 16      # avoid the 7.8 GB EllSeg peak at batch 64
    for k in range(0, len(ims), bs):
        x = torch.from_numpy(((ims[k:k + bs].astype(np.float32) / 255.0 - 0.45) / 0.25)[:, None]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16): o = net(x)
        P.append(M2.ellseg_readout(o.float()) if kind == 'ellseg' else o['pupil'].float().cpu().numpy())
    P = np.concatenate(P); P[~np.isfinite(P).all(1)] = np.array([-1000, -1000, 0, 0, 0], np.float32); return P

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['val', 'test']); a = ap.parse_args()
    out_f = C.REV / f'scale_{a.split}.json'
    if a.split == 'test' and out_f.exists(): raise SystemExit('scaling test already run on TEST; refusing to overwrite')
    ds, sel = frames(a.split); base = np.stack([ds._img(int(i)) for i in sel]); R0 = C.reference(ds, sel); cat = ds.cat[sel]; sub = ds.m['subject'][sel]
    nets = {}
    for arm in ARMS:
        for s in range(3):
            n = M.Net(0).cuda(); n.load_state_dict(torch.load(M.OUT / 'runs' / f'{arm}_s{s}' / 'best.pt', weights_only=True)); nets[f'{arm}_s{s}'] = (n, 'unet')
    nets['ellseg_zs'] = (M2.EllSegNet().cuda(), 'ellseg')
    res = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), n=int(len(sel)), counts={'clean': int((cat == 0).sum()), 'state5': int((cat == 3).sum())}, scales={})
    for sc in SCALES:
        A = np.float32([[sc, 0, 159.5 * (1 - sc)], [0, sc, 119.5 * (1 - sc)]])
        ims = np.stack([cv2.warpAffine(im, A, (320, 240), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101) for im in base])   # same warp as training augmentation
        R = R0.copy(); R[:, 0] = sc * (R0[:, 0] - 319.5) + 319.5; R[:, 1] = sc * (R0[:, 1] - 239.5) + 239.5; R[:, 2] = R0[:, 2] + np.log(sc)
        res['scales'][str(sc)] = {'ref_radius_px_median': {c: float(np.median(np.exp(R[cat == k, 2]))) for c, k in [('clean', 0), ('state5', 3)]}}
        for name, (net, kd) in nets.items():
            P = run(net, ims, kd); ce, de, _ = C.frame_errors(P, R); r_ = {}
            for c, k in [('clean', 0), ('state5', 3)]:
                per = {}
                for s in np.unique(sub):
                    m = (cat == k) & (sub == s)
                    if m.sum() >= 5: per[int(s)] = dict(bias=float(np.median(de[m]) * 100), absdiam=float(np.median(np.abs(de[m])) * 100), C5=float(np.mean(ce[m] <= 5 * sc) * 100))
                r_[c] = per
            res['scales'][str(sc)][name] = r_
        print('scale', sc, {nm: round(float(np.mean([v['bias'] for v in res['scales'][str(sc)][nm]['state5'].values()])), 1) for nm in nets}, flush=True)
    summ = {}
    for arm in ARMS + ['ellseg_zs']:
        ks = [arm] if arm == 'ellseg_zs' else [f'{arm}_s{s}' for s in range(3)]; summ[arm] = {}
        for sc in SCALES:
            summ[arm][str(sc)] = {c: {q: float(np.mean([np.mean([res['scales'][str(sc)][k][c][s][q] for k in ks]) for s in res['scales'][str(sc)][ks[0]][c]])) for q in ['bias', 'absdiam']} for c in ['clean', 'state5']}
    res['summary'] = summ
    tb = [summ['tts'][str(s)]['state5']['bias'] for s in SCALES]; cb = [summ['tts'][str(s)]['clean']['bias'] for s in SCALES]
    res['S1'] = dict(state5_bias_by_scale=tb, clean_bias_by_scale=cb, monotonic=bool(all(tb[i + 1] > tb[i] for i in range(len(tb) - 1))), exceeds_10_at_0_5=bool(tb[-1] > 10),
                     clean_within_5=bool(all(-5 <= x <= 5 for x in cb)))
    res['S1']['pass_'] = bool(res['S1']['monotonic'] and res['S1']['exceeds_10_at_0_5'] and res['S1']['clean_within_5'])
    out_f.write_text(json.dumps(res, indent=1), encoding='utf8')
    for arm, v in summ.items(): print(arm, {s: (round(x['state5']['bias'], 1), round(x['clean']['bias'], 1), round(x['state5']['absdiam'], 1)) for s, x in v.items()})
    print('S1', res['S1'])

if __name__ == '__main__':
    main()
