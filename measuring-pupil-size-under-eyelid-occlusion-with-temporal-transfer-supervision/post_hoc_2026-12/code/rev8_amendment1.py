"""revision8_plan.md, amendment 1: reproduction distribution, R8-D (EllSeg + TTS diameters with the U-Net presence output) and R8-E
(false closures on SE-Occ). Runs rev8_analyse.py first (same outputs). Writes results/rev8_amendment1.json."""
import sys, json
from pathlib import Path
import numpy as np, torch
import rev8_analyse as A
from rev8_analyse import C, RD, R3, TEST, T, Z, O, macro, m, z, sub, closed, F, old1, old3, margin_eval, agg
import amodal_train as M
torch.set_num_threads(6); res = {}
B = M.OUT / 'blink/test/preds'; old = np.stack([np.load(B / f'tts_s{k}.npy')[:, 2] for k in range(3)]); d = np.abs(np.expm1(z['logr'] - old)) * 100
res['reproduction_blink_test_pct'] = dict(median=float(np.median(d)), p99=float(np.percentile(d, 99)), p999=float(np.percentile(d, 99.9)), max=float(d.max()), median_nonclosed=float(np.median(d[:, ~closed])), max_nonclosed=float(d[:, ~closed].max()))
# R8-D blink
e = np.load(B / 'ellseg_tts_s0.npy').astype(float); lr = np.where(e[:, 0] <= -999, np.nan, e[:, 2]); pr = z['presence'][0]
res['R8D_blink'] = dict(label_closure=agg([margin_eval(closed, lr)]), unet_closure=agg([margin_eval(pr < T, lr)]), own_failures=agg([margin_eval(~np.isfinite(lr), lr)]) if (~np.isfinite(lr)).any() else None)
# R8-D tasks
import pandas as pd
rows, removed = [], {}
for s in TEST:
    f = F[s]; st = f['state']; cl = (st >= 1) & (st <= 4); lab = C.diam(f['pupil']); nd = old3[s]['need']; med = float(np.nanmedian(lab[f['clean']])); intask, v1, Bk = R3.blocks(s, len(st))
    mk = lambda x: np.where(nd, np.asarray(x, float), np.nan); E0 = old3[s]['ellseg_tts_s0']; P = Z[s]['presence'][0] < T
    S = {'LABEL': RD.pipeline(mk(lab), st != 0, 6), 'ell17_label': RD.pipeline(mk(E0), cl, 1), 'ell17_unet': RD.pipeline(mk(E0), P, 1), 'ell33_unet': RD.pipeline(mk(E0), P, 2), 'ell17_own': RD.pipeline(mk(E0), np.zeros(len(st), bool), 1)}
    for nm, (_, rn) in S.items(): removed.setdefault(nm, []).append(float(rn[intask].mean() * 100))
    for a, b, cond in Bk:
        r = dict(subject=s, cond=cond)
        for nm, (y, _) in S.items():
            base = np.nanmean(y[a:a + 30]) if np.isfinite(y[a:a + 30]).sum() >= 10 else np.nan
            r[nm] = float((np.nanmean(y[a:b + 1]) - base) / med * 100) if np.isfinite(base) and np.isfinite(y[a:b + 1]).sum() >= 30 else np.nan
        rows.append(r)
D = pd.DataFrame(rows); res['R8D_task'] = {}
for p in list(removed)[1:]:
    q = D[['subject', 'LABEL', p]].dropna(); dd = (q[p] - q['LABEL']).values
    res['R8D_task'][p] = dict(n=len(q), removed=macro(removed[p]), bias=float(dd.mean()), loa_rm=[float(x) for x in R3.rm_loa(dd, q['subject'].values)[1:3]])
# R8-E
mt = np.load(M.ROOT / 'data/cache/swifteye/meta.npz', allow_pickle=True); print({k: mt[k].shape for k in mt.files})
ims = np.load(M.ROOT / 'data/cache/swifteye/images.npy'); pres = []
for k in range(3):
    n = M.Net(0).cuda(); n.load_state_dict(torch.load(M.OUT / f'runs/tts_s{k}/best.pt', weights_only=True)); n.eval(); q = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(ims), 128): q.append(torch.sigmoid(n(torch.from_numpy(((ims[i:i + 128].astype(np.float32) / 255 - .45) / .25)[:, None]).cuda())['presence']).float().cpu().numpy())
    pres.append(np.concatenate(q))
pres = np.stack(pres); key = [k for k in mt.files if 'occ' in k.lower()]; print('occlusion key', key); oc = mt[key[0]].astype(float)
res['R8E'] = {f'thr{t}': {n: dict(n=int(k.sum()), flagged=float((pres[:, k] < t).mean() * 100), per_seed=((pres[:, k] < t).mean(1) * 100).tolist()) for n, k in [('<0.25', oc < .25), ('0.25-0.5', (oc >= .25) & (oc < .5)), ('0.5-0.8', (oc >= .5) & (oc < .8)), ('>=0.8', oc >= .8), ('all', oc >= -9)]} for t in (T, .5)}
C.jdump(res, A.HERE / 'results/rev8_amendment1.json')
sh = lambda v: ({q: round(x, 1) for q, x in v['curve'].items()}, 'pad', v['required_padding'], round(v['episodes_detected']['mean'], 1), {p: A.sh(x) for p, x in v['kept'].items()})
print(json.dumps(res['reproduction_blink_test_pct'])); [print('D', k, *sh(v)) for k, v in res['R8D_blink'].items() if v]
for k, v in res['R8D_task'].items(): print('D', k, v['n'], round(v['removed']['mean'], 2), round(v['bias'], 2), np.round(v['loa_rm'], 1))
print(json.dumps(res['R8E'], indent=0))
f3 = lambda v: f"{v['mean']:.2f} ({v['ci'][0]:.2f}, {v['ci'][1]:.2f}) " + str(np.round(v['per_subject'], 2).tolist())
for a in ('tts', 'tts_at_0.5', 'pure', 'taskrows_tts', 'taskrows_ellseg_released', 'taskrows_ellseg_tts_s0'):
    for k in ('missed_closures', 'nonclosed', 'contact', 'heavy'): print(a, k, f3(A.A[a][k]))
for k, v in A.res['R8C'].items(): print(k, 'removed', f3(v['removed']))
