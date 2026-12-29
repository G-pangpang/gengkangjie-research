"""R6-A and R6-B of revision6_plan.md. Saved TEST blink predictions and labels only; no inference, no training.
Usage: python r6ab_physiology.py <analysis_inputs root> <out json>"""
import sys, json, glob, os, time
import numpy as np
from scipy import stats
B, OUTP = sys.argv[1], sys.argv[2]
R = B + r'\project\research\amodal_occlusion_20261104\blink'
m = np.load(B + r'\project\data\cache\amodal_blink\test_meta.npz'); m = {k: m[k] for k in m.files}
SHOW = ['label', 'pure', 'modal', 'cond', 'synth', 'ellseg_zeroshot', 'ellseg_clean', 'ellseg_tts', 'tts_only', 'tts']
runs = {}
for p in sorted(glob.glob(R + r'\test\preds\*.npy')):
    n = os.path.basename(p)[:-4]; a = n if n in ('pure', 'ellseg_zeroshot') else n.rsplit('_s', 1)[0]
    runs.setdefault(a, []).append(np.load(p)[:, 2].astype(np.float64))          # log radius
runs['label'] = [np.log(np.sqrt(m['label'][:, 2].astype(np.float64) * m['label'][:, 3]))]
subs = [int(s) for s in np.unique(m['subject'])]; T1, T2 = np.log(1.077), np.log(1.038)
sub, row, d, st = m['subject'], m['row'], m['d'], m['state']
i = np.arange(len(row) - 1); j = i + 1
base = (sub[i] == sub[j]) & (row[j] - row[i] == 1) & np.isin(st[i], [0, 5]) & np.isin(st[j], [0, 5]) & (d[i] >= 1) & (d[i] <= 10) & (d[j] >= 1) & (d[j] <= 10) & (np.abs(d[i] - d[j]) == 1)
i, j = i[base], j[base]; k = np.minimum(d[i], d[j]); ps = sub[i]
print('pairs', len(i), {int(x): int((k == x).sum()) for x in range(1, 10)}, flush=True)

def tci(v):
    v = np.asarray(v, float); n = len(v); mu = float(v.mean())
    if n < 2: return [mu, None, None]
    h = float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)); return [mu, mu - h, mu + h]

A = {}
for a in SHOW:
    per = {}            # per subject: seed-mean rates
    for s in subs:
        acc = {}
        for x in runs[a]:
            ch = np.abs(x[j] - x[i]); fin = np.isfinite(ch)
            for name, kk in [('k1', k == 1), ('k2', k == 2), ('floor', (k >= 6) & (k <= 9))]:
                sel = (ps == s) & kk; ok = sel & fin
                if ok.sum() < 10: continue
                acc.setdefault(name, []).append(dict(n=int(ok.sum()), missing=float(1 - ok.sum() / max(sel.sum(), 1)), t1=float(np.mean(ch[ok] > T1) * 100), t2=float(np.mean(ch[ok] > T2) * 100),
                                                     med=float(np.median(ch[ok]) * 100)))
        per[s] = {name: {q: float(np.mean([r[q] for r in v])) for q in ['n', 'missing', 't1', 't2', 'med']} for name, v in acc.items() if len(v) == len(runs[a])}
    A[a] = dict(per_subject=per, macro={name: {q: tci([per[s][name][q] for s in subs if name in per[s]]) for q in ['t1', 't2', 'med', 'missing']} for name in ['k1', 'k2', 'floor']},
                n_subjects={name: int(sum(name in per[s] for s in subs)) for name in ['k1', 'k2', 'floor']})

def versus(a, b, name='k1', q='t1'):
    us = [s for s in subs if name in A[a]['per_subject'][s] and name in A[b]['per_subject'][s]]
    dd = [A[a]['per_subject'][s][name][q] - A[b]['per_subject'][s][name][q] for s in us]
    return dict(n=len(us), a=float(np.mean([A[a]['per_subject'][s][name][q] for s in us])), b=float(np.mean([A[b]['per_subject'][s][name][q] for s in us])), lower=int(sum(x < 0 for x in dd)), diff=tci(dd))
cmpA = {b: versus('tts', b) for b in SHOW if b != 'tts'}
critA = all(cmpA[b]['a'] < cmpA[b]['b'] and cmpA[b]['lower'] >= 5 for b in ['label', 'pure', 'modal', 'cond'])

# R6-B: clean-label pairs, signed change towards the occlusion
lab = runs['label'][0]; clean = m['clean']; Bres = {}
# Amendment 1: e = rows to the nearest non-clean frame of the same subject; side from where that frame lies
e = np.full(len(row), 10 ** 6, np.int64); after = np.zeros(len(row), bool)
for s in subs:
    ks = np.where(sub == s)[0]; nc = np.sort(row[ks][~clean[ks]])
    if len(nc) == 0: continue
    pos = np.searchsorted(nc, row[ks]); lo = nc[np.clip(pos - 1, 0, len(nc) - 1)]; hi = nc[np.clip(pos, 0, len(nc) - 1)]
    dl = np.where(pos > 0, row[ks] - lo, 10 ** 6); dh = np.where(pos < len(nc), hi - row[ks], 10 ** 6)
    e[ks] = np.minimum(dl, dh); after[ks] = dh < dl           # nearest non-clean frame follows -> closing side
for gap in (1, 2):
    a_ = np.arange(len(row) - gap); b_ = a_ + gap
    ok = (sub[a_] == sub[b_]) & (row[b_] - row[a_] == gap) & clean[a_] & clean[b_] & np.isfinite(lab[a_]) & np.isfinite(lab[b_]) & (e[a_] != e[b_]) & (after[a_] == after[b_])
    a_, b_ = a_[ok], b_[ok]; closing = after[a_]
    near = np.where(e[b_] < e[a_], b_, a_); far = np.where(e[b_] < e[a_], a_, b_); sg = (lab[near] - lab[far]) * 100; dn = e[near]
    for side, sm in [('closing', closing), ('opening', ~closing)]:
        for zone, zm in [('adjacent', dn <= 2), ('control', dn >= 6)]:
            vals = {}
            for s in subs:
                kk = sm & zm & (sub[near] == s)
                if kk.sum() >= 10: vals[s] = dict(n=int(kk.sum()), median=float(np.median(sg[kk])), mean=float(np.mean(sg[kk])), abs_median=float(np.median(np.abs(sg[kk]))))
            Bres[f'gap{gap}_{side}_{zone}'] = dict(per_subject=vals, macro_median=tci([v['median'] for v in vals.values()]) if vals else None,
                                                   macro_mean=tci([v['mean'] for v in vals.values()]) if vals else None, n_pairs=int((sm & zm).sum()))
critB = all(Bres[f'gap{g}_{s}_adjacent']['macro_median'] is not None and abs(Bres[f'gap{g}_{s}_adjacent']['macro_median'][0]) <= 1.0 for g in (1, 2) for s in ('closing', 'opening'))

out = dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), plan='revision6_plan.md R6-A, R6-B', thresholds=dict(T1_pct=7.7, T2_pct=3.8), n_pairs=int(len(i)),
           R6A=dict(estimators=A, tts_vs=cmpA, criterion_met=bool(critA)), R6B=dict(strata=Bres, criterion_met=bool(critB)))
json.dump(out, open(OUTP, 'w', encoding='utf8'), indent=1)
print('R6-A  T1 rate %  k=1 | k=2 | floor   (T2 k=1)   median change k=1 %   missing k=1')
for a in SHOW:
    M = A[a]['macro']; print(f"  {a:16s} {M['k1']['t1'][0]:5.1f} | {M['k2']['t1'][0]:5.1f} | {M['floor']['t1'][0]:5.2f}   ({M['k1']['t2'][0]:5.1f})   {M['k1']['med'][0]:5.2f}   {M['k1']['missing'][0] * 100:4.1f}%  n_subj {A[a]['n_subjects']['k1']}")
print('  TTS lower than (subjects):', {b: f"{v['lower']}/{v['n']}" for b, v in cmpA.items()}, 'criterion', critA)
print('R6-B signed change towards occlusion, % (macro median [CI]); n pairs')
for kx, v in Bres.items(): print(f"  {kx:24s} {None if v['macro_median'] is None else [round(x, 2) for x in v['macro_median']]}  n={v['n_pairs']}")
print('  criterion', critB)
