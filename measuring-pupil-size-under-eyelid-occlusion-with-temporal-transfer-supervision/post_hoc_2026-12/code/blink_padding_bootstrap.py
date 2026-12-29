"""Post hoc (2026-12-03): bootstrap uncertainty of the required blink padding (Table 5), from saved TEST blink predictions only.
No inference, no training. Reproduces the frozen point estimates first (asserts equality with blink/test_results.json),
then resamples (a) subjects, (b) subjects then blink episodes within subject. Criterion and definitions as in amodal_blink_eval.py:
required padding p = smallest p such that the subject-macro median |diameter error| <= 5% at every d in (p, 10] (bins need >= 3 subjects).
p = 10 means the criterion was not reached within 10 frames (reported as '> 10 frames' in the paper).
Usage: python blink_padding_bootstrap.py <analysis_inputs root> <out json>  [n_boot]
"""
import sys, json, time
import numpy as np
B, OUTP = sys.argv[1], sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
R = B + r'\project\research\amodal_occlusion_20261104\blink'
m = np.load(B + r'\project\data\cache\amodal_blink\test_meta.npz'); m = {k: m[k] for k in m.files}
DMAX, TAU = 10, 5.0
SHOW = ['label', 'pure', 'modal', 'cond', 'synth', 'ellseg_zeroshot', 'ellseg_clean', 'ellseg_tts', 'tts', 'tts_only']
import glob, os
runs = {}
for p in sorted(glob.glob(R + r'\test\preds\*.npy')):
    n = os.path.basename(p)[:-4]; a = n if n in ('pure', 'ellseg_zeroshot') else n.rsplit('_s', 1)[0]
    runs.setdefault(a, []).append(np.load(p)[:, 2])
runs['label'] = [np.log(np.sqrt(m['label'][:, 2] * m['label'][:, 3]))]
scored = (m['episode'] >= 0) & (m['d'] >= 1) & (m['d'] <= DMAX) & np.isin(m['state'], [0, 5]) & np.isfinite(m['ref_r'])
subs = np.unique(m['subject'])
# per method, per run: absolute error per row
ERR = {a: [np.abs(np.exp(x) / m['ref_r'] - 1) * 100 for x in runs[a]] for a in SHOW}
# index: rows grouped by (subject, d), and episode id for each row
idx = {}
for s in subs:
    for d in range(1, DMAX + 1):
        k = np.where(scored & (m['subject'] == s) & (m['d'] == d))[0]
        idx[(int(s), d)] = k

def subj_curve(a, s, rows_by_d):
    """seed-mean of per-subject median |err| at each d; None where < 10 finite rows in any seed"""
    out = {}
    for d in range(1, DMAX + 1):
        k = rows_by_d[d]; vals = []
        for e in ERR[a]:
            v = e[k]; v = v[np.isfinite(v)]
            if len(v) < 10: vals = None; break
            vals.append(np.median(v))
        if vals is not None: out[d] = float(np.mean(vals))
    return out

def preq(curves_list):
    """curves_list: list over (resampled) subjects of {d: value}; returns required padding"""
    macro = {}
    for d in range(1, DMAX + 1):
        v = [c[d] for c in curves_list if d in c]
        macro[d] = (float(np.mean(v)), len(v)) if v else None
    for p in range(0, DMAX + 1):
        if all(macro[d][0] <= TAU for d in range(p + 1, DMAX + 1) if macro[d] and macro[d][1] >= 3): return p, macro
    return DMAX + 1, macro

# 1) reproduce point estimates
base = {a: {int(s): subj_curve(a, int(s), {d: idx[(int(s), d)] for d in range(1, DMAX + 1)}) for s in subs} for a in SHOW}
ref = json.load(open(R + r'\test_results.json'))
point = {}
for a in SHOW:
    p, macro = preq(list(base[a].values())); point[a] = dict(p=p, d1=macro[1][0])
    assert p == ref['required_padding_rows'][a], (a, p, ref['required_padding_rows'][a])
    assert abs(macro[1][0] - ref['curves'][a]['1']['macro']) < 1e-6, (a, macro[1][0], ref['curves'][a]['1']['macro'])
print('point estimates reproduced:', {a: v['p'] for a, v in point.items()}, flush=True)

rng = np.random.default_rng(2026)
# episodes within subject and the rows belonging to each episode, by d
ep_rows = {}
for s in subs:
    s = int(s); eps = np.unique(m['episode'][scored & (m['subject'] == s)])
    ep_rows[s] = {int(e): {d: np.where(scored & (m['subject'] == s) & (m['episode'] == e) & (m['d'] == d))[0] for d in range(1, DMAX + 1)} for e in eps}

def boot(mode):
    P = {a: [] for a in SHOW}; D1 = {a: [] for a in SHOW}; t0 = time.time()
    for b in range(NB):
        ss = rng.choice(subs, len(subs), replace=True)
        if mode == 'subject':
            for a in SHOW:
                p, macro = preq([base[a][int(s)] for s in ss]); P[a].append(p); D1[a].append(macro[1][0])
        else:
            rows = []
            for s in ss:
                s = int(s); eps = list(ep_rows[s]); pick = rng.choice(eps, len(eps), replace=True)
                rows.append({d: np.concatenate([ep_rows[s][e][d] for e in pick]) for d in range(1, DMAX + 1)})
            for a in SHOW:
                p, macro = preq([subj_curve(a, None, r) for r in rows]); P[a].append(p); D1[a].append(macro[1][0])
        if (b + 1) % 200 == 0: print(f'{mode} {b + 1}/{NB} {time.time() - t0:.0f}s', flush=True)
    res = {}
    for a in SHOW:
        p = np.array(P[a]); d1 = np.array(D1[a])
        res[a] = dict(p_median=float(np.median(p)), p_ci95=[float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5))],
                      p_dist={int(k): float(np.mean(p == k)) for k in np.unique(p)}, prob_p_le_1=float(np.mean(p <= 1)), prob_p_ge_10=float(np.mean(p >= 10)),
                      d1_ci95=[float(np.percentile(d1, 2.5)), float(np.percentile(d1, 97.5))])
    res['pairwise_prob_tts_less'] = {a: float(np.mean(np.array(P['tts']) < np.array(P[a]))) for a in SHOW if a != 'tts'}
    res['pairwise_prob_tts_less_or_equal'] = {a: float(np.mean(np.array(P['tts']) <= np.array(P[a]))) for a in SHOW if a != 'tts'}
    return res

out = dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), status='post hoc, saved TEST predictions only; no inference',
           n_boot=NB, seed=2026, tau=TAU, dmax=DMAX, point=point,
           note='p = 10 means not reached within 10 frames (paper: > 10 frames); 1 frame = 16.7 ms',
           subject_bootstrap=boot('subject'))
if 'hier' in sys.argv[4:]: out['hierarchical_bootstrap'] = boot('hier')
json.dump(out, open(OUTP, 'w', encoding='utf8'), indent=1)
for mode in [k for k in ['subject_bootstrap', 'hierarchical_bootstrap'] if k in out]:
    print(mode)
    for a in SHOW:
        r = out[mode][a]; print(f"  {a:16s} p={point[a]['p']:2d}  CI {r['p_ci95']}  P(p<=1)={r['prob_p_le_1']:.3f}  P(p>=10)={r['prob_p_ge_10']:.3f}  d1 CI {[round(x, 1) for x in r['d1_ci95']]}")
    print('  P(tts < other):', {k: round(v, 3) for k, v in out[mode]['pairwise_prob_tts_less'].items()})
