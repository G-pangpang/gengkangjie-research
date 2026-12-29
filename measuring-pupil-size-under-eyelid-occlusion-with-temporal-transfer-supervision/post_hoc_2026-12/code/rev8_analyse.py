"""revision8_plan.md, analysis (CPU). Inputs: rev8/out/*.npz (rev8_infer.py), saved PuRe / EllSeg predictions, labels.
Writes analysis/results/rev8_end_to_end.json. Frozen helpers are imported from the archive code (pipeline, blocks, limits of agreement)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'rev6/project/experiments'))
import rev_common as C, rev_downstream as RD, rev3_downstream as R3
O = HERE.parent / 'rev8/out'; TEST = C.TEST; res = {}

def macro(v):
    v = np.array(v, float); v = v[np.isfinite(v)]; n = len(v)
    h = float(stats.t.ppf(.975, n - 1) * v.std(ddof=1) / np.sqrt(n)) if n > 1 else float('nan')
    return dict(mean=float(v.mean()), ci=[float(v.mean() - h), float(v.mean() + h)], n=n, per_subject=[float(x) for x in v])
def auc(open_p, closed_p):     # P(presence open > presence closed)
    r = stats.rankdata(np.r_[open_p, closed_p]); n1, n0 = len(open_p), len(closed_p); return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def meta(split):
    z = np.load(C.ROOT / f'data/cache/amodal_blink/{split}_meta.npz'); return {k: z[k] for k in z.files}

# ---- threshold (validation only)
m = meta('val'); P = np.load(O / 'blink_val.npz')['presence']; cl = (m['state'] >= 1) & (m['state'] <= 4); grid = np.round(np.arange(.05, .951, .05), 2)
ba = [np.mean([[((P[k][cl & (m['subject'] == s)] < t).mean() + (P[k][~cl & (m['subject'] == s)] >= t).mean()) / 2 for s in np.unique(m['subject'])] for k in range(3)]) for t in grid]
best = np.flatnonzero(np.isclose(ba, np.max(ba), atol=1e-9)); T = float(grid[best[np.argmin(np.abs(grid[best] - .5))]])
res['threshold'] = dict(chosen=T, balanced_accuracy=dict(zip(map(str, grid), map(float, ba)))); print('threshold', T, 'val balanced accuracy', max(ba), 'at 0.5', ba[9])

# ---- R8-A
F = {s: C.full_labels(s) for s in TEST}; Z = {s: np.load(O / f'sub{s}.npz') for s in TEST}
def strata(s):
    f = F[s]; st, mg = f['state'], f['margin']; closed = (st >= 1) & (st <= 4)
    return dict(closed=closed, nonclosed=~closed, clean=(st == 0) & (mg >= 8), nearlid=(st == 0) & (mg >= 4) & (mg < 8), contact=(st == 0) & (mg < 4), heavy=st == 5)
def table(flagged, valid):       # flagged[s]: list over seeds; returns % flagged closed per stratum
    out = {}
    for k in ['closed', 'nonclosed', 'clean', 'nearlid', 'contact', 'heavy']:
        out[k] = macro([np.mean([f[strata(s)[k] & valid[s]].mean() for f in flagged[s]]) * 100 for s in TEST])
    out['missed_closures'] = macro([100 - x for x in out['closed']['per_subject']]); return out
D1 = C.REV / 'downstream'; D3 = R3.D3; old1 = {s: np.load(D1 / f'sub{s}_pred.npz') for s in TEST}; old3 = {s: np.load(D3 / f'sub{s}_pred3.npz') for s in TEST}
fin = {s: np.isfinite(Z[s]['presence'][0]) for s in TEST}; need = {s: fin[s] & old3[s]['need'] for s in TEST}
A = {}
for nm, t in [('tts', T), ('tts_at_0.5', .5)]: A[nm] = table({s: [Z[s]['presence'][k] < t for k in range(3)] for s in TEST}, fin)
A['pure'] = table({s: [~np.isfinite(old1[s]['pure'])] for s in TEST}, fin)
A['taskrows_tts'] = table({s: [Z[s]['presence'][k] < T for k in range(3)] for s in TEST}, need)
A['taskrows_ellseg_released'] = table({s: [~np.isfinite(old3[s]['ellseg_zs'])] for s in TEST}, need)
A['taskrows_ellseg_tts_s0'] = table({s: [~np.isfinite(old3[s]['ellseg_tts_s0'])] for s in TEST}, need)
A['auc_tts'] = macro([np.mean([auc(Z[s]['presence'][k][fin[s] & strata(s)['nonclosed']], Z[s]['presence'][k][fin[s] & strata(s)['closed']]) for k in range(3)]) for s in TEST])
A['rows'] = {s: dict(rows=int(fin[s].sum()), closed=int((fin[s] & strata(s)['closed']).sum())) for s in TEST}; res['R8A'] = A

# ---- R8-B
m = meta('test'); z = np.load(O / 'blink_test.npz'); sub, row = m['subject'], m['row']; closed = (m['state'] >= 1) & (m['state'] <= 4); ep = m['episode'] >= 0
def dist(flag):
    d = np.full(len(row), 10 ** 6)
    for s in TEST:
        k = np.flatnonzero(sub == s); f = np.sort(row[k][flag[k]])
        if len(f): j = np.clip(np.searchsorted(f, row[k]), 1, len(f) - 1) if len(f) > 1 else np.zeros(len(k), int); d[k] = np.minimum(np.abs(row[k] - f[j - 1]), np.abs(row[k] - f[j]))
    return d
def margin_eval(flag, logr):
    err = np.abs(np.exp(logr) / m['ref_r'] - 1) * 100; d = dist(flag); ok = ep & ~flag & np.isfinite(m['ref_r']) & np.isfinite(err); out = dict(curve={}, kept={})
    for q in range(1, 11): out['curve'][q] = {int(s): float(np.median(err[ok & (sub == s) & (d == q)])) for s in TEST if (ok & (sub == s) & (d == q)).sum() >= 10}
    for p in (1, 2):
        out['kept'][p] = {int(s): dict(median=float(np.median(err[ok & (sub == s) & (d > p)])), over10=float((err[ok & (sub == s) & (d > p)] > 10).mean() * 100), n=int((ok & (sub == s) & (d > p)).sum()),
                          closed_share=float(closed[ok & (sub == s) & (d > p)].mean() * 100)) for s in TEST}
    E = pd.DataFrame(dict(e=m['episode'][ep], s=sub[ep], f=flag[ep])).groupby(['s', 'e'])['f'].any(); out['episodes_detected'] = {int(s): float(E[s].mean() * 100) for s in TEST}; return out
def agg(L):
    c = {q: float(np.mean([np.mean([x['curve'][q][s] for x in L]) for s in TEST if all(s in x['curve'][q] for x in L)])) for q in range(1, 11)}
    pad = next(p for p in range(0, 11) if all(c[q] <= 5 for q in range(p + 1, 11)))
    return dict(curve=c, required_padding=pad, kept={p: {k: macro([np.mean([x['kept'][p][s][k] for x in L]) for s in TEST]) for k in ('median', 'over10', 'n', 'closed_share')} for p in (1, 2)},
                episodes_detected=macro([np.mean([x['episodes_detected'][s] for x in L]) for s in TEST]))
res['R8B'] = dict(label_closure=agg([margin_eval(closed, z['logr'][k]) for k in range(3)]), predicted_closure=agg([margin_eval(z['presence'][k] < T, z['logr'][k]) for k in range(3)]),
                  predicted_closure_at_0_5=agg([margin_eval(z['presence'][k] < .5, z['logr'][k]) for k in range(3)]))

# ---- R8-C
rows, removed = [], {}
for s in TEST:
    f = F[s]; st = f['state']; cl = (st >= 1) & (st <= 4); lab = C.diam(f['pupil']); nd = old3[s]['need']; med = float(np.nanmedian(lab[f['clean']])); intask, v1, B = R3.blocks(s, len(st))
    def mk(x): x = np.asarray(x, float).copy(); x[~nd] = np.nan; return x
    S = {'LABEL': [RD.pipeline(mk(lab), st != 0, 6)], 'tts17_label': [RD.pipeline(mk(old1[s]['tts'][k]), cl, 1) for k in range(3)], 'pure100_label': [RD.pipeline(mk(old1[s]['pure']), cl, 6)],
         'pure100_own': [RD.pipeline(mk(old1[s]['pure']), np.zeros(len(st), bool), 6)]}
    for p, nm in ((1, 'tts17_own'), (2, 'tts33_own')): S[nm] = [RD.pipeline(mk(old1[s]['tts'][k]), Z[s]['presence'][k] < T, p) for k in range(3)]
    for nm, L in S.items(): removed.setdefault(nm, {})[s] = float(np.mean([rn[intask].mean() * 100 for _, rn in L]))
    for a, b, cond in B:
        r = dict(subject=s, cond=cond, start=a)
        for nm, L in S.items():
            v = []
            for y, _ in L:
                base = np.nanmean(y[a:a + 30]) if np.isfinite(y[a:a + 30]).sum() >= 10 else np.nan
                v.append(float((np.nanmean(y[a:b + 1]) - base) / med * 100) if np.isfinite(base) and np.isfinite(y[a:b + 1]).sum() >= 30 else np.nan)
            r[nm] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        rows.append(r)
E = pd.DataFrame(rows); res['R8C'] = {}
for p in removed:
    q = E[['subject', 'LABEL', p]].dropna() if p != 'LABEL' else E[['subject', 'LABEL']].dropna(); d = (q[p] - q['LABEL']).values; g = E.groupby(['subject', 'cond'])[p]; cm = g.mean().unstack()
    load = {t: float(np.nanmean(cm[t + 'H'] - cm[t + 'L'])) for t in ['cog', 'per', 'phy', 'com']}; h1, h2 = [], []
    for _, gg in E.groupby(['subject', 'cond']):
        v = gg.sort_values('start')[p].values; h = len(v) // 2
        if h >= 1 and np.isfinite(v[:h]).any() and np.isfinite(v[h:]).any(): h1.append(np.nanmean(v[:h])); h2.append(np.nanmean(v[h:]))
    res['R8C'][p] = dict(n=len(q), removed=macro([removed[p][s] for s in TEST]), bias=float(d.mean()), loa=[float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))],
                         loa_rm=list(R3.rm_loa(d, q['subject'].values)[1:3]) if p != 'LABEL' else [0, 0], load=load, split_half=float(np.corrcoef(h1, h2)[0, 1]))
C.jdump(res, HERE / 'results/rev8_end_to_end.json')
sh = lambda x: {k: round(v['mean'], 2) for k, v in x.items() if isinstance(v, dict) and 'mean' in v}
for k, v in A.items(): print('A', k, sh(v) if k not in ('auc_tts', 'rows') else v)
for k, v in res['R8B'].items(): print('B', k, {q: round(x, 1) for q, x in v['curve'].items()}, 'pad', v['required_padding'], 'episodes', round(v['episodes_detected']['mean'], 1), {p: sh(x) for p, x in v['kept'].items()})
for k, v in res['R8C'].items(): print('C', k, v['n'], round(v['removed']['mean'], 2), round(v['bias'], 2), np.round(v['loa'], 1), np.round(v['loa_rm'], 1), {a: round(b, 1) for a, b in v['load'].items()}, round(v['split_half'], 3))
