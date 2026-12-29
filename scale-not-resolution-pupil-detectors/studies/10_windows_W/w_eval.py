"""Score W (criteria in footprint_public_20261211/协议_W.md).  python -I w_eval.py <footprint_public dir> <elevation_20261207 dir>
Pooling and fit copied from n_eval.py / l2_eval.py: bands <= 26 px, logistic in ln footprint with a free upper level, 50% point;
cluster bootstrap 500 (clusters: PupilEXT time blocks, MR-NIRP and IMVIA participants), seed 20261211.
PupilEXT windows are the frozen outputs of A4 / L2 / N (not re-run); MR-NIRP and IMVIA windows are new (out/).
Refuses to overwrite results_W.json."""
import sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
d = Path(sys.argv[1]); ev = Path(sys.argv[2]); outj = d / 'results_W.json'
assert not outj.exists(), 'results_W.json exists: scoring runs once'
DEVS = ['pupilext', 'mrnirp', 'imvia']; NEW = ['mrnirp', 'imvia']
# model -> (frozen PupilEXT file, new file stem)
M = {'3dv': (ev / 'A4_real_fov' / 'pupilext_original.npz', 'original'),
     'ritnet': (ev / 'A4_real_fov' / 'pupilext_ritnet.npz', 'ritnet'),
     'pure': (ev / 'A4_real_fov' / 'pupilext_pure.npz', 'pure'),
     **{f'strain_{k}': (ev / 'L_law' / f'pupilext_strain_{k}.npz', f'strain_{k}') for k in ('T0', 'Ts', 'Tsp')},
     **{f'ellseg_{k}': (ev / 'N_nets' / f'pupilext_ellseg_{k}.npz', f'ellseg_{k}') for k in ('openeds', 'nvgaze', 'riteyes', 'LPW', 'Fuhl', 'pupilnet', 'all')},
     **{f'leyes_{k}': (ev / 'N_nets' / f'pupilext_leyes_{k}.npz', f'leyes_{k}') for k in ('author', 'fullfield')}}
NETS_COUNTED = ['3dv', 'ritnet', 'strain_T0', 'strain_Ts', 'strain_Tsp'] + [f'ellseg_{k}' for k in ('openeds', 'nvgaze', 'riteyes', 'LPW', 'Fuhl', 'pupilnet', 'all')] + ['leyes_author']


def fit(x, y):
    def nll(p):
        top, m, w = 1 / (1 + np.exp(-p[0])), p[1], np.exp(p[2]); q = np.clip(top / (1 + np.exp(-(x - m) / w)), 1e-9, 1 - 1e-9)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).sum()
    best = None
    for m0 in (np.log(7.), np.log(12.)):
        r = minimize(nll, (3., m0, np.log(.1)), method='Nelder-Mead', options=dict(maxiter=3000))
        if best is None or r.fun < best.fun: best = r
    top, m, w = 1 / (1 + np.exp(-best.x[0])), best.x[1], np.exp(best.x[2])
    return float(np.exp(m - w * np.log(top / .5 - 1))) if top > .5 else float('nan')


Z = {m: {'pupilext': np.load(f)} | {g: np.load(d / 'out' / f'{g}_{stem}.npz') for g in NEW} for m, (f, stem) in M.items()}
T = Z['3dv']['pupilext']['T']; assert all((z['T'] == T).all() for zz in Z.values() for z in zz.values()); ti = {int(t): i for i, t in enumerate(T)}
out = {}; pooled = {}
for m in M:
    X, Y, C, Rr = [], [], [], []; o = {}
    for g in DEVS:
        z = Z[m][g]; v = z['valid']; ok = z['ok']; ra = z['ratio']
        o[g] = dict(pupils=int(v.shape[0]), valid=v.sum(0).tolist(),
                    M1=[round(float(ok[:, i][v[:, i]].mean() * 100), 1) if v[:, i].sum() >= 10 else None for i in range(len(T))],
                    diam_ratio_median=[round(float(np.nanmedian(ra[:, i][v[:, i]])), 3) if v[:, i].sum() >= 10 and np.isfinite(ra[:, i][v[:, i]]).any() else None for i in range(len(T))])
        tt = np.broadcast_to(T[None], v.shape); low = v & (tt <= 26)
        X.append(np.log(tt[low])); Y.append(ok[low].astype(float)); C.append(np.broadcast_to(np.char.add(g + ':', z['cluster'].astype(str))[:, None], v.shape)[low])
    band = []
    for t in (26, 34, 44):
        a = b = 0
        for g in DEVS:
            v = Z[m][g]['valid'][:, ti[t]]; a += int(Z[m][g]['ok'][:, ti[t]][v].sum()); b += int(v.sum())
        band.append(a / b * 100 if b else np.nan)
    # pooled diameter ratio and share within 10% per band (all three devices)
    pr, pw = [], []
    for i in range(len(T)):
        r_ = np.concatenate([Z[m][g]['ratio'][:, i][Z[m][g]['valid'][:, i]] for g in DEVS])
        pr.append(round(float(np.nanmedian(r_)), 3) if np.isfinite(r_).any() else None)
        pw.append(round(float(np.mean(np.abs(r_ - 1) <= .1) * 100), 1) if len(r_) else None)   # misses (nan) count as failures
    pooled[m] = (np.concatenate(X), np.concatenate(Y), np.concatenate(C))
    p50 = fit(*pooled[m][:2])
    o.update(p50=round(p50, 1) if np.isfinite(p50) else None, inband_M1=round(float(np.nanmean(band)), 1),
             evaluable=bool(np.nanmean(band) >= 70 and np.isfinite(p50)), pooled_diam_ratio_median=pr, pooled_diam_within10_pct=pw)
    out[m] = o
c = pooled['3dv'][2]; u = np.unique(c); idx = {m: [np.where(pooled[m][2] == k)[0] for k in u] for m in M}
rng = np.random.default_rng(20261211); B = {m: [] for m in M}
for _ in range(500):
    pick = rng.integers(0, len(u), len(u))
    for m in M:
        ii = np.concatenate([idx[m][j] for j in pick]); B[m].append(fit(pooled[m][0][ii], pooled[m][1][ii]))
ci = lambda v: [round(float(q), 1) for q in np.nanpercentile(v, [2.5, 97.5])] if np.isfinite(v).any() else None
for m in M: out[m]['p50_ci'] = ci(np.array(B[m])); out[m]['clusters'] = int(len(u))

g3 = out['3dv']
W1 = {g: [g3[g]['M1'][ti[t]] for t in (6, 8, 10) if g3[g]['valid'][ti[t]] >= 30] for g in NEW}
W2 = {g: [g3[g]['M1'][ti[t]] for t in (20, 26, 34, 44) if g3[g]['valid'][ti[t]] >= 30] for g in NEW}
dTs = ci(np.array(B['strain_Ts']) - np.array(B['strain_T0']))
g10 = {g: round(out['strain_Ts'][g]['M1'][ti[10]] - out['strain_T0'][g]['M1'][ti[10]], 1) for g in DEVS if out['strain_T0'][g]['valid'][ti[10]] >= 30}
evl = [m for m in NETS_COUNTED if out[m]['evaluable']]; P = {m: out[m]['p50'] for m in evl}
r13, r26 = g3['pooled_diam_ratio_median'][ti[13]], g3['pooled_diam_ratio_median'][ti[26]]
crit = dict(
    W1=dict(M1_le10px=W1, met=bool(all(len(v) > 0 and all(x < 50 for x in v) for v in W1.values()))),
    W2=dict(M1_ge20px=W2, met=bool(all(len(v) > 0 and all(x >= 70 for x in v) for v in W2.values()))),
    W3=dict(p50=g3['p50'], ci95=g3['p50_ci'], met=bool(g3['p50'] is not None and 10 <= g3['p50'] <= 16)),
    W4=dict(L1_gain_at_10px=g10, L1_met=bool(len(g10) > 0 and all(v >= 30 for v in g10.values())),
            L2_p50_Ts_minus_T0=None if out['strain_Ts']['p50'] is None or out['strain_T0']['p50'] is None else round(out['strain_Ts']['p50'] - out['strain_T0']['p50'], 1),
            L2_ci95=dTs, L2_met=bool(dTs is not None and dTs[1] < 0), prediction_holds=None),
    W5=dict(evaluable=evl, p50=P, spread=round(max(P.values()) - min(P.values()), 1) if len(P) >= 2 else None,
            lowest=min(P, key=P.get) if P else None, met=None),
    W6=dict(ratio_13px=r13, ratio_26px=r26, met=bool(r13 is not None and r26 is not None and r13 - r26 >= .05)))
crit['W4']['prediction_holds'] = bool(not crit['W4']['L1_met'] and not crit['W4']['L2_met'])
crit['W5']['met'] = bool(len(P) >= 4 and crit['W5']['spread'] > 4 and crit['W5']['lowest'] == 'ellseg_all')
res = dict(T=[int(t) for t in T], models=out, criteria=crit)
outj.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf8'); print(json.dumps(crit, ensure_ascii=False))
