"""Score SpectroSense exactly as frozen in research/v2_external3_spectrosense_20261111/协议_冻结.md (labels read only here).

  python spectrosense_eval.py --annotator A            (real scoring: refuses unless pass 1 is complete; run ONCE)
  python spectrosense_eval.py --test-ann <fake.jsonl>  (pipeline test with synthetic labels; writes nothing)
Statistics: subject-cluster bootstrap (83 clusters, 5000 reps, seed 20261112); a paired difference is the mean over
subjects of the within-subject mean difference (subjects with >=1 item in the stratum); method M1 values are pooled.
"""
import common
import json, argparse, hashlib
from pathlib import Path
import numpy as np
import spectrosense_run as SR
import pure_eval as PV
from mh_canon import lb_params

SEED = 20261112; NB = 5000; D_SRC = 43.925716400146484


def ann(path, n):
    rows = [json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip()]
    by = {r['item']: r for r in rows}
    return by


def methods(items):
    P = SR.PRED; M = {}; n = len(items)
    for model in SR.MODELS:
        z0 = dict(np.load(P / f'{model}_v10.npz')); z1 = dict(np.load(P / f'{model}_v11.npz'))
        M[f'{model}:H0'] = (z0['found_h0'], z0['centre3'][:, 0]); M[f'{model}:H1'] = (z0['found_h1'], np.where(z0['pv_h1'][:, None], z0['centre_h1'], np.nan))
        M[f'{model}:v10'] = (z0['found'], z0['centre']); M[f'{model}:v11'] = (z1['found'], z1['centre']); M[f'{model}:v11_any'] = (z1['found_any'], z1['centre'])
    zc = dict(np.load(P / 'classic.npz'))
    zc['shapes'] = np.array([(480, 640) if it['kind'] == 'still' else (240, 320) for it in items])   # image (H, W) for the in-image test
    for cfg, rules in PV.RULES.items():
        for r in rules:
            for coord in ['raw', 'fix']: M[f'{cfg}_{r}@{coord}'] = PV.found_centre(zc, cfg, r, coord)
    zv = dict(np.load(P / 'video.npz')); vf = np.zeros(n, bool); vc = np.full((n, 2), np.nan); pf = {'any': np.zeros(n, bool), 't066': np.zeros(n, bool)}; pc = np.full((n, 2), np.nan)
    for j, k in enumerate(zv['item']):
        vf[k] = zv['trk_found'][j]; vc[k] = zv['trk_centre'][j]; c = zv['pst_centre'][j]; s = zv['pst_size'][j]
        ok = (s > 0).all() and (c > 0).all() and c[0] <= 319.5 and c[1] <= 239.5; pc[k] = c
        pf['any'][k] = ok; pf['t066'][k] = ok and zv['pst_conf'][j] > .66
    M['track:v11'] = (vf, vc); M['purest_any'] = (pf['any'], pc); M['purest_t066'] = (pf['t066'], pc)
    return M, float(np.mean(zv['trk_forwards_window']))


def cluster_ci(diff, subj, mask, rng):
    s = np.unique(subj[mask]); per = np.array([diff[mask & (subj == u)].mean() for u in s])
    idx = rng.integers(0, len(s), (NB, len(s))); boot = per[idx].mean(1)
    return dict(n_subjects=int(len(s)), n_items=int(mask.sum()), diff=round(float(per.mean()) * 100, 2), ci95=[round(float(np.percentile(boot, 2.5)) * 100, 2), round(float(np.percentile(boot, 97.5)) * 100, 2)])


def logistic_slope(x, y):
    X = np.c_[np.ones(len(x)), x]; b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p) + 1e-9; g = X.T @ (y - p); Hm = X.T @ (X * W[:, None])
        step = np.linalg.solve(Hm + 1e-9 * np.eye(2), g); b += step
        if np.abs(step).max() < 1e-8: break
    return float(b[1])


def score(A, items, write):
    n = len(items); kind = np.array([it['kind'] for it in items]); subj = np.array([it['pid'] for it in items])
    st = np.array([A[k]['state'] for k in range(n)]); vis = st == 'visible'; none = st == 'none'
    g = np.array([A[k]['ellipse'][:2] if vis[k] else [np.nan, np.nan] for k in range(n)]); D = np.array([max(A[k]['ellipse'][2:4]) if vis[k] else np.nan for k in range(n)])
    s1 = np.array([lb_params(*(480, 640) if kind[k] == 'still' else (240, 320), 320, 240)[0] for k in range(n)]); s = D * s1 / D_SRC
    M, fw = methods(items); ok = {}; res = {}
    for name, (f, c) in M.items():
        e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9; o = f & (e <= .1 * D); ok[name] = o
        r = {}
        for kk, m in [('all', vis), ('still', vis & (kind == 'still')), ('video', vis & (kind == 'video'))]:
            if m.any(): r[kk] = dict(M1=round(float(o[m].mean()) * 100, 2), C5=round(float((e[m] <= 5).mean()) * 100, 2), C10=round(float((e[m] <= 10).mean()) * 100, 2), det=round(float(f[m].mean()) * 100, 2),
                                     median_err=float(np.median(e[m][e[m] < 1e8])) if (e[m] < 1e8).any() else None)
        r['fa_none'] = round(float(f[none].mean()) * 100, 2) if none.any() else None
        res[name] = r
    for base in ['H0', 'v10', 'v11']:
        ks = [f'replay_s{i}:{base}' for i in range(3)]; ok[f'replay3:{base}'] = None
        res[f'replay3:{base}'] = dict(M1=round(float(np.mean([res[k]['all']['M1'] for k in ks])), 2))
    rng = np.random.default_rng(SEED); d = lambda a, b: ok[a].astype(float) - ok[b].astype(float)
    strata = dict(mismatch=vis & (s < .6), matched=vis & (s >= .6) & (s <= 1.5), large=vis & (s > 1.5))
    H = {}
    t1 = cluster_ci(d('original:v11', 'original:H0'), subj, strata['mismatch'], rng) if strata['mismatch'].any() else dict(n_subjects=0)
    t1['verdict'] = 'untestable' if t1['n_subjects'] < 10 else ('pass' if t1['diff'] >= 10 and t1['ci95'][0] > 0 else 'fail'); H['T1'] = t1
    t2 = cluster_ci(d('original:v11', 'original:H0'), subj, strata['matched'], rng); t2['verdict'] = 'pass' if t2['ci95'][0] > -3 else 'fail'; H['T2'] = t2
    t3 = cluster_ci(d('original:v11', 'original:v10'), subj, vis, rng); t3['verdict'] = 'pass' if t3['ci95'][0] > -1 else 'fail'; H['T3'] = t3
    m11 = res['original:v11']['all']['M1']
    H['T4'] = dict(v11=m11, pure_any_raw=res['pure_any@raw']['all']['M1'], pure_t066_raw=res['pure_t066@raw']['all']['M1'], verdict='pass' if m11 >= res['pure_any@raw']['all']['M1'] and m11 >= res['pure_t066@raw']['all']['M1'] else 'fail')
    vv = vis & (kind == 'video'); tm = float(ok['track:v11'][vv].mean()) * 100; pm = float(ok['original:v11'][vv].mean()) * 100
    H['T5'] = dict(track=round(tm, 2), perframe=round(pm, 2), diff=round(tm - pm, 2), forwards_per_frame=round(fw, 3), verdict='pass' if tm - pm >= -2 and fw <= 1.5 else 'fail')
    H['T6'] = dict(track=round(tm, 2), purest_any=round(float(ok['purest_any'][vv].mean()) * 100, 2), purest_t066=round(float(ok['purest_t066'][vv].mean()) * 100, 2))
    H['T6']['verdict'] = 'pass' if tm >= H['T6']['purest_any'] and tm >= H['T6']['purest_t066'] else 'fail'
    x = np.abs(np.log(s[vis])); y = ok['original:H0'][vis].astype(float); sv = subj[vis]; us = np.unique(sv); b0 = logistic_slope(x, y); boots = []
    for _ in range(1000):
        pick = rng.choice(us, len(us)); ix = np.concatenate([np.where(sv == u)[0] for u in pick]); boots.append(logistic_slope(x[ix], y[ix]))
    H['T7'] = dict(slope=round(b0, 4), ci95=[round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)], boot_reps=1000)
    H['T7']['verdict'] = 'pass' if b0 < 0 and H['T7']['ci95'][1] < 0 else 'fail'
    H['D1'] = {k: res[k]['fa_none'] for k in res if 'fa_none' in res[k]}
    meta = dict(n_items=n, visible=int(vis.sum()), none=int(none.sum()), unusable=int((~vis & ~none).sum()), strata={k: int(v.sum()) for k, v in strata.items()},
                scale_ratio=dict(median=float(np.nanmedian(s)), p5=float(np.nanpercentile(s, 5)), p95=float(np.nanpercentile(s, 95))))
    groups = {}
    for key in ['iris_colour', 'age_group']:
        vals = np.array([it.get(key) for it in items])
        for v in np.unique(vals):
            m = vis & (vals == v)
            if m.any(): groups[f'{key}={v}'] = {meth: round(float(ok[meth][m].mean()) * 100, 2) for meth in ['original:H0', 'original:v10', 'original:v11', 'pure_any@raw']}
    return dict(meta=meta, hypotheses=H, results=res, groups=groups)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--annotator'); ap.add_argument('--test-ann'); a = ap.parse_args()
    items = SR.checks(); n = len(items)
    if a.test_ann:
        out = score(ann(a.test_ann, n), items, False); print('pipeline OK; keys', list(out['hypotheses'])); return
    f = SR.ANN / 'annotations' / f'{a.annotator}_pass1.jsonl'; A = ann(f, n); assert len(A) == n, f'pass 1 incomplete: {len(A)}/{n}'
    dest = SR.D / f'results_{a.annotator}.json'; assert not dest.exists(), 'already scored once'
    out = score(A, items, True)
    f2 = SR.ANN / 'annotations' / f'{a.annotator}_pass2.jsonl'
    if f2.exists():
        B = ann(f2, n); dc = []; agree = []
        for k, r in B.items():
            agree.append(r['state'] == A[k]['state'])
            if r['state'] == A[k]['state'] == 'visible': dc.append(float(np.hypot(r['ellipse'][0] - A[k]['ellipse'][0], r['ellipse'][1] - A[k]['ellipse'][1])))
        out['repeatability'] = dict(n=len(B), state_agreement=float(np.mean(agree)), centre_diff_median_px=float(np.median(dc)) if dc else None)
    here = Path(__file__).parent
    out['code_sha256'] = {nm: hashlib.sha256((here / nm).read_bytes()).hexdigest() for nm in ['spectrosense_eval.py', 'spectrosense_run.py', 'pure_eval.py']}
    out['annotation_sha256'] = hashlib.sha256(f.read_bytes()).hexdigest()
    common.dump(dest, out); print(json.dumps(out['hypotheses'], indent=1, ensure_ascii=False, default=float)); print(json.dumps(out['meta'], indent=1))


if __name__ == '__main__':
    main()
