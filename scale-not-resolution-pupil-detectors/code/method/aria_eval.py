"""Score Aria (AEA) exactly as frozen in research/v2_external4_aria_20261112/协议_冻结.md (labels read only here).

  python aria_eval.py --annotator A            (real scoring: pass 1 must be complete; runs ONCE)
  python aria_eval.py --test-ann <fake.jsonl>  (pipeline test with synthetic labels; writes nothing)
Cluster = sequence (25), bootstrap 5000, seed 20261113; paired differences = mean over sequences of within-sequence means.
"""
import common
import json, argparse, hashlib
from pathlib import Path
import numpy as np
import aria_run as AR
import spectrosense_eval as SE
import pure_eval as PV

SR = AR.SR; SEED = 20261113; D_SRC = SE.D_SRC


def methods(items):
    P = SR.PRED; M = {}; n = len(items)
    for model in SR.MODELS:
        z0 = dict(np.load(P / f'{model}_v10.npz')); z1 = dict(np.load(P / f'{model}_v11.npz'))
        M[f'{model}:H0'] = (z0['found_h0'], z0['centre3'][:, 0]); M[f'{model}:H1'] = (z0['found_h1'], np.where(z0['pv_h1'][:, None], z0['centre_h1'], np.nan))
        M[f'{model}:v10'] = (z0['found'], z0['centre']); M[f'{model}:v11'] = (z1['found'], z1['centre']); M[f'{model}:v11_any'] = (z1['found_any'], z1['centre'])
    zc = dict(np.load(P / 'classic.npz')); zc['shapes'] = np.tile([240, 320], (n, 1))
    for cfg, rules in PV.RULES.items():
        for r in rules:
            for coord in ['raw', 'fix']: M[f'{cfg}_{r}@{coord}'] = PV.found_centre(zc, cfg, r, coord)
    zv = dict(np.load(P / 'video.npz')); assert (zv['item'] == np.arange(n)).all() and zv['identical'].all()
    c = zv['pst_centre']; s = zv['pst_size']; ok = (s > 0).all(1) & (c > 0).all(1) & (c[:, 0] <= 319.5) & (c[:, 1] <= 239.5)
    M['track:v11'] = (zv['trk_found'].astype(bool), zv['trk_centre']); M['purest_any'] = (ok, c); M['purest_t066'] = (ok & (zv['pst_conf'] > .66), c)
    return M, float(np.mean(zv['trk_forwards_window']))


def score(A, items):
    n = len(items); subj = np.array([it['seq'] for it in items])
    st = np.array([A[k]['state'] for k in range(n)]); vis = st == 'visible'; none = st == 'none'
    g = np.array([A[k]['ellipse'][:2] if vis[k] else [np.nan, np.nan] for k in range(n)]); D = np.array([max(A[k]['ellipse'][2:4]) if vis[k] else np.nan for k in range(n)])
    s = D * 1.0 / D_SRC
    M, fw = methods(items); ok = {}; res = {}
    for name, (f, c) in M.items():
        e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9; o = f & (e <= .1 * D); ok[name] = o
        res[name] = dict(M1=round(float(o[vis].mean()) * 100, 2), C5=round(float((e[vis] <= 5).mean()) * 100, 2), C10=round(float((e[vis] <= 10).mean()) * 100, 2),
                         det=round(float(f[vis].mean()) * 100, 2), fa_none=round(float(f[none].mean()) * 100, 2) if none.any() else None,
                         median_err=float(np.median(e[vis][e[vis] < 1e8])) if (e[vis] < 1e8).any() else None)
    for base in ['H0', 'v10', 'v11']: res[f'replay3:{base}'] = dict(M1=round(float(np.mean([res[f'replay_s{i}:{base}']['M1'] for i in range(3)])), 2))
    rng = np.random.default_rng(SEED); d = lambda a, b: ok[a].astype(float) - ok[b].astype(float); H = {}
    a1 = SE.cluster_ci(d('original:v11', 'original:H0'), subj, vis, rng); a1['verdict'] = 'pass' if a1['diff'] >= 10 and a1['ci95'][0] > 0 else 'fail'; H['A1'] = a1
    a2 = SE.cluster_ci(d('original:v10', 'original:H0'), subj, vis, rng); a2['verdict'] = 'pass' if a2['ci95'][0] > 0 else 'fail'; H['A2'] = a2
    a3 = SE.cluster_ci(d('original:v11', 'original:v10'), subj, vis, rng); a3['verdict'] = 'pass' if a3['ci95'][0] > -1 else 'fail'; H['A3'] = a3
    m11 = res['original:v11']['M1']; H['A4'] = dict(v11=m11, pure_any_raw=res['pure_any@raw']['M1'], pure_t066_raw=res['pure_t066@raw']['M1'])
    H['A4']['verdict'] = 'pass' if m11 >= H['A4']['pure_any_raw'] and m11 >= H['A4']['pure_t066_raw'] else 'fail'
    a5 = SE.cluster_ci(d('ritnet:v11', 'ritnet:H0'), subj, vis, rng); a5['verdict'] = 'pass' if a5['ci95'][0] > 0 else 'fail'; H['A5'] = a5
    tm = res['track:v11']['M1']; H['A6'] = dict(track=tm, perframe=m11, diff=round(tm - m11, 2), forwards_per_frame=round(fw, 3), verdict='pass' if tm - m11 >= -2 and fw <= 1.5 else 'fail')
    x = np.abs(np.log(s[vis])); y = ok['original:H0'][vis].astype(float); sv = subj[vis]; us = np.unique(sv); b0 = SE.logistic_slope(x, y); boots = []
    for _ in range(1000):
        pick = rng.choice(us, len(us)); ix = np.concatenate([np.where(sv == u)[0] for u in pick]); boots.append(SE.logistic_slope(x[ix], y[ix]))
    H['A7'] = dict(slope=round(b0, 4), ci95=[round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)], boot_reps=1000)
    H['A7']['verdict'] = 'pass' if b0 < 0 and H['A7']['ci95'][1] < 0 else 'fail'
    H['D1'] = {k: res[k]['fa_none'] for k in res if 'fa_none' in res[k]}
    strata = dict(mismatch=vis & (s < .6), matched=vis & (s >= .6) & (s <= 1.5), large=vis & (s > 1.5))
    meta = dict(n_items=n, visible=int(vis.sum()), none=int(none.sum()), unusable=int((~vis & ~none).sum()), strata={k: int(v.sum()) for k, v in strata.items()},
                scale_ratio=dict(median=float(np.nanmedian(s)), p5=float(np.nanpercentile(s, 5)), p95=float(np.nanpercentile(s, 95))) if vis.any() else None)
    by_stratum = {k: {m: round(float(ok[m][v].mean()) * 100, 2) for m in ['original:H0', 'original:v10', 'original:v11', 'ritnet:H0', 'ritnet:v11', 'pure_any@raw']} for k, v in strata.items() if v.any()}
    locs = np.array([it['loc'] for it in items])
    by_loc = {l: {m: round(float(ok[m][vis & (locs == l)].mean()) * 100, 2) for m in ['original:H0', 'original:v11', 'pure_any@raw']} for l in np.unique(locs) if (vis & (locs == l)).any()}
    return dict(meta=meta, hypotheses=H, results=res, by_stratum=by_stratum, by_location=by_loc)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--annotator'); ap.add_argument('--test-ann'); a = ap.parse_args()
    items = SR.checks(); n = len(items)
    if a.test_ann: out = score(SE.ann(a.test_ann, n), items); print('pipeline OK; keys', list(out['hypotheses'])); return
    f = SR.ANN / 'annotations' / f'{a.annotator}_pass1.jsonl'; A = SE.ann(f, n); assert len(A) == n, f'pass 1 incomplete: {len(A)}/{n}'
    dest = SR.D / f'results_{a.annotator}.json'; assert not dest.exists(), 'already scored once'
    out = score(A, items); here = Path(__file__).parent
    out['code_sha256'] = {nm: hashlib.sha256((here / nm).read_bytes()).hexdigest() for nm in ['aria_eval.py', 'aria_run.py', 'spectrosense_eval.py', 'pure_eval.py']}
    out['annotation_sha256'] = hashlib.sha256(f.read_bytes()).hexdigest()
    common.dump(dest, out); print(json.dumps(out['hypotheses'], indent=1, ensure_ascii=False, default=float)); print(json.dumps(out['meta'], indent=1))


if __name__ == '__main__':
    main()
