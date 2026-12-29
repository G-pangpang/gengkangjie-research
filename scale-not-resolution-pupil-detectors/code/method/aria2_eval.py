"""Score the second Aria test exactly as frozen in research/v2_external6_aria2_20261129/协议_冻结.md (labels read only here).

  python aria2_eval.py --annotator A            real scoring: pass 1 must be complete; runs ONCE
  python aria2_eval.py --test-ann <fake.jsonl>  pipeline test with synthetic labels; writes nothing

M1: annotated-visible image, method reports a pupil, centre error <= 0.1 x annotated major axis. s = D / 43.9257.
Cluster = recording (25); bootstrap 5,000 draws of recordings, seed 20261201.
Stratum results: mean over recordings of the within-recording mean (weights are constant inside a recording x stratum cell).
'All' results: within a recording, images are weighted by population / sample count of their own (recording, stratum) cell.
Choices fixed here before any label exists (the frozen protocol does not spell them out):
  - PuRe coordinates: the half-pixel fix is primary, as in the development test; raw coordinates are reported as descriptive.
  - PuRe 'reports a pupil' = PuRe returned an outline on the whole image (primary rule of the development test).
  - C3 is computed unweighted on visible images of the low and high strata; a weighted version is descriptive.
"""
import common
import json, argparse, hashlib
from pathlib import Path
import numpy as np
import aria2_run as R

D = R.D; ANN = R.ANN; PRED = R.PRED; SEED = 20261201; NB = 5000; D_SRC = 43.925716400146484; THR = 0.6


def load_ann(path):
    return {r['item']: r for r in (json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip())}


def methods(n):
    import pure_baseline as PB, pure_canon_eval as PV
    M = {}
    for model, names in R.DEEP.items():
        z = dict(np.load(PRED / f'deep_{model}.npz'))
        for m in names:
            f = z[f'{m}__found'].astype(bool); assert len(f) == n; M[f'{model}:{m}'] = (f, z[f'{m}__centre'])
    z = dict(np.load(PRED / 'pure.npz')); assert len(z['h0_ok']) == n
    sc = np.array([PB.internal_scale('PuRe', h, w) for h, w in z['shapes']]); shift = (.5 / sc - .5)[:, None]
    for coord in ['fix', 'raw']:
        zz = dict(z)
        if coord == 'raw': zz['h0_centre'] = z['h0_centre'] - shift
        P = PV.methods(zz); wf = z['wide_ok'].astype(bool); wc = z['wide_centre'] - (shift if coord == 'raw' else 0)
        M[f'pure:H0@{coord}'] = P['H0']; M[f'pure:ladder@{coord}'] = P['L']; M[f'pure:wide@{coord}'] = (wf, np.where(wf[:, None], wc, np.nan))
    return M


def ci(diff, w, seq, mask, rng):
    """Paired difference: per recording sum(w*diff)/sum(w) over masked images, mean over recordings, bootstrap over recordings."""
    s = np.unique(seq[mask]); per = np.array([np.average(diff[mask & (seq == u)], weights=w[mask & (seq == u)]) for u in s])
    boot = per[rng.integers(0, len(s), (NB, len(s)))].mean(1)
    return dict(n_recordings=int(len(s)), n_images=int(mask.sum()), diff=round(float(per.mean()) * 100, 2), ci95=[round(float(np.percentile(boot, 2.5)) * 100, 2), round(float(np.percentile(boot, 97.5)) * 100, 2)])


def rate(ok, w, seq, mask):
    s = np.unique(seq[mask]); return round(float(np.mean([np.average(ok[mask & (seq == u)], weights=w[mask & (seq == u)]) for u in s])) * 100, 2) if len(s) else None


def score(A, items, strata):
    n = len(items); seq = np.array([it['seq'] for it in items]); meta = {m['item']: m for m in strata['items']}
    st = np.array([meta[k]['stratum'] for k in range(n)]); w = np.array([meta[k]['weight'] for k in range(n)], float)
    shat = np.array([np.nan if meta[k]['s_hat'] is None else meta[k]['s_hat'] for k in range(n)])
    state = np.array([A[k]['state'] for k in range(n)]); vis = state == 'visible'; none = state == 'none'
    g = np.array([A[k]['ellipse'][:2] if vis[k] else [np.nan, np.nan] for k in range(n)]); Dm = np.array([max(A[k]['ellipse'][2:4]) if vis[k] else np.nan for k in range(n)]); s = Dm / D_SRC
    low = vis & (st == 'low'); high = vis & (st == 'high'); one = np.ones(n)
    M = methods(n); ok = {}; res = {}
    for name, (f, c) in M.items():
        e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9; o = (f & (e <= .1 * Dm)).astype(float); ok[name] = o
        res[name] = dict(M1_low=rate(o, one, seq, low), M1_high=rate(o, one, seq, high), M1_all_weighted=rate(o, w, seq, vis),
                         M1_true_s_below_0p6=round(float(o[vis & (s < THR)].mean()) * 100, 2) if (vis & (s < THR)).any() else None,
                         detected_none_stratum_visible=round(float(f[vis & (st == 'none')].mean()) * 100, 2) if (vis & (st == 'none')).any() else None,
                         detected_no_pupil=round(float(f[none].mean()) * 100, 2) if none.any() else None)
    rng = np.random.default_rng(SEED); d = lambda a, b: ok[a] - ok[b]; H = {}

    def test(a, b, mask, wt, bound):
        r = ci(d(a, b), wt, seq, mask, rng); r['verdict'] = 'pass' if r['ci95'][0] > bound else 'fail'; return r
    H['C1'] = test('original:v10', 'original:H0', low, one, 0)
    H['C2'] = test('original:v10', 'original:H0', high, one, -3)
    both = low | high; a = s[both] < THR; b = shat[both] < THR; r = shat[both] / s[both]
    tp, fn, fp, tn = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((~a & ~b).sum())
    sens = tp / (tp + fn) if tp + fn else None; spec = tn / (tn + fp) if tn + fp else None; within = float((np.abs(np.log(r)) <= np.log(1.25)).mean())
    wb = w[both]; H['C3'] = dict(n=int(both.sum()), tp=tp, fn=fn, fp=fp, tn=tn, sensitivity=None if sens is None else round(sens * 100, 2), specificity=None if spec is None else round(spec * 100, 2),
                                 within_25pct=round(within * 100, 2), ratio_median=round(float(np.median(r)), 3),
                                 weighted_descriptive=dict(sensitivity=round(float((wb * (a & b)).sum() / max((wb * a).sum(), 1e-9)) * 100, 2), specificity=round(float((wb * (~a & ~b)).sum() / max((wb * ~a).sum(), 1e-9)) * 100, 2)),
                                 verdict='pass' if sens is not None and spec is not None and sens >= .8 and spec >= .85 and within >= .9 else 'fail')
    c4a = test('original:ms_seed', 'original:H0', low, one, 0); c4b = test('original:recrop_z3', 'original:H0', low, one, 0)
    H['C4'] = dict(ladder=c4a, fixed3=c4b, verdict='pass' if c4a['verdict'] == c4b['verdict'] == 'pass' else 'fail')
    H['C5'] = test('original:v10', 'original:ms_seed', vis, w, 0)
    c6a = test('pure:ladder@fix', 'pure:H0@fix', low, one, 0); c6b = test('pure:ladder@fix', 'pure:H0@fix', vis, w, -3)
    H['C6'] = dict(low=c6a, all_weighted=c6b, verdict='pass' if c6a['verdict'] == c6b['verdict'] == 'pass' else 'fail',
                   raw_coordinates_descriptive=dict(low=ci(d('pure:ladder@raw', 'pure:H0@raw'), one, seq, low, rng), all_weighted=ci(d('pure:ladder@raw', 'pure:H0@raw'), w, seq, vis, rng)))
    H['D1'] = dict(ritnet_v11_minus_H0_low=ci(d('ritnet:v11', 'ritnet:H0'), one, seq, low, rng), ritnet_ladder_minus_H0_low=ci(d('ritnet:ms_seed', 'ritnet:H0'), one, seq, low, rng),
                   v11_minus_H0_low=ci(d('original:v11', 'original:H0'), one, seq, low, rng), v11_minus_v10_all=ci(d('original:v11', 'original:v10'), w, seq, vis, rng),
                   pure_wide_minus_pure_low=ci(d('pure:wide@fix', 'pure:H0@fix'), one, seq, low, rng))
    cnt = lambda m: {k: int((m & (st == k)).sum()) for k in ['low', 'high', 'none']}
    meta_out = dict(n_items=n, visible=cnt(vis), no_pupil=cnt(none), unusable=cnt(~vis & ~none), visible_true_s_below_0p6=int((vis & (s < THR)).sum()),
                    s_median_visible=float(np.nanmedian(s)) if vis.any() else None, population_counts={k: int(sum(c[k]['population'] for c in strata['counts'].values())) for k in ['low', 'high', 'none']})
    return dict(meta=meta_out, hypotheses=H, results=res)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--annotator'); ap.add_argument('--test-ann'); a = ap.parse_args()
    assert R.sha(D / '协议_冻结.md') == (D / '协议_冻结.sha256.txt').read_text(encoding='utf-8-sig').split()[0]
    for f in ['annotation_set', 'strata']: assert R.sha(ANN / f'{f}.json') == (ANN / f'{f}.sha256.txt').read_text(encoding='utf8').split()[0], f
    for f in ['deep_original', 'deep_ritnet', 'pure']: assert R.sha(PRED / f'{f}.npz') == (PRED / f'{f}.sha256.txt').read_text(encoding='utf8').split()[0], f
    items = json.loads((ANN / 'annotation_set.json').read_text(encoding='utf8'))['items']; strata = json.loads((ANN / 'strata.json').read_text(encoding='utf8')); n = len(items)
    if a.test_ann: out = score(load_ann(a.test_ann), items, strata); print('pipeline OK;', {k: v.get('verdict') for k, v in out['hypotheses'].items()}); return
    f = ANN / 'annotations' / f'{a.annotator}_pass1.jsonl'; A = load_ann(f); assert len(A) == n, f'pass 1 incomplete: {len(A)}/{n}'
    dest = D / f'results_{a.annotator}.json'; assert not dest.exists(), 'already scored once'
    out = score(A, items, strata); here = Path(__file__).parent
    out['code_sha256'] = {nm: R.sha(here / nm) for nm in ['aria2_eval.py', 'aria2_run.py', 'aria2_step0.py', 'pure_canon_eval.py']}; out['annotation_sha256'] = R.sha(f)
    common.dump(dest, out); print(json.dumps(out['hypotheses'], indent=1, ensure_ascii=False, default=float)); print(json.dumps(out['meta'], indent=1))


if __name__ == '__main__':
    main()
