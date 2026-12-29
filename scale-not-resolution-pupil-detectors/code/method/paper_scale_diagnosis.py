"""POST HOC (not pre-registered): can the scale ratio s be estimated without labels from detector outputs?

Reads frozen predictions and pass-1 annotations only; writes nothing next to them.
Each dataset runs in its own process (aria_run overrides spectrosense_run's module globals).

  python paper_scale_diagnosis.py --dataset spectrosense|aria|pupilext|apure --out <dir>
  python paper_scale_diagnosis.py --combine --out <dir>

s = D x s1 / d_src as in paper_pooled_scale.py.  s_hat replaces the annotated major axis D by a predicted one:
  H0   legacy pipeline (one pass, native image)            [all four sets]
  H1   isotropic letterbox (one pass)                       [v1.1 files: Aria, SpectroSense, APURE]
  v10  MH-Canon v1.0 selected candidate                     [all four sets]
  v11  MH-Canon v1.1 final estimate                         [Aria, SpectroSense, APURE]
A frame enters a label-free estimate when the method reports a pupil with finite axes (no label used).
Image-level agreement is computed on annotated-visible frames only.
"""
import common
import json, argparse
from pathlib import Path
import numpy as np

D_SRC = 43.925716400146484
THR = 0.6
APURE_DIR = Path(__file__).resolve().parents[3] / '方向A_瞳孔尺度偏差' / 'research'
SRCS = ['H0', 'H1', 'v10', 'v11']
NS = [1, 3, 5, 10, 20]


def ann(path):
    return {r['item']: r for r in (json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip())}


def major(ax):
    ax = np.asarray(ax, float)
    return np.where(np.isfinite(ax).all(-1), np.nanmax(ax, -1), np.nan)


def from_v10(z0):
    n = len(z0['found']); k = z0['pick']
    a_sel = z0['axes3'][np.arange(n), k]
    return dict(H0=(z0['found_h0'] & np.isfinite(major(z0['axes3'][:, 0])), major(z0['axes3'][:, 0])),
                v10=(z0['found'] & np.isfinite(major(a_sel)), major(a_sel)))


def from_v11(z1):
    return dict(H1=(z1['found_h1'] & z1['pv_h1'] & np.isfinite(major(z1['axes_h1'])), major(z1['axes_h1'])),
                v11=(z1['found'] & np.isfinite(major(z1['axes'])), major(z1['axes'])))


def run_spectro_or_aria(name):
    if name == 'aria':
        import aria_run as AR; SR = AR.SR
    else:
        import spectrosense_run as SR
    items = SR.checks(); n = len(items); A = ann(SR.ANN / 'annotations' / 'A_pass1.jsonl'); assert len(A) == n
    vis = np.array([A[k]['state'] == 'visible' for k in range(n)])
    D = np.array([max(A[k]['ellipse'][2:4]) if vis[k] else np.nan for k in range(n)])
    if name == 'aria':
        s1 = np.ones(n)
    else:
        from mh_canon import lb_params
        s1 = np.array([lb_params(*(480, 640) if it['kind'] == 'still' else (240, 320), 320, 240)[0] for it in items])
    z0 = dict(np.load(SR.PRED / 'original_v10.npz')); z1 = dict(np.load(SR.PRED / 'original_v11.npz'))
    P = {**from_v10(z0), **from_v11(z1)}
    return pack(D, s1, vis, P)


def run_pupilext():
    import pupilext_data as X, pupilext_eval as PE
    from mh_canon import lb_params
    aset = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8')); items = aset['items']; n = len(items)
    A = PE.read_annotations('A', 1); assert len(A) == n
    vis = np.array([A[i]['state'] == 'visible' for i in range(n)])
    D = np.array([max(A[i]['ellipse'][2:4]) if vis[i] else np.nan for i in range(n)])
    s1 = np.full(n, lb_params(1536, 2048, 320, 240)[0])
    Z = {c: dict(np.load(X.OUTX / 'pred' / 'original' / f'{c}.npz')) for c in X.CAMS}
    PC = {c: from_v10(Z[c]) for c in X.CAMS}
    P = {}
    for key in ['H0', 'v10']:
        f = np.array([PC[it['cam']][key][0][it['frame']] for it in items]); d = np.array([PC[it['cam']][key][1][it['frame']] for it in items])
        P[key] = (f, d)
    return pack(D, s1, vis, P)


def run_apure():
    aset = json.loads((APURE_DIR / 'apure_protocol' / 'annotation_set.json').read_text(encoding='utf8'))['items']
    A = ann(APURE_DIR / 'apure_protocol' / 'annotations' / 'A_pass1.jsonl'); n = len(aset); assert len(A) == n
    vis = np.array([A[k]['state'] == 'visible' for k in range(n)])
    D = np.array([max(A[k]['ellipse'][2:4]) if vis[k] else np.nan for k in range(n)])
    s1 = np.full(n, 0.6)
    keys = {'H0': [], 'H1': [], 'v10': [], 'v11': []}; cache = {}
    for k in range(n):
        it = aset[k]; assert A[k]['video'] == it['video']
        stem = it['video'].replace('/', '__').replace(' ', '_') + '.npz'
        for arm in ['v10_original', 'v11_original']:
            if (arm, stem) not in cache: cache[(arm, stem)] = dict(np.load(APURE_DIR / 'apure_run' / arm / stem))
        z0, z1 = cache[('v10_original', stem)], cache[('v11_original', stem)]
        j0 = np.where(z0['idx'] == it['frame'])[0]; j1 = np.where(z1['idx'] == it['frame'])[0]; assert len(j0) == 1 and len(j1) == 1, (stem, it['frame'])
        p0 = from_v10({kk: v[j0] for kk, v in z0.items() if np.ndim(v) and len(v) == len(z0['idx'])})
        p1 = from_v11({kk: v[j1] for kk, v in z1.items() if np.ndim(v) and len(v) == len(z1['idx'])})
        for key, p in [('H0', p0), ('v10', p0), ('H1', p1), ('v11', p1)]: keys[key].append((bool(p[key][0][0]), float(p[key][1][0])))
    P = {key: (np.array([a for a, _ in v]), np.array([b for _, b in v])) for key, v in keys.items()}
    return pack(D, s1, vis, P)


def pack(D, s1, vis, P):
    out = dict(s=D * s1 / D_SRC, vis=vis)
    for key, (f, d) in P.items():
        out[f'{key}_found'] = np.asarray(f, bool); out[f'{key}_shat'] = np.asarray(d, float) * s1 / D_SRC
    return out


def summarise(z, rng):
    v = z['vis']; s = z['s']; res = dict(n_items=int(len(v)), n_visible=int(v.sum()),
                                         s_median_visible=round(float(np.median(s[v])), 3), frac_visible_below_thr=round(float((s[v] < THR).mean()), 3))
    for key in SRCS:
        if f'{key}_found' not in z: continue
        f = z[f'{key}_found']; sh = z[f'{key}_shat']; m = v & f
        r = sh[m] / s[m]; lr = np.log(r)
        tp = int(((s < THR) & (sh < THR) & m).sum()); fn = int(((s < THR) & (sh >= THR) & m).sum())
        fp = int(((s >= THR) & (sh < THR) & m).sum()); tn = int(((s >= THR) & (sh >= THR) & m).sum())
        d = dict(n_visible_found=int(m.sum()),
                 ratio_shat_over_s=dict(median=round(float(np.median(r)), 3), p25=round(float(np.percentile(r, 25)), 3), p75=round(float(np.percentile(r, 75)), 3)),
                 within_25pct=round(float((np.abs(lr) <= np.log(1.25)).mean()), 3),
                 above_2x_or_below_half=round(float((np.abs(lr) > np.log(2)).mean()), 3),
                 below_thr_confusion=dict(tp=tp, fn=fn, fp=fp, tn=tn,
                                          sensitivity=round(tp / (tp + fn), 3) if tp + fn else None,
                                          specificity=round(tn / (tn + fp), 3) if tn + fp else None))
        # label-free device-level estimate: every frame on which the method reports a pupil (visible or not)
        pool = sh[f & np.isfinite(sh)]
        d['labelfree'] = dict(n_frames=int(len(pool)), median_shat=round(float(np.median(pool)), 3), frac_shat_below_thr=round(float((pool < THR).mean()), 3),
                              p_median_below_thr_given_n={str(nn): round(float(np.mean([np.median(rng.choice(pool, nn, replace=False)) < THR for _ in range(2000)])), 3)
                                                          for nn in NS if nn <= len(pool)})
        res[key] = d
    if 'H0_found' in z and 'v10_found' in z:
        both = z['H0_found'] & z['v10_found'] & np.isfinite(z['H0_shat']) & np.isfinite(z['v10_shat'])
        q = z['H0_shat'][both] / z['v10_shat'][both]
        res['H0_over_v10'] = dict(n=int(both.sum()), median=round(float(np.median(q)), 3), frac_above_1p5=round(float((q > 1.5).mean()), 3))
    return res


def combine(outdir):
    rng = np.random.default_rng(20261124); out = dict(
        note='POST HOC analysis of the four pre-registered external sets; not a pre-registered test. s_hat uses predicted instead of annotated major axes; '
             'label-free estimates use every frame on which the method reports a pupil. Subsampling: 2000 draws without replacement, seed 20261124.',
        threshold=THR, per_dataset={})
    for ds in ['pupilext', 'aria', 'spectrosense', 'apure']:
        z = dict(np.load(outdir / f'diag_{ds}.npz', allow_pickle=False)); out['per_dataset'][ds] = summarise(z, rng)
    common.dump(outdir / 'scale_diagnosis.json', out); print(json.dumps(out, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset'); ap.add_argument('--combine', action='store_true'); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.combine: combine(out); return
    z = dict(spectrosense=lambda: run_spectro_or_aria('spectrosense'), aria=lambda: run_spectro_or_aria('aria'), pupilext=run_pupilext, apure=run_apure)[a.dataset]()
    np.savez(out / f'diag_{a.dataset}.npz', **z)
    v = z['vis']; print(a.dataset, 'visible', int(v.sum()), {k: int(z[k].sum()) for k in z if k.endswith('_found')})


if __name__ == '__main__':
    main()
