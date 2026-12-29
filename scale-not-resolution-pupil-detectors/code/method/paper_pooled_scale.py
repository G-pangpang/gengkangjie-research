"""POST HOC (not pre-registered): pool per-image correctness of the four external sets by scale ratio s.

Reads frozen predictions and pass-1 annotations only; writes nothing next to them.
Each dataset runs in its own process because aria_run overrides spectrosense_run's module globals.

  python paper_pooled_scale.py --dataset spectrosense|aria|pupilext|apure --out <dir>
  python paper_pooled_scale.py --combine --out <dir>

Definitions follow the frozen scorers exactly: M1 = found and centre error <= 0.1 x annotated major axis;
s = D x s1 / d_src (s1 = letterbox scale of the detector input; d_src = 43.925716 px).
Methods: 3DeepVOG original weights, legacy pipeline H0 and MH-Canon v1.0 (run on all four sets) and v1.1 (three sets).
"""
import common
import json, argparse
from pathlib import Path
import numpy as np

D_SRC = 43.925716400146484
APURE = Path(__file__).resolve().parents[3] / '方向A_瞳孔尺度偏差' / 'research' / 'apure_protocol'
BINS = [0.0, 0.3, 0.45, 0.6, 0.8, 1.25, 1.6, 10.0]


def ann(path):
    return {r['item']: r for r in (json.loads(l) for l in Path(path).read_text(encoding='utf8').splitlines() if l.strip())}


def ok_from(f, c, g, D):
    e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9
    return f & (e <= .1 * D)


def run_spectro_or_aria(name):
    if name == 'aria':
        import aria_run as AR, aria_eval as EV; SR = AR.SR
    else:
        import spectrosense_run as SR, spectrosense_eval as EV
    items = SR.checks(); n = len(items); A = ann(SR.ANN / 'annotations' / 'A_pass1.jsonl'); assert len(A) == n
    vis = np.array([A[k]['state'] == 'visible' for k in range(n)])
    g = np.array([A[k]['ellipse'][:2] if vis[k] else [np.nan, np.nan] for k in range(n)])
    D = np.array([max(A[k]['ellipse'][2:4]) if vis[k] else np.nan for k in range(n)])
    if name == 'aria':
        s1 = np.ones(n); cl = np.array([it['seq'] for it in items])
    else:
        from mh_canon import lb_params
        s1 = np.array([lb_params(*(480, 640) if it['kind'] == 'still' else (240, 320), 320, 240)[0] for it in items]); cl = np.array([str(it['pid']) for it in items])
    M, _ = EV.methods(items)
    out = dict(s=D * s1 / D_SRC, vis=vis, cluster=cl.astype(str))
    for key, m in [('H0', 'original:H0'), ('v10', 'original:v10'), ('v11', 'original:v11'), ('pure', 'pure_any@raw'), ('ritnet_H0', 'ritnet:H0'), ('ritnet_v11', 'ritnet:v11')]:
        f, c = M[m]; out[key] = ok_from(f, c, g, D)
    return out


def run_pupilext():
    import pupilext_data as X, pupilext_eval as PE
    from mh_canon import lb_params
    aset = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8')); items = aset['items']; n = len(items)
    A = PE.read_annotations('A', 1); assert len(A) == n
    M = {c: PE.methods_for(c) for c in X.CAMS}          # no file writes (labelfree() is NOT called)
    vis = np.array([A[i]['state'] == 'visible' for i in range(n)])
    cam = np.array([it['cam'] for it in items]); frame = np.array([it['frame'] for it in items]); bins = np.array([it['bin'] for it in items])
    g = np.array([A[i]['ellipse'][:2] if vis[i] else [np.nan, np.nan] for i in range(n)]); D = np.array([max(A[i]['ellipse'][2:4]) if vis[i] else np.nan for i in range(n)])
    s1 = lb_params(1536, 2048, 320, 240)[0]
    out = dict(s=D * s1 / D_SRC, vis=vis, cluster=np.array([f'bin{b // 10}' for b in bins]))   # 15 time blocks of 10 bins (descriptive only)
    for key, m in [('H0', 'original:H0'), ('v10', 'original:MH'), ('pure', 'pure_any@raw'), ('ritnet_H0', 'ritnet:H0')]:
        f = np.array([M[cam[i]][m][0][frame[i]] for i in range(n)]); c = np.array([M[cam[i]][m][1][frame[i]] for i in range(n)])
        e = np.linalg.norm(c - g, axis=1); e[~(f & np.isfinite(e))] = np.inf; out[key] = e <= .1 * D
    return out


def run_apure():
    res = json.loads((APURE / 'results_A.json').read_text(encoding='utf8'))
    A = ann(APURE / 'annotations' / 'A_pass1.jsonl'); n = res['n_items']; assert len(A) == n
    vis = np.array([A[k]['state'] == 'visible' for k in range(n)])
    D = np.array([max(A[k]['ellipse'][2:4]) for k in range(n)])
    out = dict(s=D * 0.6 / D_SRC, vis=vis, cluster=np.array([A[k]['video'].split('/')[0] for k in range(n)]))
    # every visible image is correct for these three methods (M1 = 1.0 in the frozen results), so per-image values are exact
    for key, m in [('H0', 'v10:original:H0'), ('v10', 'v10:original:MH'), ('v11', 'v11:original')]:
        v = res['M1'][m]; assert v == 1.0, (m, v); out[key] = vis.copy()
    return out


def combine(outdir):
    rng = np.random.default_rng(20261118); rows = {}; per = {}
    for ds in ['pupilext', 'aria', 'spectrosense', 'apure']:
        z = dict(np.load(outdir / f'pooled_{ds}.npz', allow_pickle=False)); v = z['vis']
        per[ds] = dict(n_visible=int(v.sum()), s_p5_p50_p95=[round(float(np.percentile(z['s'][v], q)), 3) for q in (5, 50, 95)],
                       M1={k: round(float(z[k][v].mean()) * 100, 2) for k in ['H0', 'v10', 'v11', 'pure', 'ritnet_H0', 'ritnet_v11'] if k in z})
        rows[ds] = z
    meths = ['H0', 'v10']; binned = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = dict(lo=lo, hi=hi, n=0, by_dataset={})
        pool = {m: [] for m in meths}; clus = []
        for ds, z in rows.items():
            m = z['vis'] & (z['s'] >= lo) & (z['s'] < hi)
            if not m.any(): continue
            b['by_dataset'][ds] = int(m.sum()); b['n'] += int(m.sum())
            for k in meths: pool[k].append(z[k][m].astype(float))
            clus.append(np.char.add(f'{ds}:', z['cluster'][m]))
        if b['n'] == 0: continue
        cl = np.concatenate(clus); u = np.unique(cl)
        for k in meths:
            x = np.concatenate(pool[k]); b[k] = round(float(x.mean()) * 100, 2)
            idx = [np.where(cl == c)[0] for c in u]; boots = []
            for _ in range(2000):
                pick = rng.integers(0, len(u), len(u)); ii = np.concatenate([idx[p] for p in pick]); boots.append(x[ii].mean())
            b[f'{k}_ci95'] = [round(float(np.percentile(boots, 2.5)) * 100, 2), round(float(np.percentile(boots, 97.5)) * 100, 2)]
        binned.append(b)
    out = dict(note='POST HOC pooled analysis of the four pre-registered external sets; not a pre-registered test. '
                    'Cluster bootstrap over subjects / sequences / PupilEXT time blocks (2000 reps, seed 20261118).',
               per_dataset=per, bins=binned)
    common.dump(outdir / 'pooled_scale.json', out); print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset'); ap.add_argument('--combine', action='store_true'); ap.add_argument('--out', required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.combine: combine(out); return
    z = dict(spectrosense=lambda: run_spectro_or_aria('spectrosense'), aria=lambda: run_spectro_or_aria('aria'), pupilext=run_pupilext, apure=run_apure)[a.dataset]()
    np.savez(out / f'pooled_{a.dataset}.npz', **z)
    v = z['vis']; print(a.dataset, 'visible', int(v.sum()), {k: round(float(z[k][v].mean()) * 100, 2) for k in z if k not in ('s', 'vis', 'cluster')})


if __name__ == '__main__':
    main()
