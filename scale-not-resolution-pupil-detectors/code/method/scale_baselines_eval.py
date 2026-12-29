"""POST HOC scoring of scale_baselines.py (labels read only here).

Sweep: C5 = found and error / k <= 5 original px; OpenEDS also rel10 = error / k <= 0.1 x GT diameter (as sweep_eval.py).
External: M1 = found and centre error <= 0.1 x annotated major axis on annotated-visible images (as the frozen scorers);
also reported on the visible images with s < 0.6.

  python scale_baselines_eval.py --out <dir> [--suite base|naive|ritnet]
The apparent scale s (and the s < 0.6 stratum) is always computed with the 3DeepVOG source scale, as in the paper.
"""
import common
import json, argparse
from pathlib import Path
import numpy as np
import scale_baselines as SB

D_SRC = 43.925716400146484


def refs_for(methods):
    return [r for r in ('v10', 'v11', 'v11_nobase') if r in methods]


def mcnemar(a, b):
    """Paired comparison of two boolean success vectors: images only a is right on, only b is right on, exact two-sided p
    (images treated as independent; clustering by participant or recording is ignored, so p is optimistic)."""
    from math import comb
    x, y = int((a & ~b).sum()), int((~a & b).sum()); n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)
    return dict(only_method=x, only_ref=y, p_exact=round(p, 4))


def unpack(z, m):
    return z[f'{m}__found'].astype(bool), z[f'{m}__centre'], z[f'{m}__forwards'].astype(float)


def sweep_scores(suite):
    import scale_sweep as S
    res = {}; METHODS = SB.SUITES[suite]; REFS = refs_for(METHODS)
    for f in sorted((SB.outdir(suite) / 'sweep').glob('*.npz')):
        ds = f.stem; z = dict(np.load(f)); conds = [str(c) for c in z['conds']]; k = np.array([float(c[3:]) for c in conds])
        _, _, D = S.gt_native(ds); D = D[z['idx']]; r = dict(n_images=int(len(z['idx'])), conds=conds, methods={})
        ok = {}
        for m in METHODS:
            fd, c, fw = unpack(z, m)
            e = np.linalg.norm(np.where(fd[..., None], c, np.nan) - z['gt'], axis=-1); e[~np.isfinite(e)] = 1e9; eo = e / k[None]
            ok[m] = eo <= 5
            q = dict(c5=[round(float(x) * 100, 1) for x in (eo <= 5).mean(0)], passes=[round(float(x), 2) for x in fw.mean(0)])
            if np.isfinite(D).all(): q['rel10'] = [round(float(x) * 100, 1) for x in (eo <= .1 * D[:, None]).mean(0)]
            r['methods'][m] = q
        for m in METHODS:   # paired C5 comparison against MH-Canon, per condition
            r['methods'][m]['c5_vs'] = {ref: [mcnemar(ok[m][:, j], ok[ref][:, j]) for j in range(len(conds))] for ref in REFS if ref != m}
        res[ds] = r
    return res


def ext_labels(ds):
    if ds in ('spectrosense', 'aria'):
        if ds == 'aria':
            import aria_run as AR; SR = AR.SR
        else:
            import spectrosense_run as SR
        assert (SR.D.name == 'v2_external3_spectrosense_20261111') == (ds == 'spectrosense'), (ds, SR.D)   # aria_run rewrites SR globals
        items = SR.checks(); A ={r['item']: r for r in (json.loads(l) for l in (SR.ANN / 'annotations' / 'A_pass1.jsonl').read_text(encoding='utf8').splitlines() if l.strip())}
        n = len(items); vis = np.array([A[i]['state'] == 'visible' for i in range(n)])
        if ds == 'aria': s1 = np.ones(n)
        else:
            from mh_canon import lb_params
            s1 = np.array([lb_params(*(480, 640) if it['kind'] == 'still' else (240, 320), 320, 240)[0] for it in items])
    elif ds == 'pupilext':
        import pupilext_eval as PE
        from mh_canon import lb_params
        A = PE.read_annotations('A', 1); n = len(A); vis = np.array([A[i]['state'] == 'visible' for i in range(n)]); s1 = np.full(n, lb_params(1536, 2048, 320, 240)[0])
    else:
        P = Path(__file__).resolve().parents[3] / '方向A_瞳孔尺度偏差' / 'research' / 'apure_protocol'
        A = {r['item']: r for r in (json.loads(l) for l in (P / 'annotations' / 'A_pass1.jsonl').read_text(encoding='utf8').splitlines() if l.strip())}
        n = len(A); vis = np.array([A[i]['state'] == 'visible' for i in range(n)]); s1 = np.full(n, 0.6)
    g = np.array([A[i]['ellipse'][:2] if vis[i] else [np.nan, np.nan] for i in range(n)])
    D = np.array([max(A[i]['ellipse'][2:4]) if vis[i] else np.nan for i in range(n)])
    return vis, g, D, D * s1 / D_SRC


def external_scores(suite):
    res = {}; METHODS = SB.SUITES[suite]; REFS = refs_for(METHODS)
    for ds in ['pupilext', 'spectrosense', 'aria', 'apure']:   # SpectroSense before Aria: importing aria_run rewrites spectrosense_run's globals
        f = SB.outdir(suite) / 'external' / f'{ds}.npz'
        if not f.exists(): continue
        z = dict(np.load(f)); vis, g, D, s = ext_labels(ds); low = vis & (s < 0.6)
        r = dict(n_visible=int(vis.sum()), n_visible_s_below_0p6=int(low.sum()), methods={})
        OK = {}
        for m in METHODS:
            fd, c, fw = unpack(z, m)
            e = np.linalg.norm(np.where(fd[:, None], c, np.nan) - g, axis=1); ok = fd & np.isfinite(e) & (e <= .1 * D); OK[m] = ok
            r['methods'][m] = dict(M1=round(float(ok[vis].mean()) * 100, 1), M1_s_below_0p6=round(float(ok[low].mean()) * 100, 1) if low.any() else None,
                                   passes=round(float(fw.mean()), 2))
        for m in METHODS:   # paired M1 comparison against MH-Canon on visible images
            r['methods'][m]['M1_vs'] = {ref: mcnemar(OK[m][vis], OK[ref][vis]) for ref in REFS if ref != m}
        res[ds] = r
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--suite', default='base', choices=list(SB.SUITES)); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    bb = {'original': '3DeepVOG original weights', 'ritnet': 'author RITnet'}[SB.BACKBONE[a.suite]]
    res = dict(note=f'POST HOC (requested in review, not pre-registered). Suite {a.suite}: same detector ({bb}) and same detection flag '
                    '(found(H0) | found(H1)) for every wrapper; wrappers differ only in how the estimate is chosen. ZOOMS relative to the letterbox scale: '
                    + str(SB.ZOOMS), suite=a.suite, sweep=sweep_scores(a.suite), external=external_scores(a.suite))
    name = 'scale_baselines.json' if a.suite == 'base' else f'scale_baselines_{a.suite}.json'
    common.dump(out / name, res); print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
