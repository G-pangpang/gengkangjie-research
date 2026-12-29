"""EV-Eye scoring (protocol 协议_冻结.md).  Runs once: refuses if results.json exists.

  python -I evye_eval.py <EV-Eye dir> <run dir> [--synthetic]

Labels: the dataset authors' ellipse masks (/label).  Per image: centre = mask centroid + 0.5 px in x and y (the masks were drawn
by MATLAB inpolygon at 1-based pixel indices from VIA coordinates, whose origin is the image corner; +0.5 maps them to 0-based
pixel centres, the convention of all detectors here; the unshifted centre is scored as a sensitivity analysis); major axis
D = 4 * sqrt(largest eigenvalue of the mask's second central moments) (unbiased for a filled ellipse).
footprint = D * min(320/346, 240/260); s = footprint / 43.9257.  M1: found and centre error <= 0.1 * D.  Cluster: participant.
"""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, h5py
HERE = Path(__file__).resolve().parent
S1 = min(320 / 346, 240 / 260); DSRC = 43.9257; NB = 5000; SEED = 20261211
METHODS = ['base:whole:H0', 'base:whole:v10', 'base:whole:v11', 'base:whole:ms_seed', 'base:whole:recrop_z3', 'ritnet:whole:H0', 'ritnet:whole:v11',
           'ritnet:whole:ms_seed', 'pure:whole:H0', 'pure:whole:L', 'ellseg_all:whole:H0']
H0, V10 = 'base:whole:H0', 'base:whole:v10'
pct = lambda a: round(float(np.mean(a) * 100), 2) if len(a) else None


def labels_from_masks(src, items, man):
    byfile = {}
    for i, it in enumerate(items): byfile.setdefault(it['file'], []).append((i, it['idx']))
    rec = {r['file']: r for r in man['files']}; lab = np.full((len(items), 3), np.nan)
    for f, lst in byfile.items():
        b = (src / f).read_bytes(); assert hashlib.sha256(b).hexdigest() == rec[f]['sha256'], f
        with h5py.File(src / f, 'r') as h: L = h['label'][...]
        for i, k in lst:
            m = L[:, :, k].T > .5; yy, xx = np.nonzero(m); cx, cy = xx.mean(), yy.mean()
            cov = np.cov(np.vstack([xx - cx, yy - cy]), bias=True); lam = np.linalg.eigvalsh(cov)[-1]
            lab[i] = (cx + .5, cy + .5, 4 * np.sqrt(lam))
    return lab


def boot(stat, users, rng_seed=SEED):
    u = np.unique(users); idx = [np.where(users == x)[0] for x in u]; rng = np.random.default_rng(rng_seed); B = []
    for _ in range(NB):
        ii = np.concatenate([idx[j] for j in rng.integers(0, len(u), len(u))]); B.append(stat(ii))
    B = np.array(B, float); return [round(float(q), 3) for q in np.nanpercentile(B, [2.5, 97.5])]


def score(items, lab, P, curve):
    n = len(items); users = np.array([it['user'] for it in items]); D = lab[:, 2]; fp = D * S1; s = fp / DSRC
    ok = {m: P[m]['found'] & (np.hypot(*(P[m]['centre'] - lab[:, :2]).T) <= .1 * D) for m in METHODS}
    ok_noshift = {m: P[m]['found'] & (np.hypot(*(P[m]['centre'] - lab[:, :2] + .5).T) <= .1 * D) for m in METHODS}
    R = {}; mis = s < .6; mat = ~mis
    base = dict(n_images=n, n_users=int(len(np.unique(users))), D_px_p5_50_95=np.round(np.percentile(D, [5, 50, 95]), 2).tolist(),
                footprint_p5_50_95=np.round(np.percentile(fp, [5, 50, 95]), 2).tolist(), s_p5_50_95=np.round(np.percentile(s, [5, 50, 95]), 3).tolist(),
                n_mismatched=int(mis.sum()), n_matched=int(mat.sum()), users_with_mismatched=int(len(np.unique(users[mis]))))
    # E1: legacy accuracy per footprint bin against the frozen real-image footprint curve
    bins = curve['detectors']['3DeepVOG']['bins']; tab = []; judged = []
    for b in bins:
        lo, hi = (float(v) for v in b['px'].split('-')); m = (fp >= lo) & (fp < hi)
        if not m.any(): continue
        row = dict(px=b['px'], n=int(m.sum()), observed=pct(ok[H0][m]), predicted=b['observed'], curve_ci95=b['ci95'], sweep_predicted=b['sweep_predicted'])
        if m.sum() >= 200: row['abs_diff_pp'] = round(abs(row['observed'] - b['observed']), 2); judged.append(row['abs_diff_pp'] <= 15)
        tab.append(row)
    R['E1'] = dict(bins=tab, bins_judged=len(judged), pass_=bool(judged and all(judged)), criteria='|observed - frozen curve| <= 15 pp in every footprint bin with >= 200 images')
    # E2-E4: gain of MH-Canon v1.0 over the legacy pipeline by stratum
    d = ok[V10].astype(float) - ok[H0].astype(float)
    g = lambda ii, msk: float(d[ii][msk[ii]].mean() * 100) if msk[ii].any() else np.nan
    e2 = round(float(d[mis].mean() * 100), 3); e2ci = boot(lambda ii: g(ii, mis), users)
    e3 = round(float(d[mat].mean() * 100), 3); e3ci = boot(lambda ii: g(ii, mat), users)
    e4 = round(e2 - e3, 3); e4ci = boot(lambda ii: g(ii, mis) - g(ii, mat), users)
    R['E2'] = dict(legacy_pct=pct(ok[H0][mis]), v10_pct=pct(ok[V10][mis]), diff_pp=e2, ci95=e2ci, pass_=bool(e2ci[0] > 0), criteria='s < 0.6: v1.0 - legacy, 95% CI lower bound > 0')
    R['E3'] = dict(legacy_pct=pct(ok[H0][mat]), v10_pct=pct(ok[V10][mat]), diff_pp=e3, ci95=e3ci, pass_=bool(e3ci[0] > -3), criteria='s >= 0.6: v1.0 - legacy, 95% CI lower bound > -3 pp')
    R['E4'] = dict(diff_of_gains_pp=e4, ci95=e4ci, pass_=bool(e4ci[0] > 0), criteria='gain(s < 0.6) - gain(s >= 0.6), 95% CI lower bound > 0')
    # E5: diameter bias of the legacy pipeline by footprint tertile (images whose legacy centre is correct)
    t1, t2 = np.percentile(fp, [100 / 3, 200 / 3]); lowT, highT = fp < t1, fp >= t2
    rat = {m: P[m]['major'] / D for m in (H0, V10)}
    med = lambda m, msk, ii=None: (lambda jj: float(np.median(rat[m][jj])) if len(jj) else np.nan)(np.intersect1d(np.where(msk & ok[m])[0], ii if ii is not None else np.arange(n)))
    def e5stat(ii):
        a = rat[H0][ii]; o = ok[H0][ii]; lo_, hi_ = lowT[ii] & o, highT[ii] & o
        return float(np.median(a[lo_]) - np.median(a[hi_])) if lo_.any() and hi_.any() else np.nan
    e5 = round(med(H0, lowT) - med(H0, highT), 4); e5ci = boot(e5stat, users)
    within = lambda m, msk: pct((np.abs(rat[m][msk] - 1) <= .1) & P[m]['found'][msk])
    R['E5'] = dict(tertile_edges_px=[round(float(t1), 2), round(float(t2), 2)],
                   legacy_ratio_median={'low': round(med(H0, lowT), 4), 'mid': round(med(H0, ~lowT & ~highT), 4), 'high': round(med(H0, highT), 4)},
                   v10_ratio_median={'low': round(med(V10, lowT), 4), 'mid': round(med(V10, ~lowT & ~highT), 4), 'high': round(med(V10, highT), 4)},
                   within10_pct={'legacy': {k: within(H0, v) for k, v in (('low', lowT), ('high', highT))}, 'v10': {k: within(V10, v) for k, v in (('low', lowT), ('high', highT))}},
                   diff_low_minus_high=e5, ci95=e5ci, pass_=bool(e5ci[0] > 0),
                   criteria='legacy median predicted/annotated major axis (correct centres): lowest - highest footprint tertile, 95% CI lower bound > 0')
    # E6: label-free scale estimate per participant
    sh, sa, rel = {}, {}, {}
    for u in np.unique(users):
        m = users == u; f = P[V10]['found'][m]
        sa[int(u)] = round(float(np.median(s[m])), 4); sh[int(u)] = round(float(np.median(P[V10]['major'][m][f]) * S1 / DSRC), 4) if f.any() else None
        rel[int(u)] = None if sh[int(u)] is None else round(sh[int(u)] / sa[int(u)] - 1, 4)
    k25 = sum(1 for v in rel.values() if v is not None and abs(v) <= .25); nu = len(rel)
    R['E6'] = dict(users_within_25pct=k25, of=nu, s_hat_median=round(float(np.median([v for v in sh.values() if v is not None])), 4),
                   per_user=dict(s_hat=sh, s_annot=sa, rel_err=rel), pass_=bool(k25 >= np.ceil(.8 * nu)), criteria='>= 80% of participants: |s_hat/s - 1| <= 25%')
    # descriptive
    Dd = dict(methods={}, sensitivity_no_half_pixel_shift={}, footprint_bins=[])
    for m in METHODS:
        Dd['methods'][m] = dict(all=pct(ok[m]), mismatched=pct(ok[m][mis]), matched=pct(ok[m][mat]), found_pct=pct(P[m]['found']),
                                ci95_all=boot(lambda ii: ok[m][ii].mean() * 100, users), ratio_median_correct=round(float(np.nanmedian((P[m]['major'] / D)[ok[m]])), 4) if np.isfinite(P[m]['major']).any() and ok[m].any() else None)
        e = np.hypot(*(P[m]['centre'] - lab[:, :2]).T); f = P[m]['found']
        Dd['methods'][m]['failures_pct'] = dict(not_found=pct(~f), far_gt_1D=pct(f & (e > D)), near_0p1_to_1D=pct(f & (e > .1 * D) & (e <= D)))
        Dd['sensitivity_no_half_pixel_shift'][m] = dict(all=pct(ok_noshift[m]), mismatched=pct(ok_noshift[m][mis]), matched=pct(ok_noshift[m][mat]))
    for lo, hi in ((0, 20), (20, 23), (23, 26), (26, 30), (30, 34), (34, 40), (40, 200)):
        m = (fp >= lo) & (fp < hi)
        if m.any(): Dd['footprint_bins'].append(dict(px=f'{lo}-{hi}', n=int(m.sum()), **{k: pct(ok[k][m]) for k in (H0, V10, 'base:whole:ms_seed', 'ritnet:whole:H0', 'ritnet:whole:v11', 'pure:whole:H0', 'ellseg_all:whole:H0')}))
    Dd['per_user'] = {int(u): dict(n=int((users == u).sum()), s=sa[int(u)], legacy=pct(ok[H0][users == u]), v10=pct(ok[V10][users == u])) for u in np.unique(users)}
    return dict(base=base, R=R, D=Dd)


def main():
    src = Path(sys.argv[1]).resolve(); run = Path(sys.argv[2]).resolve(); syn = '--synthetic' in sys.argv
    curve_p = HERE.parent / 'elevation_20261207' / 'A1_real_curve' / 'real_curve.json'
    man = json.loads((HERE / 'evye_manifest.json').read_text(encoding='utf8')); curve = json.loads(curve_p.read_text(encoding='utf8'))
    if syn:   # synthetic check of the scoring logic; no real prediction or label is read
        rng = np.random.default_rng(1); items = [dict(user=u, file='x', idx=k) for u in range(3, 49) for k in range(180)]; n = len(items)
        D = rng.uniform(22, 45, n); lab = np.c_[rng.uniform(100, 250, n), rng.uniform(80, 180, n), D]; fp = D * S1
        P = {}
        for m in METHODS:
            pr = 1 / (1 + np.exp(-(fp - 20) / 2)) if m == H0 else np.full(n, .97); f = rng.random(n) < pr
            P[m] = dict(found=f | (rng.random(n) < .5), centre=np.where(f[:, None], lab[:, :2] + rng.normal(0, .3, (n, 2)), lab[:, :2] + 20), major=D * np.where(fp < 27, 1.08, 1.0) * rng.uniform(.98, 1.02, n))
        res = score(items, lab, P, curve); R = res['R']
        assert R['E2']['pass_'] and R['E3']['pass_'] and R['E4']['pass_'] and R['E5']['pass_'] and R['E6']['pass_'], json.dumps(R)[:2000]
        print('synthetic OK', json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('pass_', 'diff_pp', 'ci95', 'users_within_25pct')} for k, v in R.items()})); return
    rec = (HERE / '协议_冻结.sha256.txt').read_text(encoding='utf8').upper()
    for p in (curve_p, HERE / 'evye_manifest.json', Path(__file__)):
        assert hashlib.sha256(p.read_bytes()).hexdigest().upper() in rec, f'not frozen: {p.name}'
    out = run / 'results.json'; assert not out.exists(), 'results.json exists: scoring runs once'
    info = json.loads((run / 'run_info.json').read_text(encoding='utf8')); assert info['mode'] == 'test'
    ph = (run / 'predictions.sha256.txt').read_text(encoding='utf8').split()[0]; assert hashlib.sha256((run / 'predictions.npz').read_bytes()).hexdigest() == ph
    items = json.loads((run / 'items.json').read_text(encoding='utf8')); z = np.load(run / 'predictions.npz')
    P = {m: dict(found=z[f"{m.replace(':', '__')}__found"], centre=z[f"{m.replace(':', '__')}__centre"], major=z[f"{m.replace(':', '__')}__major"]) for m in METHODS}
    lab = labels_from_masks(src, items, man); t0 = time.time(); res = score(items, lab, P, curve)
    # independent check of the authors' labels by annotator D (50 images); descriptive, does not change any verdict
    chk = HERE / 'check'; jf = chk / 'annotation' / 'annotations' / 'D_pass1.jsonl'
    if jf.exists():
        key = json.loads((chk / 'check_key.json').read_text(encoding='utf8')); rows = {}
        for l in jf.read_text(encoding='utf8').splitlines():
            if l.strip(): r = json.loads(l); rows[r['item']] = r
        ck = [dict(h5=k['h5'], idx=k['idx'], user=0, file=k['h5']) for k in key]; L2 = labels_from_masks(src, [dict(file=c['h5'], idx=c['idx']) for c in ck], man)
        vis = [i for i in range(len(key)) if rows.get(i, {}).get('state') == 'visible']; dd = []
        for i in vis:
            cx, cy, w, h, _ = rows[i]['ellipse']; dd.append((cx - L2[i, 0], cy - L2[i, 1], max(w, h) / L2[i, 2] - 1, np.hypot(cx - L2[i, 0], cy - L2[i, 1]) <= .1 * L2[i, 2]))
        dd = np.array(dd, float) if dd else np.zeros((0, 4))
        res['D']['label_check'] = dict(n=len(key), annotated=len(rows), visible_by_D=len(vis), states={s: sum(1 for r in rows.values() if r['state'] == s) for s in ('visible', 'none', 'unusable')},
                                       centre_offset_median_xy=np.round(np.median(dd[:, :2], 0), 3).tolist() if len(dd) else None,
                                       centre_dist_median=round(float(np.median(np.hypot(dd[:, 0], dd[:, 1]))), 3) if len(dd) else None,
                                       major_rel_diff_median_pct=round(float(np.median(dd[:, 2]) * 100), 2) if len(dd) else None,
                                       within_0p1_major_pct=pct(dd[:, 3].astype(bool)) if len(dd) else None)
    else:
        res['D']['label_check'] = None
    res['provenance'] = dict(utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), predictions_sha256=ph, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                             curve_sha256=hashlib.sha256(curve_p.read_bytes()).hexdigest(), seconds=round(time.time() - t0, 1))
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf8'); print(json.dumps(res['R'], ensure_ascii=False)[:3000])


if __name__ == '__main__':
    main()
