"""Score the Plan-1 pilot (protocol research/adapt_pilot_20261125/试验协议.md). Labels are read only here.

  python adapt_pilot_eval.py            -> research/adapt_pilot_20261125/results_pilot.json + printed tables
Accuracy targets (15) and their metrics follow v12_eval / v11_eval exactly; TF = max(v1.1 frozen, ms_seed) per target,
taken from research/v12_dev_20261124/results_v12.json (RITnet). Closed-eye FA uses each device's own models.
"""
import common
import json
import numpy as np
import phase0_eval as E
import scale_sweep as S
import adapt_pilot as A
import mh_run as MR

OUT = A.OUT
ARMS = ['A0', 'A1', 'A2', 'D1']
TARGETS = ['openeds', 'neepu', 'excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens', 'mrl01', 'mrl02', 'mrl03'] + A.SWEEP
FA_DEV = ['mrl01', 'mrl02', 'mrl03', 'popeye']
METRIC = dict(openeds='c5', neepu='c2', mrl01='native_c2', mrl02='native_c2', mrl03='native_c2')


def err(f, c, g):
    e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); e[~np.isfinite(e)] = 1e9; return e


def load(dev):
    return dict(np.load(OUT / 'pred' / f'{dev}.npz'))


def score(dev, z):
    """{arm: value in %} for the device's accuracy metric, plus FA dict where relevant; also pseudo-label precision inputs."""
    out, fa = {}, {}
    ds, idx = z['src_ds'], z['src_idx']
    if dev in A.SWEEP:
        name, k = dev.split('_f'); k = float(k); c, _, _ = S.gt_native(name)
        g = np.array([S.transform(np.zeros(tuple(z['shapes'][j]), np.uint8), c[i], 'fov', k)[1] for j, i in enumerate(idx)])
        for a in ARMS: out[a] = float((err(z[f'{a}__found'], z[f'{a}__centre'], g) / k <= 5).mean() * 100)
        return out, fa, g, lambda e: e / k <= 5
    if dev == 'openeds':
        ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers'][idx]; valid = (ref['pupil_area'] > 0)[idx]
        for a in ARMS: out[a] = float((err(z[f'{a}__found'], z[f'{a}__centre'], g)[valid] <= 5).mean() * 100)
        return out, fa, g, lambda e: e <= 5
    if dev == 'neepu':
        rows = E.neepu_rows(); g = np.array([r['center'] for r in rows])[idx]; people = np.array([r['person'] for r in rows])[idx]; allv = np.ones(len(g), bool)
        for a in ARMS: out[a] = E.macro(err(z[f'{a}__found'], z[f'{a}__centre'], g) <= 2, people, allv) * 100
        return out, fa, g, lambda e: e <= 2
    if dev == 'popeye':
        cl = E.popeye_classes()[idx]
        for a in ARMS: fa[a] = float(z[f'{a}__found'][cl == 'closed'].mean() * 100); out[a] = float((~z[f'{a}__found'][cl == 'correct']).mean() * 100)
        return {}, dict(closed_fa=fa, open_missing=out), None, None
    if dev.startswith('mrl'):
        s = dev[3:]; op = ds == 'mrl'; cidx = ds == 'closed'
        ref, sub, sensor = E.R.V.cohort('mrl'); io = idx[op]; sh = z['shapes'][op]
        g = np.full((len(idx), 2), np.nan)
        for a in ARMS:
            cc = E.to_canonical(np.where(z[f'{a}__found'][op][:, None], z[f'{a}__centre'][op], np.nan), sh)
            e = np.linalg.norm(cc - ref['centers'][io], axis=1); e[~np.isfinite(e)] = 1e9; ne = e / ref['native_scale'][io]
            out[a] = E.macro(ne <= 2, sub[io], ref['valid'][io] & (sensor[io] == s)) * 100
        sen, subc = E.closed_meta(); ic = idx[cidx]; assert (sen[ic] == s).all()
        for a in ARMS:
            f = z[f'{a}__found'][cidx]; fa[a] = float(np.mean([f[subc[ic] == p].mean() for p in np.unique(subc[ic])]) * 100)
        return out, dict(closed_fa=fa), None, None
    # HIST datasets: canonical C5, macro over recordings
    ref, sub, sensor = E.R.V.cohort(ds[0])
    for a in ARMS:
        cc = E.to_canonical(np.where(z[f'{a}__found'][:, None], z[f'{a}__centre'], np.nan), z['shapes'])
        e = np.linalg.norm(cc - ref['centers'][idx], axis=1); e[~np.isfinite(e)] = 1e9
        out[a] = E.macro(e <= 5, sub[idx], ref['valid'][idx]) * 100
    return out, fa, None, None


def tf_reference():
    r = json.load(open(common.ROOT / 'research' / 'v12_dev_20261124' / 'results_v12.json', encoding='utf8'))
    dev, sw = r['dev']['ritnet'], r['sweep']['ritnet']; ref = {}
    for t in TARGETS:
        if t in A.SWEEP:
            name, k = t.split('_f'); x = sw[name]; i = x['conds'].index(f'fov{k}')
            ref[t] = {m: float(x[m][i]) for m in ('v11', 'ms_seed')}
        else:
            m = METRIC.get(t, 'c5'); ref[t] = {k: float(dev[t][k][m]) * 100 for k in ('v11', 'ms_seed')}
    fa = {d: {k: float(dev['popeye' if d == 'popeye' else 'closed_' + d][k]['closed_fa']) * 100 for k in ('v11', 'ms_seed')} for d in FA_DEV}
    return ref, fa


def repro_check():
    """A0 (re-implemented rit640 single pass) against the earlier RITnet H0 outputs (v1.0 RITnet run), where aligned."""
    out = {}
    for dev in ['excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens', 'openeds', 'neepu', 'popeye']:
        ds = {'neepu': 'neepu_halves'}.get(dev, dev); p = MR.OUT1 / 'mh_ritnet' / 'ritnet' / f'{ds}.npz'
        if not p.exists(): continue
        o = dict(np.load(p)); z = load(dev); n = min(len(o['found_h0']), len(z['A0__found']))
        f0, c0 = o['found_h0'][:n].astype(bool), o['centre3'][:n, 0]; f1, c1 = z['A0__found'][:n], z['A0__centre'][:n]
        both = f0 & f1 & np.isfinite(c0).all(1) & np.isfinite(c1).all(1)
        out[dev] = dict(found_agree=float((f0 == f1).mean()), max_centre_diff=float(np.abs(c0[both] - c1[both]).max()) if both.any() else None, n=int(n))
    return out


def pseudo_precision(dev, g, ok_fn):
    """Fraction of pseudo-labels within the target's own tolerance (labels used only here)."""
    if g is None: return None
    z = load(dev); res = {}
    for k in (0, 1):
        L = json.loads((OUT / 'train_logs' / f'{dev}_labels_f{k}.json').read_text(encoding='utf8'))
        for arm, v in L.items():
            if not v['n']: continue
            e = np.linalg.norm(np.array(v['ell'])[:, :2] - g[np.array(v['idx'])], axis=1)
            res.setdefault(arm, []).append((int(ok_fn(e).sum()), v['n']))
    n_img = len(z['fold'])
    return {arm: dict(n=sum(b for _, b in v), coverage=round(sum(b for _, b in v) / n_img * 100, 1), precision=round(sum(a for a, _ in v) / max(1, sum(b for _, b in v)) * 100, 1)) for arm, v in res.items()}


def main():
    ref, fa_ref = tf_reference(); acc, fa, prec = {}, {}, {}
    for dev in A.DEVICES:
        z = load(dev); o, f, g, okf = score(dev, z)
        if dev in TARGETS: acc[dev] = o
        if f: fa[dev] = f
        if g is not None: prec[dev] = pseudo_precision(dev, g, okf)
    rows = {t: dict(A0=acc[t]['A0'], A1=acc[t]['A1'], A2=acc[t]['A2'], D1=acc[t]['D1'], v11=ref[t]['v11'], ms_seed=ref[t]['ms_seed'], TF=max(ref[t].values())) for t in TARGETS}
    d_tf = np.array([rows[t]['A2'] - rows[t]['TF'] for t in TARGETS]); d_a1 = np.array([rows[t]['A2'] - rows[t]['A1'] for t in TARGETS])
    fa_rows = {d: dict(A0=fa[d]['closed_fa']['A0'], A2=fa[d]['closed_fa']['A2'], A1=fa[d]['closed_fa']['A1'], D1=fa[d]['closed_fa']['D1'], **{f'{k}_ref': v for k, v in fa_ref[d].items()}) for d in FA_DEV}
    c1 = dict(mean=round(float(d_tf.mean()), 2), worst=round(float(d_tf.min()), 2), worst_target=TARGETS[int(np.argmin(d_tf))], ok=bool(d_tf.mean() >= 5 and d_tf.min() >= -1.5))
    c2 = dict(mean=round(float(d_a1.mean()), 2), ok=bool(d_a1.mean() >= 3))
    c3 = {d: dict(delta=round(fa_rows[d]['A2'] - fa_rows[d]['A0'], 2), ok=bool(fa_rows[d]['A2'] - fa_rows[d]['A0'] <= 1.0)) for d in FA_DEV}
    verdict = dict(C1=c1, C2=c2, C3=c3, C3_ok=all(v['ok'] for v in c3.values()), passed=bool(c1['ok'] and c2['ok'] and all(v['ok'] for v in c3.values())))
    res = dict(note='Plan-1 pilot scoring (protocol 试验协议.md); RITnet; values in %.', targets=rows, closed_fa=fa_rows, popeye=fa.get('popeye'),
               verdict=verdict, pseudo_labels=prec, repro_A0_vs_v10_H0=repro_check(),
               d1_mean_vs_tf=round(float(np.mean([rows[t]['D1'] - rows[t]['TF'] for t in TARGETS])), 2))
    common.dump(OUT / 'results_pilot.json', res)
    print('target'.ljust(15), ''.join(k.rjust(9) for k in ['A0', 'A1', 'A2', 'D1', 'v11', 'ms_seed', 'A2-TF', 'A2-A1']))
    for t in TARGETS:
        r = rows[t]; print(t.ljust(15), ''.join(f'{r[k]:9.1f}' for k in ['A0', 'A1', 'A2', 'D1', 'v11', 'ms_seed']), f'{r["A2"] - r["TF"]:9.1f}', f'{r["A2"] - r["A1"]:9.1f}')
    print('closed FA', json.dumps(fa_rows, indent=None, default=float))
    print('verdict', json.dumps(verdict, ensure_ascii=False, default=float))
    print('pseudo', json.dumps(prec, ensure_ascii=False, default=float))
    print('repro', json.dumps(res['repro_A0_vs_v10_H0'], default=float))


if __name__ == '__main__':
    main()
