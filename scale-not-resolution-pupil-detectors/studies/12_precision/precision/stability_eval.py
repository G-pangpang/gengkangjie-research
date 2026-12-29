"""Protocol S: sample-to-sample precision from archived per-frame predictions.   python stability_eval.py --test | --run"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf8')
HERE = Path(__file__).resolve().parent; PK = HERE.parent / 'pkg'
AP = PK / 'direction_a/research/apure_run'; PX = PK / 'project/research/v2_external_20261105/pupilext/pred'
SEED, B = 20261224, 5000


def windows(t, step_ok, a, b, win, need):
    """a, b: dicts(valid, c (n,2), d); returns per window (centre rms a,b ; diameter rms % a,b ; diameter rms px a,b), window ids, jump counts."""
    v = a['valid'] & b['valid']; pair = step_ok & v[1:] & v[:-1]; w = (t[:-1] // win).astype(int)
    rows, ids = [], []
    dc = [np.linalg.norm(np.diff(m['c'], axis=0), axis=1) for m in (a, b)]; dd = [np.diff(m['d']) for m in (a, b)]
    order = np.flatnonzero(pair)
    for k, idx in zip(*(lambda u, s: (u, np.split(order, s[1:])))(*np.unique(w[order], return_index=True))):
        if len(idx) < need: continue
        r = [np.sqrt(np.mean(x[idx] ** 2)) for x in dc]; p = [np.sqrt(np.mean(x[idx] ** 2)) for x in dd]
        m = [np.median(q['d'][idx]) for q in (a, b)]
        rows.append([*r, 100 * p[0] / m[0], 100 * p[1] / m[1], *p]); ids.append(k)
    big = [int((x[order] > .5 * a['d'][:-1][order]).sum()) for x in dc]
    return np.array(rows).reshape(-1, 6), np.array(ids, int), (len(order), *big)


def mh(z):
    c3, a3, i = z['centre3'], z['axes3'].max(-1), np.arange(len(z['pick']))
    h0 = dict(c=c3[:, 0], d=a3[:, 0], valid=z['found_h0'] & z['pv3'][:, 0] & np.isfinite(c3[:, 0]).all(1) & np.isfinite(a3[:, 0]))
    d = a3[i, z['pick']]; m = dict(c=z['centre'], d=d, valid=z['found'] & z['found_pupil'] & np.isfinite(z['centre']).all(1) & np.isfinite(d))
    return h0, m


def cl(z, k): s = z[f'{k}_size']; return dict(c=z[f'{k}_centre'], d=s.max(1), valid=(s > 0).all(1) & np.isfinite(z[f'{k}_centre']).all(1))
def sub(m, k): return {q: v[k] for q, v in m.items()}
def gm(x): return float(np.exp(np.mean(np.log(x))))


NAMES = ['centre_px', 'diameter_pct', 'diameter_px']


def run():
    rng = np.random.default_rng(SEED); out = {}
    vids = sorted((AP / 'v10_original').glob('*.npz')); assert len(vids) == 80
    comp = {k: [] for k in ('v10_vs_H0', 'track_vs_H0', 'pure_vs_H0', 'track_vs_purest_60Hz')}; valid = {}
    for n, f in enumerate(vids):
        z, c, tr, ps = (np.load(AP / d / f.name) for d in ('v10_original', 'classic', 'track', 'purest'))
        h0, m = mh(z); k = z['idx'] % 4 == 0; i15 = z['idx'][k]; h0, m = sub(h0, k), sub(m, k)
        assert (c['idx'] == z['idx']).all() and (tr['idx'] == ps['idx']).all(); pu = sub(cl(c, 'pure'), k)
        t60 = dict(c=tr['centre'], d=tr['major'], valid=tr['found'] & np.isfinite(tr['centre']).all(1) & np.isfinite(tr['major'])); p60 = cl(ps, 'purest')
        o = np.argsort(tr['idx'], kind='stable'); j = o[np.searchsorted(tr['idx'], i15, sorter=o)]; assert (tr['idx'][j] == i15).all(); t15 = sub(t60, j)
        for nm, q in (('H0', h0), ('v10', m), ('PuRe', pu), ('track', t60), ('PuReST', p60)): valid.setdefault(nm, []).append(q['valid'].mean())
        ok = np.diff(i15) == 4; vid = f.stem.split('__')[0]
        for nm, a, b in (('v10_vs_H0', m, h0), ('track_vs_H0', t15, h0), ('pure_vs_H0', pu, h0)): comp[nm].append((vid, *windows(i15 / 60, ok, a, b, 1.0, 12)))
        comp['track_vs_purest_60Hz'].append((vid, *windows(tr['idx'] / 60, np.diff(tr['idx']) == 1, t60, p60, 1.0, 48)))
        if (n + 1) % 20 == 0: print(f'done {n + 1}/80', flush=True)
    out['apure'] = {'valid_frames_pct': {k: round(100 * float(np.mean(v)), 2) for k, v in valid.items()}}
    for nm, L in comp.items():
        L = [x for x in L if len(x[1])]; med = np.array([np.median(x[1], 0) for x in L]); ids = np.array([x[0] for x in L]); u = np.unique(ids)
        lr = np.log(med[:, [0, 2, 4]] / med[:, [1, 3, 5]]); per = np.array([lr[ids == g].mean(0) for g in u])
        bs = per[rng.integers(0, len(u), (B, len(u)))].mean(1); jp = np.sum([x[3] for x in L], 0)
        out['apure'][nm] = dict(recordings=len(L), ids=len(u), windows=int(sum(len(x[1]) for x in L)), pairs=int(jp[0]), jumps_per_10k=[round(1e4 * jp[1] / jp[0], 2), round(1e4 * jp[2] / jp[0], 2)],
            **{q: dict(first=round(float(np.median(med[:, 2 * i])), 4), second=round(float(np.median(med[:, 2 * i + 1])), 4), ratio=round(float(np.exp(per[:, i].mean())), 3),
                       ci95=[round(float(x), 3) for x in np.exp(np.percentile(bs[:, i], [2.5, 97.5]))], ids_above_1=int((per[:, i] > 0).sum())) for i, q in enumerate(NAMES)})
    px = {}
    for cam in ('cam0', 'cam1'):
        z, c = np.load(PX / 'original' / f'{cam}.npz'), np.load(PX / 'classic' / f'{cam}.npz'); t = z['timestamps'] / 1000.; assert (z['timestamps'] == c['timestamps']).all(); t = t - t[0]
        h0, m = mh(z); ok = np.diff(t) <= .060; st = cl(c, 'purest')
        for nm, a, b in (('v10_vs_H0', m, h0), ('v10_vs_purest', m, st)): px.setdefault(nm, {})[cam] = windows(t, ok, a, b, 1.0, 20)
        out.setdefault('pupilext', {})[f'{cam}_frames'] = len(t); out['pupilext'][f'{cam}_valid_pct'] = {k: round(100 * float(q['valid'].mean()), 2) for k, q in (('H0', h0), ('v10', m), ('PuReST', st))}
    for nm, D in px.items():
        n = 1 + max(int(D[c][1].max()) for c in D); full = {}
        for c in D: x = np.full((n, 6), np.nan); x[D[c][1]] = D[c][0]; full[c] = x
        def stat(rows): return np.mean([np.log(np.nanmedian(full[c][rows][:, [0, 2, 4]], 0) / np.nanmedian(full[c][rows][:, [1, 3, 5]], 0)) for c in full], 0)
        L = 10; nb = int(np.ceil(n / L)); bs = np.array([stat((rng.integers(0, n - L + 1, nb)[:, None] + np.arange(L)).ravel()[:n]) for _ in range(B)]); s = stat(np.arange(n)); jp = np.sum([D[c][2] for c in D], 0)
        out['pupilext'][nm] = dict(windows={c: len(D[c][0]) for c in D}, pairs=int(jp[0]), jumps_per_10k=[round(1e4 * jp[1] / jp[0], 2), round(1e4 * jp[2] / jp[0], 2)],
            **{q: dict(first={c: round(float(np.median(D[c][0][:, 2 * i])), 4) for c in D}, second={c: round(float(np.median(D[c][0][:, 2 * i + 1])), 4) for c in D},
                       ratio=round(float(np.exp(s[i])), 3), ci95=[round(float(x), 3) for x in np.exp(np.nanpercentile(bs[:, i], [2.5, 97.5]))]) for i, q in enumerate(NAMES)})
    A, P = out['apure']['v10_vs_H0'], out['pupilext']['v10_vs_H0']
    out['criteria'] = {k: dict(upper=v, met=bool(v < 1.10)) for k, v in dict(S1=A['diameter_pct']['ci95'][1], S2=A['centre_px']['ci95'][1], S3=P['centre_px']['ci95'][1], S4=P['diameter_pct']['ci95'][1]).items()}
    out['sha256'] = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('协议_S.md', 'stability_eval.py')}
    return out


def test():
    r = np.random.default_rng(1); n = 15 * 400; t = np.arange(n) / 15.
    a = dict(c=r.normal(0, .2, (n, 2)), d=60 + r.normal(0, .6, n), valid=np.ones(n, bool)); b = dict(c=r.normal(0, .1, (n, 2)), d=60 + r.normal(0, .3, n), valid=r.random(n) > .02)
    w, ids, j = windows(t, np.ones(n - 1, bool), a, b, 1.0, 12); m = np.sqrt((w ** 2).mean(0)); print('expected .4 .2 1.414 .707 .849 .424; got', m.round(3), 'windows', len(w))
    assert np.allclose(m, [.4, .2, 1.414, .707, .849, .424], rtol=.05)


if __name__ == '__main__':
    if '--test' in sys.argv: test(); sys.exit()
    rec = dict(l.split()[::-1] for l in (HERE / 'freeze.sha256.txt').read_text(encoding='utf8').splitlines() if l.strip())
    for f in ('协议_S.md', 'stability_eval.py'): assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == rec[f], f'{f} changed after freeze'
    dest = HERE / 'results_S.json'; assert not dest.exists(), 'already computed'
    r = run(); dest.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding='utf8'); print(json.dumps(r, ensure_ascii=False, indent=1))
