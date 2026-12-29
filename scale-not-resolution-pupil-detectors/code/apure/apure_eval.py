"""Score the APURE external test once (direction A). Written BEFORE the protocol freeze and before any detector touched APURE;
its sha256 is recorded in protocol.json. Reads: protocol.json, annotation_set.json, annotations (pass 1 = reference, pass 2 =
repeatability), research/apure_run/* predictions and - only for stimulus onsets, time alignment and the Pupil Labs
secondary analysis - the per-subject tables <ID>_sx.xlsx (left eye) / <ID>_dx.xlsx (right eye).

  python -I apure_eval.py [--annotator A]          -> research/apure_protocol/results_<annotator>.json

Definitions (fixed in protocol.json):
  annotated major axis D = max(w, h) of the annotator's cv2.fitEllipse; aspect = min/max; s = D * 0.6 / d_src (d_src 43.93)
  M1 = method accepted AND |c_hat - c| <= 0.1 * D, over pass-1 'visible' frames (misses count as failures)
  diameter of every method = its major axis (native px); reference method for proxy analyses = 'track' (MH-Canon v1.1 V2)
  statistics: ID-cluster bootstrap (the 20 IDs are resampled; 4 persons appear under two IDs, which is disclosed)
"""
import sys, json, argparse, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import numpy as np
from scipy.stats import chi2, spearmanr

D_SRC = 43.925716400146484
K_LB = 0.6
FPS = 60.0
SEED = 20261111
NBOOT = 5000
NBOOT_REFIT = 1000            # bootstrap replicates that refit a logistic model (Z1b, Z1d, Z4)
DENSE_STRIDE = 4              # 15 Hz
POST = (0.5, 2.5); PRE = (-0.5, 0.0)
TAU_IO = 0.10                 # inter-ocular agreement: |log(D_L/D_R) - ID median| <= 0.10
PL_CONF = 0.8                 # Pupil Labs confidence threshold used by the data authors
ALIGN_MAX_LAG = 120           # frames (2 s) searched when aligning the Pupil Labs table to the video
ALIGN_SHIFT_MIN = 8           # shift applied when |lag| >= 8 frames and the peak correlation >= 0.5
DRIFT_MAX = 30                # frames (0.5 s): lag difference between first and last third above this -> C6 not interpretable


# ----------------------------------------------------------------------------------------------------------- statistics
def logit_fit(X, y, ridge=1e-4, it=60):
    n, p = X.shape; b = np.zeros(p); R = np.eye(p) * ridge; R[0, 0] = 0.
    for _ in range(it):
        eta = np.clip(X @ b, -30, 30); mu = 1 / (1 + np.exp(-eta)); w = np.maximum(mu * (1 - mu), 1e-9)
        step = np.linalg.solve(X.T @ (X * w[:, None]) + R, X.T @ (y - mu) - R @ b); b = b + step
        if np.max(np.abs(step)) < 1e-8: break
    eta = np.clip(X @ b, -30, 30)
    return b, float(np.sum(y * eta - np.log1p(np.exp(eta))))


def fe_design(cols, ids):
    u = np.unique(ids); D = [np.ones(len(ids))] + list(cols) + [(ids == g).astype(float) for g in u[1:]]
    return np.column_stack(D)


def amplitude(b, x, ids):
    """Population-averaged amplitude: max - min over p5..p95 of x of the ID-averaged predicted probability
    (each ID's own fixed effect, IDs weighted equally). Robust to IDs whose outcome is (nearly) constant."""
    lo, hi = np.percentile(x, [5, 95]); g = np.linspace(lo, hi, 101); u = np.unique(ids)
    fe = np.concatenate([[0.], b[-(len(u) - 1):]]) if len(u) > 1 else np.zeros(1)
    p = 1 / (1 + np.exp(-np.clip(b[0] + fe[:, None] + b[1] * g[None] + b[2] * g[None] ** 2, -30, 30))); pb = p.mean(0)
    return float(pb.max() - pb.min())


def plausible(f, major):
    """Pupillometry plausibility rule (all methods alike): an accepted sample is kept only if its diameter lies within
    [0.5, 2] x the median accepted diameter of the same method in the same recording."""
    f = np.asarray(f, bool) & np.isfinite(major) & (np.nan_to_num(major) > 0)
    if not f.any(): return f
    med = np.median(major[f]); return f & (major >= .5 * med) & (major <= 2 * med)


def size_model(x, y, ids, cov=()):
    """ID fixed-effects logistic: LRT (2 df) of (x, x^2) given the covariates; amplitude over p5..p95 of x at covariate 0."""
    bf, lf = logit_fit(fe_design([x, x ** 2, *cov], ids), y); br, lr = logit_fit(fe_design(list(cov), ids), y)
    return dict(lrt=2 * (lf - lr), p=float(chi2.sf(max(2 * (lf - lr), 0), 2)), b=bf[:3], amp=amplitude(bf, x, ids))


def size_amp(x, y, ids, cov=()):
    """Amplitude only (full model; used inside bootstrap loops)."""
    b, _ = logit_fit(fe_design([x, x ** 2, *cov], ids), y); return amplitude(b, x, ids)


def boot_ids(ids, rng, n):
    u = np.unique(ids); by = {g: np.where(ids == g)[0] for g in u}
    for _ in range(n):
        pick = rng.choice(u, len(u), replace=True)
        yield np.concatenate([by[g] for g in pick]), np.concatenate([np.full(len(by[g]), j) for j, g in enumerate(pick)])


def ci(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]


def boot_mean(vals, rng):
    v = np.asarray(vals, float)
    return ci([rng.choice(v, len(v)).mean() for _ in range(NBOOT)]) if len(v) >= 3 else [None, None]


def slope_fe(x, r, ids):
    return float(np.linalg.lstsq(fe_design([x], ids), r, rcond=None)[0][1])


def r4(v):
    try: return None if v is None or not np.isfinite(v) else round(float(v), 4)
    except TypeError: return None


def _mx(a):
    a = np.asarray(a, float); return np.where(np.isfinite(a).all(-1), np.max(a, -1), np.nan)


# ----------------------------------------------------------------------------------------------------------- data access
class Data:
    def __init__(self, prot_dir, run_dir, data_root, annotator='A'):
        self.P = Path(prot_dir); self.R = Path(run_dir); self.root = Path(data_root)
        self.aset = json.loads((self.P / 'annotation_set.json').read_text(encoding='utf8'))
        self.items = {it['item']: it for it in self.aset['items']}
        self.ann = self._ann(self.P / 'annotations' / f'{annotator}_pass1.jsonl'); self.ann2 = self._ann(self.P / 'annotations' / f'{annotator}_pass2.jsonl')
        self._npz = {}; self._pl = {}

    @staticmethod
    def _ann(p):
        out = {}
        if p.exists():
            for l in p.read_text(encoding='utf8').splitlines():
                if l.strip(): r = json.loads(l); out[r['item']] = r
        return out

    def video(self, subj, cond, eye):
        return [it['video'] for it in self.items.values() if it['subject'] == subj and it['condition'] == cond and it['eye'] == eye][0]

    def npz(self, arm, video):
        k = (arm, video)
        if k not in self._npz:
            p = self.R / arm.replace(':', '_') / (video.replace('/', '__').replace(' ', '_') + '.npz')
            self._npz[k] = dict(np.load(p, allow_pickle=False)) if p.exists() else None
        return self._npz[k]


def take(z, idx):
    pos = {int(i): k for k, i in enumerate(z['idx'])}; return np.array([pos.get(int(i), -1) for i in idx], int)


def v10_fields(z):
    pick = np.clip(z['pick'], 0, 2); ax = z['axes3'][np.arange(len(pick)), pick]; n = len(pick)
    return dict(H0=(z['found_h0'], z['centre3'][:, 0], _mx(z['axes3'][:, 0])), H1=(z['found_h1'], np.where(z['pv_h1'][:, None], z['centre_h1'], np.nan), np.full(n, np.nan)),
                MH=(z['found'], z['centre'], _mx(ax)), MH_pupil=(z['found_pupil'], z['centre'], _mx(ax)), MH_centre_H0flag=(z['found_h0'], z['centre'], _mx(ax)))


def classic_fields(z, cfg, rule, coord):
    c = z[f'{cfg}_centre'].astype(float); sz = z[f'{cfg}_size']; conf = z[f'{cfg}_conf']; s = z[f'{cfg}_s']
    ok = (sz > 0).all(-1) & (c > 0).all(-1)
    if coord == 'fix': c = c + (.5 / s - .5)[:, None]
    ins = np.isfinite(c).all(-1) & (c[:, 0] >= -.5) & (c[:, 0] <= 399.5) & (c[:, 1] >= -.5) & (c[:, 1] <= 399.5)
    f = ok & ins & ((conf > .66) if rule == 't066' else True)
    return f, np.where(f[:, None], c, np.nan), np.where(f, np.max(sz, -1), np.nan)


def arm_methods():
    M = {}
    for m in ('original', 'replay_s0', 'replay_s1', 'replay_s2', 'ritnet'):
        for k in ('H0', 'H1', 'MH', 'MH_pupil', 'MH_centre_H0flag'):
            M[f'v10:{m}:{k}'] = (f'v10:{m}', (lambda kk: lambda z: v10_fields(z)[kk])(k))
    for m in ('original', 'replay_s0', 'ritnet'):
        M[f'v11:{m}'] = (f'v11:{m}', lambda z: (z['found'], z['centre'], _mx(z['axes'])))
        M[f'v11:{m}:any'] = (f'v11:{m}', lambda z: (z['found_any'], z['centre'], _mx(z['axes'])))
    M['track'] = ('track', lambda z: (z['found'], z['centre'], z['major']))
    for cfg, rules in (('pure', ('any', 't066')), ('pure_wide', ('any', 't066')), ('else', ('any',)), ('excuse', ('any',))):
        for r in rules:
            for coord in ('raw', 'fix'):
                M[f'{cfg}:{r}:{coord}'] = ('classic', (lambda a, b_, c_: lambda z: classic_fields(z, a, b_, c_))(cfg, r, coord))
    for r in ('any', 't066'):
        M[f'purest:{r}'] = ('purest', (lambda rr: lambda z: (((z['purest_size'] > 0).all(-1) & (z['purest_conf'] > (.66 if rr == 't066' else -1.))),
                                                             z['purest_centre'], np.max(z['purest_size'], -1)))(r))
    return M


def predict_annotated(D, rows):
    M = arm_methods(); by_video = {}
    for r in rows: by_video.setdefault(r['video'], []).append(r)
    pred = {}
    for name, (arm, fn) in M.items():
        pred[name] = {}
        for v, rs in by_video.items():
            z = D.npz(arm, v)
            for r in rs: pred[name][r['item']] = (False, np.full(2, np.nan), np.nan)
            if z is None: continue
            f, c, m = fn(z); k = take(z, [r['frame'] for r in rs])
            for r, kk in zip(rs, k):
                if kk >= 0: pred[name][r['item']] = (bool(f[kk]), np.asarray(c[kk], float), float(m[kk]))
    return pred


def dense_series(D, video, method, plaus=False):
    """(idx, found, major, centre) at idx % DENSE_STRIDE == 0 for H0 / MH (v1.0 original), track (v1.1 V2), pure_any (raw).
    plaus=True applies the plausibility rule to the found flag (used for every diameter-based analysis and for the reference)."""
    if method in ('H0', 'MH'):
        z = D.npz('v10:original', video)
        if z is None: return None
        f, c, m = v10_fields(z)[method]; d = z['idx'] % DENSE_STRIDE == 0; r = (z['idx'][d], np.asarray(f)[d], m[d], c[d])
    elif method == 'track':
        z = D.npz('track', video)
        if z is None: return None
        d = z['idx'] % DENSE_STRIDE == 0; r = (z['idx'][d], np.asarray(z['found'])[d], z['major'][d], z['centre'][d])
    elif method == 'pure_any':
        z = D.npz('classic', video)
        if z is None: return None
        f, c, m = classic_fields(z, 'pure', 'any', 'raw'); d = z['idx'] % DENSE_STRIDE == 0; r = (z['idx'][d], f[d], m[d], c[d])
    else:
        raise KeyError(method)
    return (r[0], plausible(r[1], r[2]), r[2], r[3]) if plaus else r


# ----------------------------------------------------------------------------------------------------------- annotations
def annotated_rows(D):
    rows = []
    for k, it in D.items.items():
        a = D.ann.get(k)
        if a is None: continue
        r = dict(item=k, video=it['video'], frame=it['frame'], subject=it['subject'], illum=it['illumination'], condition=it['condition'], eye=it['eye'],
                 point=it['point'], pair=it['pair'], member=it['member'], stratum=it['stratum'], state=a['state'])
        if a['state'] == 'visible':
            cx, cy, w, h, ang = a['ellipse']; r.update(cx=cx, cy=cy, D=max(w, h), aspect=min(w, h) / max(w, h), occl=bool(a.get('occluded')))
        rows.append(r)
    return rows


def m1(pred, vis, name):
    f = np.array([pred[name][r['item']][0] for r in vis]); c = np.array([pred[name][r['item']][1] for r in vis]); g = np.array([[r['cx'], r['cy']] for r in vis])
    e = np.linalg.norm(c - g, axis=1); e[~np.isfinite(e)] = 1e9
    return (f & (e <= .1 * np.array([r['D'] for r in vis]))).astype(float)


# ----------------------------------------------------------------------------------------------------------- Y1-Y5 (pre-extraction draft, unchanged)
def hyp_Y(pred, vis, nonv, y, rng):
    ids = np.array([r['subject'] for r in vis]); s = np.array([r['D'] for r in vis]) * K_LB / D_SRC; rec = np.array([r['video'] for r in vis])
    rec_s = {v: float(np.median(s[rec == v])) for v in np.unique(rec)}
    strat = np.array(['mismatch' if rec_s[v] < .6 else ('matched' if rec_s[v] <= 1.5 else 'oversize') for v in rec])
    H0, MH = y['v10:original:H0'], y['v10:original:MH']; d = MH - H0; out = dict(strata={k: int((strat == k).sum()) for k in ('mismatch', 'matched', 'oversize')})

    def diff_ci(mask):
        bs = [d[mask][ii].mean() for ii, _ in boot_ids(ids[mask], rng, NBOOT)]; return float(d[mask].mean()), ci(bs)
    m = strat == 'mismatch'; n_ids = len(np.unique(ids[m]))
    if n_ids < 3: out['Y1'] = dict(verdict='not testable', n_ids=n_ids)
    else: pt, c = diff_ci(m); out['Y1'] = dict(diff=r4(pt), ci=c, n_ids=n_ids, verdict=bool(pt >= .10 and c[0] > 0))
    m = strat == 'matched'
    if m.any(): pt, c = diff_ci(m); out['Y2'] = dict(diff=r4(pt), ci=c, n_ids=len(np.unique(ids[m])), verdict=bool(c[0] > -.03))
    else: out['Y2'] = dict(verdict='not testable')
    best = lambda cfg, rule: max(y[f'{cfg}:{rule}:raw'].mean(), y[f'{cfg}:{rule}:fix'].mean())
    out['Y3'] = dict(MH=r4(MH.mean()), pure_any=r4(best('pure', 'any')), pure_t066=r4(best('pure', 't066')), coords='better of raw / fixed for PuRe',
                     verdict=bool(MH.mean() >= best('pure', 'any') and MH.mean() >= best('pure', 't066')))
    out['Y3b'] = dict(MH=r4(MH.mean()), purest_any=r4(y['purest:any'].mean()), purest_t066=r4(y['purest:t066'].mean()),
                      verdict=bool(MH.mean() >= y['purest:any'].mean() and MH.mean() >= y['purest:t066'].mean()))
    fa = lambda n: float(np.mean([pred[n][r['item']][0] for r in nonv])) if nonv else np.nan
    out['Y4'] = dict(n_none=len(nonv), H0=r4(fa('v10:original:H0')), MH_centre_H0flag=r4(fa('v10:original:MH_centre_H0flag')), MH=r4(fa('v10:original:MH')),
                     v11=r4(fa('v11:original')), v11_any=r4(fa('v11:original:any')), track=r4(fa('track')),
                     verdict=bool(abs(fa('v10:original:H0') - fa('v10:original:MH_centre_H0flag')) <= .01) if nonv else 'not testable')
    vids = sorted(rec_s); rho = spearmanr([rec_s[v] for v in vids], [float(d[rec == v].mean()) for v in vids])[0]
    out['Y5'] = dict(spearman=r4(rho), n_recordings=len(vids), verdict=bool(rho < 0) if np.isfinite(rho) else 'not testable')
    return out


# ----------------------------------------------------------------------------------------------------------- Z1 / Z2
def z1_annotated(vis, y, rng):
    ids = np.array([r['subject'] for r in vis]); s = np.array([r['D'] for r in vis]) * K_LB / D_SRC; x = np.log2(s / np.median(s))
    asp = np.array([r['aspect'] for r in vis]); cov = (asp - np.median(asp), np.array([float(r['occl']) for r in vis]))
    a = size_model(x, y['v10:original:H0'], ids, cov)
    out = dict(Z1a=dict(lrt=r4(a['lrt']), p=a['p'], b=[r4(v) for v in a['b']], verdict=bool(a['p'] < .05)))
    names = ['v10:original:H0', 'v10:original:MH', 'v11:original', 'track']; amp = {n: size_model(x, y[n], ids, cov)['amp'] for n in names}; bs = {n: [] for n in names}
    for ii, gg in boot_ids(ids, rng, NBOOT_REFIT):
        for n in names: bs[n].append(size_amp(x[ii], y[n][ii], gg, (cov[0][ii], cov[1][ii])))
    out['Z1b'] = {f'A(H0)-A({n})': dict(point=r4(amp[names[0]] - amp[n]), ci=ci(np.array(bs[names[0]]) - np.array(bs[n])),
                                       verdict=bool((lambda c: c[0] is not None and c[0] > 0)(ci(np.array(bs[names[0]]) - np.array(bs[n])))))
                  for n in names[1:]}
    out['amplitudes'] = {n: r4(v) for n, v in amp.items()}
    ill = np.array([r['illum'] for r in vis]); H0 = y['v10:original:H0']; lo_ids, hi_ids = np.unique(ids[ill == 'low']), np.unique(ids[ill == 'high']); bsd = []
    for _ in range(NBOOT):
        l = rng.choice(lo_ids, len(lo_ids)); h = rng.choice(hi_ids, len(hi_ids))
        bsd.append(np.mean(np.concatenate([H0[ids == g] for g in l])) - np.mean(np.concatenate([H0[ids == g] for g in h])))
    grp = (ill == 'low').astype(float); one = np.ones(len(x))
    b1, _ = logit_fit(np.column_stack([one, grp]), H0); b2, _ = logit_fit(np.column_stack([one, grp, x, x ** 2]), H0)
    out['Z1c'] = dict(H0_low_minus_high=r4(H0[ill == 'low'].mean() - H0[ill == 'high'].mean()), ci=ci(bsd), group_logit=r4(b1[1]), group_logit_given_s=r4(b2[1]),
                      median_s_low=r4(np.median(s[ill == 'low'])), median_s_high=r4(np.median(s[ill == 'high'])), note='descriptive secondary analysis')
    return out


def z1d(D, vis, y, rng):
    """Dense proxy analysis with reference 'track'. Validity (non-parametric, fixed before the freeze): reference M1 >= 0.95 on the
    annotations AND >= 0.93 in each tertile of annotated s (a model-based amplitude is noise-dominated when the reference rarely fails)."""
    sa = np.array([r['D'] for r in vis]) * K_LB / D_SRC; q = np.quantile(sa, [1 / 3, 2 / 3]); terc = np.digitize(sa, q)
    ref_m1 = float(y['track'].mean()); ref_terc = [float(y['track'][terc == k].mean()) for k in range(3)]
    valid = bool(ref_m1 >= .95 and min(ref_terc) >= .93); ref_amp = ref_terc
    Y = {'H0': [], 'MH': []}; G, S, RAT = [], [], []
    for v in sorted({it['video'] for it in D.items.values()}):
        t = dense_series(D, v, 'track', plaus=True); h = dense_series(D, v, 'H0'); mh = dense_series(D, v, 'MH')
        if t is None or h is None: continue
        k = take({'idx': t[0]}, h[0]); ok = k >= 0
        rf = np.zeros(len(k), bool); rm = np.full(len(k), np.nan); rc = np.full((len(k), 2), np.nan)
        rf[ok] = t[1][k[ok]]; rm[ok] = t[2][k[ok]]; rc[ok] = t[3][k[ok]]
        val = rf & np.isfinite(rm) & (rm > 0) & np.isfinite(rc).all(1)
        for name, ser in (('H0', h), ('MH', mh)):
            e = np.linalg.norm(np.where(ser[1][:, None], ser[3], np.nan) - rc, axis=1); e[~np.isfinite(e)] = 1e9
            Y[name].append(((ser[1] & (e <= .1 * rm)).astype(float))[val])
        e0 = np.linalg.norm(np.where(h[1][:, None], h[3], np.nan) - rc, axis=1)
        RAT.append(np.where(h[1] & np.isfinite(h[2]) & (e0 <= .1 * rm), np.log(h[2] / rm), np.nan)[val])
        S.append((rm * K_LB / D_SRC)[val]); G.append(np.full(int(val.sum()), v.split('/')[0]))
    if not G: return dict(verdict='not available')
    y0, y1, g, s, rat = np.concatenate(Y['H0']), np.concatenate(Y['MH']), np.concatenate(G), np.concatenate(S), np.concatenate(RAT); x = np.log2(s / np.median(s))
    a = size_model(x, y0, g); am = size_model(x, y1, g); b0, b1 = [], []
    for ii, gg in boot_ids(g, rng, NBOOT_REFIT):
        b0.append(size_amp(x[ii], y0[ii], gg)); b1.append(size_amp(x[ii], y1[ii], gg))
    c0 = ci(b0); holds = bool(a['p'] < .05 and c0[0] is not None and c0[0] > 0)
    okr = np.isfinite(rat); sl = slope_fe(x[okr], rat[okr], g[okr]); sb = [slope_fe(x[okr][ii], rat[okr][ii], gg) for ii, gg in boot_ids(g[okr], rng, NBOOT_REFIT)]
    spans = [np.percentile(s[g == u], 95) / np.percentile(s[g == u], 5) for u in np.unique(g)]
    return dict(reference='track (MH-Canon v1.1 V2)', reference_M1_annotated=r4(ref_m1), reference_M1_by_s_tertile=[r4(v) for v in ref_amp], validity=valid, n_frames=int(len(y0)),
                proxy_accuracy_H0=r4(y0.mean()), proxy_accuracy_MH=r4(y1.mean()), lrt=r4(a['lrt']), p=a['p'], amp_H0=r4(a['amp']), amp_H0_ci=c0,
                amp_MH=r4(am['amp']), amp_MH_ci=ci(b1), flattening_ci=ci(np.array(b0) - np.array(b1)), verdict=(holds if valid else 'not interpretable'),
                Z2_dense_slope=r4(sl), Z2_dense_ci=ci(sb), s_ref_p5_p95=[r4(q) for q in np.percentile(s, [5, 95])], within_ID_span_median=r4(float(np.median(spans))))


def z2_annotated(pred, vis, y, rng):
    ids = np.array([r['subject'] for r in vis]); Dm = np.array([r['D'] for r in vis]); x = np.log2(Dm / np.median(Dm)); out = {}
    for n in ('v10:original:H0', 'v10:original:MH', 'v11:original', 'purest:any'):
        mh = np.array([pred[n][r['item']][2] for r in vis]); mr = np.array([pred['track'][r['item']][2] for r in vis])
        ok = (y[n] > 0) & (y['track'] > 0) & np.isfinite(mh) & np.isfinite(mr) & (mh > 0) & (mr > 0)
        if ok.sum() < 20: out[n] = dict(verdict='not testable', n=int(ok.sum())); continue
        rr = np.log(mh / mr); bs = [slope_fe(x[ok][ii], rr[ok][ii], gg) for ii, gg in boot_ids(ids[ok], rng, NBOOT)]; c = ci(bs)
        out[n] = dict(n=int(ok.sum()), slope_log_ratio_per_doubling=r4(slope_fe(x[ok], rr[ok], ids[ok])), ci=c, verdict=bool(c[0] > 0 or c[1] < 0),
                      own_rel_err_slope_descriptive=r4(slope_fe(x[ok], (mh[ok] - Dm[ok]) / Dm[ok], ids[ok])))
    out['Z2_verdict'] = out['v10:original:H0'].get('verdict')
    return out


# ----------------------------------------------------------------------------------------------------------- Pupil Labs tables
def find_col(header, *keys):
    for j, h in enumerate(header):
        if all(k in str(h or '').lower() for k in keys): return j
    return None


def pl_table(D, subj, cond, eye):
    """Rows of one recording's Pupil Labs sheet, mapped to video frames, then aligned to the 'track' series (cached)."""
    key = (subj, cond, eye)
    if key in D._pl: return D._pl[key]
    import xlsx_dump, apure_video as AV
    p = D.root / subj / f"{subj}_{'sx' if eye == 'left' else 'dx'}.xlsx"
    if not p.exists(): D._pl[key] = (None, f'missing {p.name}'); return D._pl[key]
    sheets = xlsx_dump.read(p); names = list(sheets)
    cand = [n for n in names if ('baseline' in n.lower()) == (cond == 'baseline')]
    if cond == 'audio': cand = [n for n in cand if ('audio' in n.lower() or 'stim' in n.lower())] or cand
    if len(cand) != 1: D._pl[key] = (None, f'sheet for {cond} ambiguous or missing: {names}'); return D._pl[key]
    rows = sheets[cand[0]]; head, body = rows[0], rows[1:]
    J = dict(t=find_col(head, 'millisec'), audio=find_col(head, 'audio'), diam=find_col(head, 'diam'), conf=find_col(head, 'conf'), blink=find_col(head, 'blink'),
             artifact=find_col(head, 'artif') if find_col(head, 'artif') is not None else find_col(head, 'artef'))
    col = lambda j: None if j is None else np.array([float(r[j]) if j < len(r) and isinstance(r[j], (int, float)) else np.nan for r in body])
    T = {k: col(j) for k, j in J.items()}
    vid = D.video(subj, cond, eye); n_vid = AV.container_frames(D.root / vid)
    if abs(len(body) - n_vid) <= .02 * n_vid: frame = np.arange(len(body)); mapping = 'row order'
    elif T['t'] is not None: frame = np.round(T['t'] * FPS / 1000).astype(int); mapping = 'milliseconds'
    else: D._pl[key] = (None, f'no time column: {head}'); return D._pl[key]
    out = dict(frame=frame, mapping=mapping, n_rows=len(body), n_video=n_vid, header=[str(h) for h in head], columns={k: (head[j] if j is not None else None) for k, j in J.items()}, **T)
    out.update(alignment(D, out, vid)); out['frame'] = out['frame'] + out['shift']
    D._pl[key] = (out, None); return D._pl[key]


def alignment(D, pl, vid):
    """Lag (frames) maximising the correlation between the Pupil Labs diameter and the 'track' major axis on the dense grid,
    on the whole recording and on its first / last third (drift check). Shift applied if |lag| >= ALIGN_SHIFT_MIN and r >= 0.5."""
    t = dense_series(D, vid, 'track', plaus=True)
    if t is None or pl['diam'] is None: return dict(shift=0, lag=None, r=None, drift=None, aligned='not checked')
    tv = np.where(t[1], t[2], np.nan); pos = {int(f): k for k, f in enumerate(pl['frame'])}
    pv = pl_valid(pl); pd_ = np.where(pv, pl['diam'], np.nan)

    def best(sel):
        res = []
        for lag in range(-ALIGN_MAX_LAG, ALIGN_MAX_LAG + 1, DENSE_STRIDE):
            k = np.array([pos.get(int(i) - lag, -1) for i in t[0][sel]]); a = tv[sel]; b = np.where(k >= 0, pd_[np.clip(k, 0, None)], np.nan)
            m = np.isfinite(a) & np.isfinite(b) & (b > 0)
            res.append((np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 50 else -1, lag))
        return max(res)
    n = len(t[0]); r_all, lag = best(np.arange(n)); r1, l1 = best(np.arange(n // 3)); r3, l3 = best(np.arange(2 * n // 3, n))
    shift = int(lag) if (abs(lag) >= ALIGN_SHIFT_MIN and r_all >= .5) else 0
    return dict(shift=shift, lag=int(lag), r=r4(r_all), drift=int(l3 - l1), aligned=bool(abs(l3 - l1) <= DRIFT_MAX))


def pl_valid(pl):
    """Pupil Labs sample kept: finite diameter, confidence >= 0.8 (the data authors' threshold), not a blink, plausible size."""
    n = len(pl['diam']); conf = pl['conf'] if pl['conf'] is not None else np.ones(n); blink = pl['blink'] if pl['blink'] is not None else np.zeros(n)
    return plausible(np.isfinite(pl['diam']) & (np.nan_to_num(conf) >= PL_CONF) & ~(np.nan_to_num(blink) > 0), pl['diam'])


def onsets(pl):
    if pl is None or pl['audio'] is None: return None
    on = (np.nan_to_num(pl['audio']) > 0).astype(int); e = np.where(np.diff(on) == 1)[0] + 1; return pl['frame'][e]


# ----------------------------------------------------------------------------------------------------------- C6 / Z3
def epochs(idx, valid, diam, ons):
    res = []
    for o in ons:
        tt = (idx - o) / FPS; pre = (tt >= PRE[0]) & (tt < PRE[1]); post = (tt >= POST[0]) & (tt <= POST[1])
        if pre.sum() == 0 or post.sum() == 0: continue
        fp, fq = valid[pre].mean(), valid[post].mean()
        b = np.nanmean(diam[pre & valid]) if fp >= .5 else np.nan; q = np.nanmean(diam[post & valid]) if fq >= .5 else np.nan
        res.append((b, q, fp, fq))
    return np.array(res) if res else np.zeros((0, 4))


def c6_z3(D, rows, rng):
    METHODS = ['H0', 'MH', 'track', 'pure_any', 'pupil_labs']; dil = {m: {} for m in METHODS}; miss = {m: {} for m in METHODS}; info = {}
    for subj in sorted({it['subject'] for it in D.items.values()}):
        for eye in ('left', 'right'):
            pl, why = pl_table(D, subj, 'audio', eye); on = onsets(pl)
            if on is None or len(on) < 5: info[f'{subj}/{eye}'] = why or 'no usable onsets'; continue
            ioi = float(np.median(np.diff(on))) / FPS
            info[f'{subj}/{eye}'] = dict(n_onsets=int(len(on)), median_ioi_s=r4(ioi), mapping=pl['mapping'], rows=pl['n_rows'], video=pl['n_video'], lag=pl['lag'], r=pl['r'],
                                         drift=pl['drift'], aligned=pl['aligned'], columns=pl['columns'])
            if not (3.5 <= ioi <= 4.5) or pl['aligned'] is False: continue
            vid = D.video(subj, 'audio', eye)
            for m in METHODS:
                if m == 'pupil_labs':
                    if pl['diam'] is None: continue
                    idx, diam, val = pl['frame'], pl['diam'], pl_valid(pl)
                else:
                    sr = dense_series(D, vid, m, plaus=True)
                    if sr is None: continue
                    idx, val, diam, _ = sr
                E = epochs(idx, val, diam, on); ok = np.isfinite(E[:, 0]) & np.isfinite(E[:, 1]) & (E[:, 0] > 0) if len(E) else np.zeros(0, bool)
                if ok.sum() >= 5: dil[m].setdefault(subj, []).append(float(np.mean((E[ok, 1] - E[ok, 0]) / E[ok, 0] * 100)))
                if len(E): miss[m].setdefault(subj, []).append(float(np.mean((1 - E[:, 3]) - (1 - E[:, 2]))))
    idm = lambda d: {k: float(np.mean(v)) for k, v in d.items()}
    out = dict(onset_check=info, methods={})
    for m in METHODS:
        a, b = idm(dil[m]), idm(miss[m])
        out['methods'][m] = dict(n_ids=len(a), dilation_pct=r4(np.mean(list(a.values()))) if a else None, dilation_ci=boot_mean(list(a.values()), rng),
                                 missing_post_minus_pre=r4(np.mean(list(b.values()))) if b else None, missing_ci=boot_mean(list(b.values()), rng))
    a0, a1 = idm(dil['H0']), idm(dil['track']); ks = sorted(set(a0) & set(a1))
    if len(ks) >= 5:
        d = [a0[k] - a1[k] for k in ks]; c = boot_mean(d, rng); out['Z3'] = dict(n_ids=len(ks), H0_minus_track_pct=r4(np.mean(d)), ci=c, verdict=bool(c[0] > 0 or c[1] < 0))
    else: out['Z3'] = dict(verdict='not testable', n_ids=len(ks))
    out['human_pairs'] = human_pairs(D, rows, rng)
    return out


def human_pairs(D, rows, rng):
    """Annotated audio pairs: the member 0.5-2.5 s after the most recent onset is 'post', the other 'baseline phase'.
    Human dilation (post - base) / base vs each method's dilation on the same two frames (both accepted)."""
    vis = {r['item']: r for r in rows if r['state'] == 'visible'}; pairs = {}
    for it in D.items.values():
        if it['stratum'] == 'audio_pair': pairs.setdefault((it['pair'], it['eye']), []).append(it)
    recs = []
    for (pid, eye), its in pairs.items():
        pl, _ = pl_table(D, its[0]['subject'], 'audio', eye); on = onsets(pl)
        if on is None or len(on) == 0 or len(its) != 2: continue
        ph = []
        for it in its:
            prev = on[on <= it['frame']]; ph.append((it['frame'] - prev[-1]) / FPS if len(prev) else np.nan)
        post = [POST[0] <= p <= POST[1] for p in ph]
        if sum(post) != 1 or not all(it['item'] in vis for it in its): continue
        ip, ib = (its[0], its[1]) if post[0] else (its[1], its[0])
        dp, db = vis[ip['item']]['D'], vis[ib['item']]['D']
        if abs(np.log(dp / db)) > np.log(1.5): continue          # plausibility: > 50 % change within 2 s is not physiological
        recs.append(dict(subject=ip['subject'], post=ip['item'], base=ib['item'], human=(dp - db) / db * 100))
    return dict(n_valid_pairs=len(recs), human_dilation_pct=r4(np.mean([r['human'] for r in recs])) if recs else None,
                human_ci=boot_mean([r['human'] for r in recs], rng), pairs=recs)


def human_vs_methods(pred, hp, rng):
    out = {}
    for n in ('v10:original:H0', 'v10:original:MH', 'v11:original', 'track', 'purest:any'):
        d = []
        for r in hp['pairs']:
            a, b = pred[n][r['post']], pred[n][r['base']]
            if a[0] and b[0] and np.isfinite(a[2]) and np.isfinite(b[2]) and a[2] > 0 and b[2] > 0 and abs(np.log(a[2] / b[2])) <= np.log(1.5):
                d.append((a[2] - b[2]) / b[2] * 100 - r['human'])
        out[n] = dict(n=len(d), bias_vs_human_pct=r4(np.mean(d)) if d else None, ci=boot_mean(d, rng))
    return out


# ----------------------------------------------------------------------------------------------------------- C5
def c5(D, pred, vis, y, rng):
    zs = {m: {} for m in ('H0', 'MH', 'track')}
    for subj in sorted({it['subject'] for it in D.items.values()}):
        for cond in ('audio', 'baseline'):
            for m in zs:
                L, R = dense_series(D, D.video(subj, cond, 'left'), m, plaus=True), dense_series(D, D.video(subj, cond, 'right'), m, plaus=True)
                if L is None or R is None: continue
                _, il, ir = np.intersect1d(L[0], R[0], return_indices=True)
                ok = L[1][il] & R[1][ir]
                if ok.sum() < 100: continue
                a, b = L[2][il][ok] / np.median(L[2][il][ok]), R[2][ir][ok] / np.median(R[2][ir][ok])
                zs[m].setdefault(subj, []).append(np.arctanh(np.clip(np.corrcoef(a, b)[0, 1], -.999, .999)))
    zm = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in zs.items()}; ks = sorted(set(zm['H0']) & set(zm['track']))
    out = {}
    if len(ks) >= 5:
        c = boot_mean([zm['track'][k] - zm['H0'][k] for k in ks], rng)
        out['C5a'] = dict(n_ids=len(ks), r_H0=r4(np.tanh(np.mean([zm['H0'][k] for k in ks]))), r_track=r4(np.tanh(np.mean([zm['track'][k] for k in ks]))),
                          r_MH=r4(np.tanh(np.mean(list(zm['MH'].values())))) if zm['MH'] else None, z_diff_ci=c, verdict=bool(c[0] is not None and c[0] > 0))
    else: out['C5a'] = dict(verdict='not testable')
    byp = {}
    for r in vis: byp.setdefault(r['point'], {})[r['eye']] = r
    yv = {n: {r['item']: v for r, v in zip(vis, y[n])} for n in y}; out['C5b'] = {}
    for n in ('v10:original:H0', 'v10:original:MH', 'track'):
        recs = []
        for e in byp.values():
            if set(e) != {'left', 'right'}: continue
            fl, fr = pred[n][e['left']['item']], pred[n][e['right']['item']]
            ok = fl[0] and fr[0] and np.isfinite(fl[2]) and np.isfinite(fr[2]) and fl[2] > 0 and fr[2] > 0
            recs.append((ok, float(np.log(fl[2] / fr[2])) if ok else np.nan, e))
        med = {}
        for ok, v, e in recs:
            if ok: med.setdefault(e['left']['subject'], []).append(v)
        med = {k: float(np.median(v)) for k, v in med.items()}
        agree = [bool(ok and abs(v - med[e['left']['subject']]) <= TAU_IO) for ok, v, e in recs]
        both = [bool(yv[n][e['left']['item']] and yv[n][e['right']['item']]) for _, _, e in recs]
        tp = sum(a and b for a, b in zip(agree, both))
        out['C5b'][n] = dict(n_pairs=len(recs), flagged=sum(agree), precision=r4(tp / max(sum(agree), 1)), recall=r4(tp / max(sum(both), 1)))
    out['C5b']['verdict_track_precision_ge_0.90'] = bool((out['C5b']['track']['precision'] or 0) >= .90)
    return out


# ----------------------------------------------------------------------------------------------------------- Z4 (Pupil Labs pipeline)
def z4(D, rng):
    Y, S, G = [], [], []
    for subj in sorted({it['subject'] for it in D.items.values()}):
        for cond in ('audio', 'baseline'):
            for eye in ('left', 'right'):
                pl, _ = pl_table(D, subj, cond, eye)
                if pl is None or pl['conf'] is None or pl['aligned'] is False: continue
                t = dense_series(D, D.video(subj, cond, eye), 'track', plaus=True)
                if t is None: continue
                pos = {int(f): k for k, f in enumerate(pl['frame'])}; k = np.array([pos.get(int(i), -1) for i in t[0]]); ok = (k >= 0) & t[1]
                kk = k[ok]; lost = np.nan_to_num(pl['conf'][kk], nan=0) < PL_CONF
                if pl['blink'] is not None: lost |= np.nan_to_num(pl['blink'][kk]) > 0
                Y.append((~lost).astype(float)); S.append(t[2][ok] * K_LB / D_SRC); G.append(np.full(int(ok.sum()), subj))
    if not Y: return dict(verdict='not available')
    y, s, g = np.concatenate(Y), np.concatenate(S), np.concatenate(G); x = np.log2(s / np.median(s)); a = size_model(x, y, g)
    bs = [size_amp(x[ii], y[ii], gg) for ii, gg in boot_ids(g, rng, NBOOT_REFIT)]
    return dict(n=int(len(y)), kept=r4(y.mean()), lrt=r4(a['lrt']), p=a['p'], amp=r4(a['amp']), amp_ci=ci(bs), note='descriptive secondary analysis')


# ----------------------------------------------------------------------------------------------------------- repeatability, fallback
def repeatability(D):
    rec = []
    for k, b in D.ann2.items():
        a = D.ann.get(k)
        if a is None: continue
        r = dict(same=a['state'] == b['state'])
        if a['state'] == b['state'] == 'visible':
            r['cd'] = float(np.hypot(a['ellipse'][0] - b['ellipse'][0], a['ellipse'][1] - b['ellipse'][1])); da = max(a['ellipse'][2:4]); r['rd'] = abs(da - max(b['ellipse'][2:4])) / da
        rec.append(r)
    if not rec: return dict(n=0)
    cd = [r['cd'] for r in rec if 'cd' in r]; rd = [r['rd'] for r in rec if 'rd' in r]
    return dict(n=len(rec), state_agreement=r4(np.mean([r['same'] for r in rec])), centre_diff_median=r4(np.median(cd)) if cd else None,
                centre_diff_p90=r4(np.percentile(cd, 90)) if cd else None, rel_diam_diff_median=r4(np.median(rd)) if rd else None)


def fallback(desc, z1a_verdict, z1d_res):
    c1 = desc['within_ID_span_median'] is not None and desc['within_ID_span_median'] < 1.15
    v = z1d_res.get('verdict'); c2 = v is False; c3 = v == 'not interpretable' and z1a_verdict is False
    return dict(span_rule=bool(c1), Z1d_failed=bool(c2), Z1d_uninterpretable_and_Z1a_failed=bool(c3), switch_to_direction_B=bool(c1 or c2 or c3))


# ----------------------------------------------------------------------------------------------------------- main
def run(prot, run_dir, data, annotator='A', out=None, check=True):
    P = Path(prot)
    if check:
        proto = json.loads((P / 'protocol.json').read_text(encoding='utf8'))
        assert proto['eval']['code_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'eval code changed after the freeze'
    rng = np.random.default_rng(SEED); D = Data(P, run_dir, data, annotator); rows = annotated_rows(D)
    vis = [r for r in rows if r['state'] == 'visible']; nonv = [r for r in rows if r['state'] == 'none']
    pred = predict_annotated(D, rows); y = {n: m1(pred, vis, n) for n in pred}
    s = np.array([r['D'] for r in vis]) * K_LB / D_SRC; ids = np.array([r['subject'] for r in vis]); ill = np.array([r['illum'] for r in vis])
    spans = [np.percentile(s[ids == g], 95) / np.percentile(s[ids == g], 5) for g in np.unique(ids) if (ids == g).sum() >= 4]
    res = dict(n_items=len(rows), n_visible=len(vis), n_none=len(nonv), n_unusable=sum(r['state'] == 'unusable' for r in rows),
               descriptives=dict(s_p5_p50_p95=[r4(q) for q in np.percentile(s, [5, 50, 95])], within_ID_span_median=r4(np.median(spans)) if spans else None,
                                 median_s_low=r4(np.median(s[ill == 'low'])), median_s_high=r4(np.median(s[ill == 'high']))),
               M1={n: r4(v.mean()) for n, v in y.items()})
    res['M1_replay_mean'] = r4(np.mean([y[f'v10:replay_s{k}:MH'].mean() for k in range(3)]))
    res['Y'] = hyp_Y(pred, vis, nonv, y, rng)
    res['Z1'] = z1_annotated(vis, y, rng); res['Z1']['Z1d'] = z1d(D, vis, y, rng)
    res['Z2'] = z2_annotated(pred, vis, y, rng)
    res['C5'] = c5(D, pred, vis, y, rng)
    res['C6_Z3'] = c6_z3(D, rows, rng); res['C6_Z3']['methods_vs_human_pairs'] = human_vs_methods(pred, res['C6_Z3']['human_pairs'], rng)
    res['Z4_pupil_labs'] = z4(D, rng)
    res['repeatability'] = repeatability(D)
    res['fallback'] = fallback(res['descriptives'], res['Z1']['Z1a']['verdict'], res['Z1']['Z1d'])
    dest = Path(out) if out else P / f'results_{annotator}.json'
    dest.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda v: v.tolist() if hasattr(v, 'tolist') else str(v)), encoding='utf8')
    print('saved', dest); return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--annotator', default='A'); a = ap.parse_args()
    run(HERE.parent / 'research' / 'apure_protocol', HERE.parent / 'research' / 'apure_run', r'F:\瞳孔数据集\APURE\extracted', a.annotator)
