"""R6-D analysis (revision6_plan.md with amendments 2 and 3): alignment, D0 domain check and preprocessing choice, D1 blink-locked
error, D2 required padding, D3 tone-evoked response. Reads the saved model outputs of r6d_apure_infer.py; runs no model.
  cache    workbooks -> rev6/cache/apure/<subj>_<cond>_<eye>.npz
  align    two-parameter alignment per recording and preprocessing, D0, chosen.json   (refuses to overwrite)
  analyse  D1-D3 for the chosen preprocessing -> r6d_results.json                      (refuses to overwrite)
Usage: python r6d_apure_analyse.py cache|align|analyse"""
import sys, os, json, glob, time, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev6_common as C
from scipy import stats
ROOT = r'<local path removed>'; CA = C.REV6 / 'cache' / 'apure'; OUT = C.REV6 / 'out' / 'apure'; PRED = OUT / 'preds'
SEEDS = ['tts_s0', 'tts_s1', 'tts_s2']; FP = 1000 / 60
def log(s): print(s, flush=True)
def recs():
    """recordings with a usable video (amendment 4: decodable frames >= 90% of the workbook samples)"""
    out = []
    for p in sorted(CA.glob('*.npz')):
        t = np.load(p)['t']                                                           # amendment 5: frames must cover 90% of the workbook span at 60 fps
        if int(np.load(PRED / f'{p.stem}.npz')['n_frames']) >= 0.9 * (t[-1] - t[0]) * 60 / 1000: out.append(p.stem)
        else: log(f'excluded (video not decodable to the end): {p.stem}')
    return out
def runs(b):
    d = np.diff(np.r_[0, b.astype(np.int8), 0]); return np.flatnonzero(d == 1), np.flatnonzero(d == -1)      # [start, end)

def cache():
    import openpyxl
    CA.mkdir(parents=True, exist_ok=True); fs = sorted(glob.glob(ROOT + r'\*\*_[ds]x.xlsx'))
    for i, f in enumerate(fs):
        subj = os.path.basename(os.path.dirname(f)); eye = 'right' if f.endswith('_dx.xlsx') else 'left'
        wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        for ws in wb.worksheets:
            cond = ws.title.strip().lower(); assert cond in ('audio', 'baseline'), ws.title
            rows = list(ws.iter_rows(values_only=True)); hdr = [str(c).split('(')[0].strip().lower() for c in rows[0][:6]]
            assert [h[:4] for h in hdr] in (['mill', 'conf', 'diam', 'blin', 'arti', 'audi'], ['mill', 'conf', 'diam', 'blin', 'arte', 'audi']), hdr
            A = np.array([[np.nan if c is None else float(c) for c in r[:6]] for r in rows[1:] if r[0] is not None], np.float64)
            np.savez(CA / f'{subj}_{cond}_{eye}.npz', t=A[:, 0], conf=A[:, 1], D=A[:, 2], blink=A[:, 3] > 0, art=A[:, 4] > 0, aud=A[:, 5] > 0)
        log(f'cache done {i + 1}/{len(fs)}')

def tts_diam(rec, kind):
    z = np.load(PRED / f'{rec}.npz'); P = np.stack([z[f'{s}_{kind}'] for s in SEEDS])                              # (3, n, 3)
    return np.exp(P[:, :, 2].astype(np.float64)).mean(0)

def far_from_blink(t, blink, ms=500):
    tb = t[blink]
    if len(tb) == 0: return np.ones(len(t), bool)
    j = np.clip(np.searchsorted(tb, t), 1, len(tb) - 1); return np.minimum(np.abs(t - tb[j - 1]), np.abs(t - tb[j])) >= ms

def align_one(t, Ds, keep, Dt):
    """maximise the correlation between shipped and TTS diameter over (f, delta); returns f, delta, spearman, n"""
    n = len(Dt); rt = stats.rankdata(Dt).astype(np.float64); t = t[keep]; ds = Ds[keep]
    def grid(fs, deltas, sub):
        tt, dd = t[::sub], ds[::sub]; best = (-2, None, None)
        for f in fs:
            idx = np.rint((tt[None, :] + deltas[:, None]) * f / 1000).astype(np.int64); ok = (idx >= 0) & (idx < n)
            y = rt[np.clip(idx, 0, n - 1)]; w = ok.astype(np.float64); cnt = w.sum(1); good = cnt >= 0.9 * len(tt)
            if not good.any(): continue
            x = stats.rankdata(dd)[None, :] * np.ones_like(w)
            mx = (x * w).sum(1) / np.maximum(cnt, 1); my = (y * w).sum(1) / np.maximum(cnt, 1)
            cov = ((x - mx[:, None]) * (y - my[:, None]) * w).sum(1); vx = ((x - mx[:, None]) ** 2 * w).sum(1); vy = ((y - my[:, None]) ** 2 * w).sum(1)
            r = np.where(good, cov / np.sqrt(np.maximum(vx * vy, 1e-30)), -2); k = int(r.argmax())
            if r[k] > best[0]: best = (float(r[k]), float(f), float(deltas[k]))
        return best
    _, f0, d0 = grid(np.arange(58, 68.0001, 0.05), np.arange(-2000, 30000.1, 50), 4)
    if f0 is None: return None
    _, f1, d1 = grid(np.arange(f0 - 0.06, f0 + 0.0601, 0.002), np.arange(d0 - 60, d0 + 60.1, 4), 1)
    idx = np.rint((t + d1) * f1 / 1000).astype(np.int64); ok = (idx >= 0) & (idx < n)
    rho = float(stats.spearmanr(ds[ok], Dt[idx[ok]])[0])
    return dict(f=f1, delta=d1, spearman=rho, n=int(ok.sum()), coarse=[f0, d0])

def align():
    dst = OUT / 'align.json'; assert not dst.exists(), 'alignment already done'
    R = {}; names = recs()
    for i, rec in enumerate(names):
        z = np.load(CA / f'{rec}.npz'); keep = ~z['blink'] & ~z['art'] & np.isfinite(z['D']) & (z['D'] > 0) & far_from_blink(z['t'], z['blink'])
        R[rec] = {k: align_one(z['t'], z['D'], keep, tts_diam(rec, k)) for k in ('P1', 'P2')}
        log(f"{rec} " + '  '.join(f"{k} f={v['f']:.3f} delta={v['delta']:.0f} rho={v['spearman']:.3f}" if v else f'{k} none' for k, v in R[rec].items()) + f'  done {i + 1}/{len(names)}')
    subj = sorted({r.split('_')[0] for r in names}); D0 = {}
    for k in ('P1', 'P2'):
        per = {s: float(np.mean([R[r][k]['spearman'] if R[r][k] else np.nan for r in names if r.split('_')[0] == s])) for s in subj}
        D0[k] = dict(subject_median=float(np.nanmedian(list(per.values()))), per_subject=per, n_recordings_ge_0p8=int(sum(1 for r in names if R[r][k] and R[r][k]['spearman'] >= 0.8)), n_recordings=len(names))
        D0[k]['pass_'] = bool(D0[k]['subject_median'] >= 0.8)
    chosen = 'P1' if D0['P1']['pass_'] else ('P2' if D0['P2']['pass_'] else 'P1')
    status = 'confirmatory' if D0[chosen]['pass_'] else 'exploratory (D0 failed for both preprocessings)'
    dst.write_text(json.dumps(dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), recordings=R, D0=D0), indent=1))
    (OUT / 'chosen.json').write_text(json.dumps(dict(preprocessing=chosen, status=status, D0={k: v['subject_median'] for k, v in D0.items()}), indent=1))
    log(json.dumps(dict(chosen=chosen, status=status, D0={k: v['subject_median'] for k, v in D0.items()}))); log('done 1/1')

def frame_grid(rec, kind, al):
    """shipped diameter and flags on the video frame grid; TTS diameter per frame"""
    z = np.load(CA / f'{rec}.npz'); Dt = tts_diam(rec, kind); n = len(Dt); t = z['t']
    ft = np.arange(n) * 1000 / al['f'] - al['delta']                                 # workbook time of each frame
    j = np.clip(np.searchsorted(t, ft), 1, len(t) - 1); j = np.where(np.abs(ft - t[j - 1]) <= np.abs(ft - t[j]), j - 1, j); gap = np.abs(ft - t[j])
    inside = (ft >= t[0] - FP) & (ft <= t[-1] + FP)
    Ds = np.where((gap <= FP) & np.isfinite(z['D'][j]) & (z['D'][j] > 0), z['D'][j], np.nan)
    return dict(Dt=np.where(inside, Dt, np.nan), Ds=np.where(inside, Ds, np.nan), blink=z['blink'][j] & inside, art=z['art'][j] & inside, aud=z['aud'][j] & inside, inside=inside)

def blink_errors(G):
    """per estimator: list of (side, d, signed relative error) over valid episodes"""
    b = G['blink']; s, e = runs(b); n = len(b); out = dict(Ds=[], Dt=[]); n_ep = 0
    for a, z in zip(s, e):
        if z - a > 60 or a - 13 < 0 or z + 13 > n or b[a - 13:a].any() or b[z:z + 13].any(): continue
        anc = {}
        for k in ('Ds', 'Dt'):
            pre, post = G[k][a - 13:a - 10], G[k][z + 10:z + 13]
            anc[k] = (np.nanmedian(pre) if np.isfinite(pre).any() else np.nan, np.nanmedian(post) if np.isfinite(post).any() else np.nan)
        if not all(np.isfinite(v) and v > 0 for k in anc for v in anc[k]): continue
        n_ep += 1; x0, x1 = a - 12, z + 11                                             # anchor positions (centres of the windows)
        for k in ('Ds', 'Dt'):
            for d in range(1, 11):
                for side, f in ((0, a - d), (1, z - 1 + d)):
                    v = G[k][f]
                    if not np.isfinite(v) or v <= 0: out[k].append((side, d, np.nan)); continue
                    ref = anc[k][0] + (anc[k][1] - anc[k][0]) * (f - x0) / (x1 - x0); out[k].append((side, d, v / ref - 1))
    return {k: np.array(v, np.float64).reshape(-1, 3) for k, v in out.items()}, n_ep

def mask_pad(blink, pad):
    if pad == 0: return blink.copy()
    k = np.ones(2 * pad + 1); return np.convolve(blink.astype(np.float64), k, 'same') > 0

PIPES = dict(shipped_100=('Ds', 6), shipped_50=('Ds', 3), tts_100=('Dt', 6), tts_17=('Dt', 1))

def tone_trials(G, al, extra=None):
    """per pipeline: removed share, list of trial responses"""
    on, _ = runs(G['aud']); f = al['f']; pre = int(round(0.5 * f)); post = int(round(3.0 * f)); w0, w1 = int(round(0.5 * f)), int(round(2.0 * f)); n = len(G['Dt']); res = {}
    for name, (k, pad) in PIPES.items():
        rm = mask_pad(G['blink'], pad)
        if extra is not None: rm = rm | extra
        D = np.where(rm, np.nan, G[k]); tr = []; n_all = 0
        for o in on:
            if o - pre < 0 or o + post > n: continue
            n_all += 1; ep = D[o - pre:o + post]; ok = np.isfinite(ep)
            base = np.nanmean(ep[:pre]) if ok[:pre].any() else np.nan; win = ep[pre + w0:pre + w1]
            if ok.mean() < 0.8 or not np.isfinite(base) or not np.isfinite(win).any(): continue
            tr.append(float((np.nanmean(win) / base - 1) * 100))
        ins = G['inside']; res[name] = dict(removed=float(rm[ins].mean() * 100), missing=float((~np.isfinite(D[ins])).mean() * 100), trials=tr, n_onsets=n_all)
    return res

def tmean(x):
    x = np.array([v for v in x if v is not None and np.isfinite(v)], np.float64)
    if len(x) < 2: return dict(mean=float(x.mean()) if len(x) else None, ci=None, n=int(len(x)))
    hw = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)); return dict(mean=float(x.mean()), ci=[float(x.mean() - hw), float(x.mean() + hw)], n=int(len(x)))

def analyse():
    dst = OUT / 'r6d_results.json'; assert not dst.exists(), 'R6-D already analysed once'
    ch = json.loads((OUT / 'chosen.json').read_text()); kind = ch['preprocessing']; AL = json.loads((OUT / 'align.json').read_text())['recordings']
    names = recs(); subj = sorted({r.split('_')[0] for r in names}, key=lambda s: (s[-1], int(s[:-1])))
    E = {}; T = {}; TA = {}; n_ep = {}
    for i, rec in enumerate(names):
        s, cond, eye = rec.split('_'); al = AL[rec][kind]
        if al is None: continue
        G = frame_grid(rec, kind, al); er, ne = blink_errors(G); n_ep[rec] = ne
        for k in er: E.setdefault((s, eye, k), []).append(er[k])
        if cond == 'audio': T[(s, eye)] = tone_trials(G, al); TA[(s, eye)] = tone_trials(G, al, extra=G['art'])
        log(f'{rec} episodes {ne}  done {i + 1}/{len(names)}')
    # D1 / D2
    def per_subject(k, fn):
        out = {}
        for s in subj:
            v = [fn(np.concatenate(E[(s, eye, k)])) for eye in ('left', 'right') if (s, eye, k) in E and len(np.concatenate(E[(s, eye, k)]))]
            v = [x for x in v if x is not None]
            if v: out[s] = np.nanmean(np.array(v, np.float64), 0)
        return out
    def absmed(A): return np.array([np.nanmedian(np.abs(A[A[:, 1] == d, 2])) * 100 if (A[:, 1] == d).any() else np.nan for d in range(1, 11)])
    def signed(side): return lambda A: np.array([np.nanmedian(A[(A[:, 1] == d) & (A[:, 0] == side), 2]) * 100 if ((A[:, 1] == d) & (A[:, 0] == side)).any() else np.nan for d in range(1, 11)])
    def lost(A): return np.array([np.mean(~np.isfinite(A[A[:, 1] == d, 2])) * 100 if (A[:, 1] == d).any() else np.nan for d in range(1, 11)])
    def padding(curve):
        for p in range(0, 10):
            if np.all(curve[p:] <= 5): return p
        return None
    D = {}
    for k, nm in (('Ds', 'shipped'), ('Dt', 'tts')):
        ps = per_subject(k, absmed); M = np.array([ps[s] for s in ps]); macro = np.nanmean(M, 0)
        D[nm] = dict(abs_error_by_d=[float(x) for x in macro], required_padding_frames=padding(macro), per_subject_padding={s: padding(v) for s, v in ps.items()},
                     per_subject_d1_d2_d3={s: [float(x) for x in v[:3]] for s, v in ps.items()},
                     signed_before_onset=[float(x) for x in np.nanmean(np.array(list(per_subject(k, signed(0)).values())), 0)],
                     signed_after_offset=[float(x) for x in np.nanmean(np.array(list(per_subject(k, signed(1)).values())), 0)],
                     missing_share_by_d=[float(x) for x in np.nanmean(np.array(list(per_subject(k, lost).values())), 0)], n_subjects=int(len(ps)))
    a, b = D['tts']['per_subject_d1_d2_d3'], D['shipped']['per_subject_d1_d2_d3']; cs = sorted(set(a) & set(b))
    D['tts_lower_than_shipped'] = {f'd{d + 1}': f"{sum(a[s][d] < b[s][d] for s in cs)}/{len(cs)}" for d in range(3)}
    # D3
    def d3(TT):
        out = {}; per = {p: {} for p in PIPES}
        for p in PIPES:
            for s in subj:
                eyes = [TT[(s, e)][p] for e in ('left', 'right') if (s, e) in TT]
                if not eyes: continue
                per[p][s] = dict(removed=float(np.mean([x['removed'] for x in eyes])), missing=float(np.mean([x['missing'] for x in eyes])), valid=float(np.mean([len(x['trials']) for x in eyes])),
                                 onsets=float(np.mean([x['n_onsets'] for x in eyes])),
                                 resp=float(np.mean([np.mean(x['trials']) for x in eyes if len(x['trials']) >= 5])) if any(len(x['trials']) >= 5 for x in eyes) else None,
                                 se=float(np.mean([np.std(x['trials'], ddof=1) / math.sqrt(len(x['trials'])) for x in eyes if len(x['trials']) >= 5])) if any(len(x['trials']) >= 5 for x in eyes) else None)
            v = per[p]; out[p] = dict(removed=tmean([x['removed'] for x in v.values()]), missing=tmean([x['missing'] for x in v.values()]), valid_trials=tmean([x['valid'] for x in v.values()]),
                                      onsets=tmean([x['onsets'] for x in v.values()]), response=tmean([x['resp'] for x in v.values()]), within_subject_se=tmean([x['se'] for x in v.values()]))
        ss = [s for s in subj if all(s in per[p] for p in PIPES)]
        out['lowest_missing_is_tts_17'] = f"{sum(per['tts_17'][s]['missing'] < min(per[p][s]['missing'] for p in PIPES if p != 'tts_17') for s in ss)}/{len(ss)}"
        out['more_valid_trials_tts_17_vs_shipped_100'] = f"{sum(per['tts_17'][s]['valid'] > per['shipped_100'][s]['valid'] for s in ss)}/{len(ss)}"
        for x, y in (('shipped_50', 'shipped_100'), ('tts_17', 'tts_100'), ('tts_17', 'shipped_100'), ('tts_100', 'shipped_100')):
            out[f'response_{x}_minus_{y}'] = tmean([per[x][s]['resp'] - per[y][s]['resp'] for s in ss if per[x][s]['resp'] is not None and per[y][s]['resp'] is not None])
            out[f'se_{x}_minus_{y}'] = tmean([per[x][s]['se'] - per[y][s]['se'] for s in ss if per[x][s]['se'] is not None and per[y][s]['se'] is not None])
        out['per_subject'] = per; return out
    res = dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), preprocessing=kind, status=ch['status'], n_recordings=len(names), n_episodes=int(sum(n_ep.values())), D1_D2=D, D3=d3(T), D3_artifact_removed=d3(TA),
               note='d counts frames from the shipped Pupil Labs blink flag, not from a closed-eye annotation; each estimator is scored against its own interpolation')
    dst.write_text(json.dumps(res, indent=1))
    log(f"preprocessing {kind} ({ch['status']}); episodes {res['n_episodes']}")
    for nm in ('shipped', 'tts'): log(f"{nm:8s} |err| d=1..10: " + ' '.join(f'{x:5.1f}' for x in D[nm]['abs_error_by_d']) + f"   padding {D[nm]['required_padding_frames']}")
    for nm in ('shipped', 'tts'): log(f"{nm:8s} signed before: " + ' '.join(f'{x:+5.1f}' for x in D[nm]['signed_before_onset'][:5]) + '  after: ' + ' '.join(f'{x:+5.1f}' for x in D[nm]['signed_after_offset'][:5]))
    log('TTS lower than shipped (subjects): ' + json.dumps(D['tts_lower_than_shipped']))
    for p in PIPES: v = res['D3'][p]; log(f"{p:12s} missing {v['missing']['mean']:.2f}%  valid trials {v['valid_trials']['mean']:.1f}  response {v['response']['mean']:+.3f} {v['response']['ci']}  SE {v['within_subject_se']['mean']:.3f}")
    log(json.dumps({k: v for k, v in res['D3'].items() if k.startswith(('lowest', 'more', 'response_', 'se_'))}, indent=0)); log('done 1/1')

if __name__ == '__main__': {'cache': cache, 'align': align, 'analyse': analyse}[sys.argv[1]]()
