"""Direction One: downstream blink-trace analysis (protocol research/amodal_occlusion_20261104/blink_prereg.json). Frozen models only.
Usage: amodal_blink_eval.py val|test     (test needs final_freeze.json + blink_prereg.json; refuses to overwrite blink/test_results.json)
Inputs: data/cache/amodal_blink/{split}_* (amodal_blink_prepare.py), main cache data/cache/amodal_ire (silent-bias rows), label files.
Per-method predictions are cached in research/.../blink/{split}/preds*/ (resumable; deterministic inference).
Outputs: blink/{split}_results.json (+ {split}_report.json with D1/D2 on TEST) and blink/{split}_traces.png
"""
import sys, json, glob, time, math
from pathlib import Path
import numpy as np, cv2
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ROOT = HERE.parent; OUT = ROOT / 'research/amodal_occlusion_20261104'; BC = ROOT / 'data/cache/amodal_blink'
ARMS = ['modal', 'cond', 'synth', 'tts', 'tts_only', 'ellseg_clean', 'ellseg_tts']; DMAX, TAU = 10, 5.0
SHOW = ['label', 'pure', 'modal', 'cond', 'synth', 'ellseg_zeroshot', 'ellseg_clean', 'ellseg_tts', 'tts', 'tts_only']

def predictions(split, img_path, idx, tag, pool):
    """returns {method_or_run: pupil params (len(idx) x 5, 640 frame)} with caching"""
    import torch, amodal_train as M, amodal_train2 as M2, amodal_classical as AC
    class DS(torch.utils.data.Dataset):
        def __init__(self): self.ims = np.load(img_path, mmap_mode='r')
        def __len__(self): return len(self.ims)
        def __getitem__(self, i): return dict(x=torch.from_numpy(((np.array(self.ims[i]).astype(np.float32) / 255 - 0.45) / 0.25)[None]))
    pd = OUT / 'blink' / split / tag; pd.mkdir(parents=True, exist_ok=True); ds = DS(); F = json.loads((OUT / 'final_freeze.json').read_text(encoding='utf8')); P = {}
    runs = [r for r in F['runs'] if r.rsplit('_s', 1)[0] in ARMS]
    for name in ['pure', 'ellseg_zeroshot'] + runs:
        p = pd / f'{name}.npy'
        if not p.exists():
            t0 = time.time()
            if name == 'pure': X, _ = AC.to_params(AC.detect(img_path, idx, 1, 'pure', pool))
            else:
                if name == 'ellseg_zeroshot': net, kind = M2.EllSegNet().cuda(), 'ellseg'
                else:
                    arm = json.loads((M.OUT / 'runs' / name / 'complete.json').read_text(encoding='utf8'))['arm']; kind = 'ellseg' if arm.startswith('ellseg') else 'unet'
                    net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / name / 'best.pt', weights_only=True))
                X = M2.predict2(net, ds, idx, kind)['pupil']; del net; torch.cuda.empty_cache()
            np.save(p, X.astype(np.float32)); print(tag, name, f'{time.time() - t0:.0f}s', flush=True)
        P[name] = np.load(p)
    return P

def group(P, fn):
    """apply fn to every method; trained arms -> list over seeds"""
    out = {}
    for a in SHOW:
        if a in P: out[a] = [fn(P[a])]
        else: out[a] = [fn(P[k]) for k in sorted(P) if k.rsplit('_s', 1)[0] == a]
    return out

def main(split):
    import amodal_train as M, amodal_eval_deep as DE
    from amodal_prepare import SPLIT
    if split == 'test':
        for f in ['final_freeze.json', 'blink_prereg.json']: assert (OUT / f).exists(), f
        assert not (OUT / 'blink/test_results.json').exists(), 'TEST downstream analysis already run once'
    mz = np.load(BC / f'{split}_meta.npz'); m = {k: mz[k] for k in mz.files}; E = np.load(BC / f'{split}_episodes.npy'); n = len(m['row'])
    lab_p = np.stack([M.to_param(l) if np.isfinite(l).all() else np.full(5, np.nan, np.float32) for l in m['label']])
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(16) as pool:
        P = predictions(split, BC / f'{split}_images.npy', np.arange(n), 'preds', pool); P['label'] = lab_p
        # silent-bias rows from the main cache: state5/touch rows whose non-clean run has no closed row
        ds = M.Frames(split, False); sub = ds.m['subject']; row = ds.m['row']; silent = np.zeros(len(row), bool); totals = {}
        for s in SPLIT[split]:
            st, clean, _ = DE.labels(int(s)); closed = (st >= 1) & (st <= 4); runid = np.cumsum(clean); has_closed = np.zeros(runid.max() + 2, bool)
            has_closed[runid[closed]] = True; k = np.where(sub == s)[0]
            silent[k] = ~has_closed[runid[row[k]]] & np.isin(ds.cat[k], [2, 3]) & np.isfinite(ds.m['amodal_target'][k]).all(1)
            occ_rows = (((st == 0) & ~clean) | (st == 5)) & ~has_closed[runid] & ~closed
            totals[int(s)] = dict(rows=int(len(st)), nonclosed=int((~closed).sum()), closed=int(closed.sum()), silent_occluded_rows=int(occ_rows.sum()),
                                  dist_closed=None, episodes=int((E[:, 0] == s).sum()))
            ci = np.where(closed)[0]; pos = np.arange(len(st)); j = np.clip(np.searchsorted(ci, pos), 1, len(ci) - 1) if len(ci) > 1 else None
            dist = np.minimum(np.abs(pos - ci[j - 1]), np.abs(ci[j] - pos)) if j is not None else np.full(len(st), 10 ** 6)
            totals[int(s)]['dist_hist'] = np.bincount(np.minimum(dist[~closed], 11), minlength=12)[:12].tolist()   # non-closed rows by distance to nearest closed row (11 = >10)
        sidx = np.where(silent)[0]; PS = predictions(split, M.DATA / f'{split}_images.npy', sidx, 'preds_silent', pool)
    PS['label'] = np.stack([M.to_param(M.fit5(ds.m['landmarks'][j][20:28])) for j in sidx])
    tgt = np.stack([M.to_param(t) for t in ds.m['amodal_target'][sidx]]); ssub = sub[sidx]

    scored = (m['episode'] >= 0) & (m['d'] >= 1) & (m['d'] <= DMAX) & np.isin(m['state'], [0, 5]) & np.isfinite(m['ref_r'])
    def curve(X):   # per subject per d median |err| (%)
        e = np.abs(np.exp(X[:, 2]) / m['ref_r'] - 1) * 100; out = {}
        for s in np.unique(m['subject']):
            for d in range(1, DMAX + 1):
                k = scored & (m['subject'] == s) & (m['d'] == d) & np.isfinite(e)
                if k.sum() >= 10: out.setdefault(int(s), {})[d] = float(np.median(e[k]))
            k = scored & (m['subject'] == s) & (m['d'] <= 3) & np.isfinite(e)
            if k.sum() >= 10: out.setdefault(int(s), {})['d1-3'] = float(np.median(e[k]))
        return out
    C = group(P, curve)
    def seedmean(a, key):   # {subject: seed-mean value}
        subs = set.intersection(*[set(s for s, v in c.items() if key in v) for c in C[a]]); return {s: float(np.mean([c[s][key] for c in C[a]])) for s in subs}
    curves = {a: {d: (dict(macro=float(np.mean(list(seedmean(a, d).values()))), n_subjects=len(seedmean(a, d))) if seedmean(a, d) else None) for d in list(range(1, DMAX + 1)) + ['d1-3']} for a in SHOW}
    def preq(a):
        for p in range(0, DMAX + 1):
            ok = [curves[a][d]['macro'] <= TAU for d in range(p + 1, DMAX + 1) if curves[a][d] and curves[a][d]['n_subjects'] >= 3]
            if all(ok): return p
        return DMAX + 1
    pr = {a: preq(a) for a in SHOW}
    def recovered(p_hi, p_lo):
        # pre-registered: non-closed rows INSIDE qualifying episodes with p_lo < d <= p_hi; % of all non-closed rows of the recording; ms per episode
        ins = (m['episode'] >= 0) & np.isin(m['state'], [0, 5]) & (m['d'] > p_lo) & (m['d'] <= p_hi)
        rows = {s: int((ins & (m['subject'] == s)).sum()) for s in totals}
        # descriptive: every non-closed row of the recording at that distance from ANY closed row (incl. clean rows beside the episode)
        whole = {s: sum(t['dist_hist'][d] for d in range(p_lo + 1, min(p_hi, 10) + 1)) / t['nonclosed'] * 100 for s, t in totals.items()}
        return dict(per_subject_pct={s: rows[s] / totals[s]['nonclosed'] * 100 for s in rows}, mean_pct=float(np.mean([rows[s] / totals[s]['nonclosed'] * 100 for s in rows])),
                    ms_per_episode_mean=float(np.mean([rows[s] / max(1, totals[s]['episodes']) / 60 * 1000 for s in rows])),
                    descriptive_whole_recording_mean_pct=float(np.mean(list(whole.values()))))
    rec = dict(pure_vs_tts=recovered(pr['pure'], pr['tts']), fixed100ms_vs_tts=recovered(6, pr['tts']), label_vs_tts=recovered(pr['label'], pr['tts']))
    scat = ds.cat[sidx]
    def sbias_mask(mask):
        def f(X):
            de = (np.exp(X[:, 2] - tgt[:, 2]) - 1) * 100
            return {int(s): dict(n=int((mask & (ssub == s)).sum()), bias=float(np.median(de[mask & (ssub == s)])), absdiam=float(np.median(np.abs(de[mask & (ssub == s)])))) for s in np.unique(ssub) if (mask & (ssub == s)).sum() >= 10}
        return f
    def summ(SB): return dict(bias_macro={a: (float(np.mean([np.mean([v['bias'] for v in r.values()]) for r in SB[a]])) if SB[a][0] else None) for a in SHOW},
                              absdiam_macro={a: (float(np.mean([np.mean([v['absdiam'] for v in r.values()]) for r in SB[a]])) if SB[a][0] else None) for a in SHOW},
                              n_rows=int(sum(v['n'] for v in SB['tts'][0].values())), n_subjects=len(SB['tts'][0]))
    silent_res = dict(pct_of_recording={s: t['silent_occluded_rows'] / t['rows'] * 100 for s, t in totals.items()}, all=summ(group(PS, sbias_mask(np.ones(len(sidx), bool)))),
                      descriptive_state5_only=summ(group(PS, sbias_mask(scat == 3))), descriptive_touch_only=summ(group(PS, sbias_mask(scat == 2))))
    # blink-locked traces: signed error vs reference (inside episode: interpolated; outside: own clean label), aligned to first / last closed row
    key = {(int(s), int(r)): i for i, (s, r) in enumerate(zip(m['subject'], m['row']))}; KMAX = 12
    lab_r = np.sqrt(m['label'][:, 2] * m['label'][:, 3]); refall = np.where(m['episode'] >= 0, m['ref_r'], np.where(m['clean'], lab_r, np.nan))
    def traces(X):
        e = (np.exp(X[:, 2]) / refall - 1) * 100; out = {}
        for ph, sign, col in [('closing', -1, 3), ('opening', 1, 4)]:
            per = {}
            for s in np.unique(E[:, 0]):
                rows = []
                for ep in E[E[:, 0] == s]:
                    v = [e[key[(int(s), int(ep[col]) + sign * k)]] if (int(s), int(ep[col]) + sign * k) in key and m['state'][key[(int(s), int(ep[col]) + sign * k)]] in (0, 5) else np.nan for k in range(1, KMAX + 1)]
                    rows.append(v)
                per[int(s)] = np.nanmedian(np.array(rows, float), axis=0).tolist()
            out[ph] = np.nanmean(np.array(list(per.values())), axis=0).tolist()
        return out
    TR = {a: {ph: np.mean([t[ph] for t in ts], axis=0).tolist() for ph in ['closing', 'opening']} for a, ts in group(P, traces).items()}
    res = dict(split=split, written=time.strftime('%Y-%m-%d %H:%M:%S'), n_rows=int(n), n_episodes=int(len(E)), n_scored=int(scored.sum()), tau=TAU,
               curves=curves, required_padding_rows=pr, required_padding_ms={a: (v * 1000 / 60 if v <= DMAX else None) for a, v in pr.items()},
               recovered=rec, silent_occlusion=silent_res, traces=TR, totals=totals)
    (OUT / 'blink' / f'{split}_results.json').write_text(json.dumps(res, indent=1), encoding='utf8')
    print('frames', n, 'episodes', len(E), 'scored', int(scored.sum()))
    print('| method | ' + ' | '.join(f'd{d}' for d in range(1, DMAX + 1)) + ' | p_req |')
    for a in SHOW: print(f'| {a} | ' + ' | '.join(f"{curves[a][d]['macro']:.1f}" if curves[a][d] else '-' for d in range(1, DMAX + 1)) + f' | {pr[a]} |')
    print('recovered (pct, ms/episode, whole-recording pct)', json.dumps({k: (round(v['mean_pct'], 2), round(v['ms_per_episode_mean'], 1), round(v['descriptive_whole_recording_mean_pct'], 2)) for k, v in rec.items()}))
    print('silent occlusion % of recording', {s: round(v, 2) for s, v in silent_res['pct_of_recording'].items()})
    for part in ['all', 'descriptive_state5_only', 'descriptive_touch_only']:
        S = silent_res[part]; print('silent', part, 'rows', S['n_rows'], 'subjects', S['n_subjects'], 'bias', {a: (round(v, 1) if v is not None else None) for a, v in S['bias_macro'].items()}, '|diam|', {a: (round(v, 1) if v is not None else None) for a, v in S['absdiam_macro'].items()})
    plot(TR, OUT / 'blink' / f'{split}_traces.png')
    if split == 'test':
        def rule(a, b):
            A, B = seedmean(a, 'd1-3'), seedmean(b, 'd1-3'); com = sorted(set(A) & set(B)); nl = sum(A[s] < B[s] for s in com); ma, mb = np.mean([A[s] for s in com]), np.mean([B[s] for s in com])
            return dict(pass_=bool(ma < mb and nl >= int(np.ceil(2 * len(com) / 3))), tts=float(ma), other=float(mb), subjects_lower=f'{nl}/{len(com)}')
        rep = dict(D1=dict(pass_=bool(pr['tts'] < pr['pure'] and pr['tts'] < pr['label']), p_req=pr), D2_vs_pure=rule('tts', 'pure'), D2_vs_label=rule('tts', 'label'))
        rep['D2'] = dict(pass_=bool(rep['D2_vs_pure']['pass_'] and rep['D2_vs_label']['pass_']))
        (OUT / 'blink/test_report.json').write_text(json.dumps(rep, indent=1), encoding='utf8'); print(json.dumps(rep, indent=1))

def plot(TR, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True); ms = np.arange(1, 13) * 1000 / 60
    style = {'label': ('official label', '#888888', '--'), 'pure': ('PuRe', '#d62728', '-'), 'cond': ('CondSeg-style', '#9467bd', '-'), 'ellseg_zeroshot': ('EllSeg-all', '#ff7f0e', '-'), 'tts': ('TTS (ours)', '#1f77b4', '-')}
    for j, ph in enumerate(['closing', 'opening']):
        for a, (lab, c, ls) in style.items():
            x = -ms[::-1] if ph == 'closing' else ms; y = TR[a][ph][::-1] if ph == 'closing' else TR[a][ph]; ax[j].plot(x, y, ls, color=c, label=lab, lw=1.8)
        ax[j].axhline(0, color='k', lw=0.6); ax[j].axhspan(-TAU, TAU, color='#cccccc', alpha=0.35, lw=0)
        ax[j].set_xlabel('ms before first closed frame' if ph == 'closing' else 'ms after last closed frame'); ax[j].set_title('eyelid closing' if ph == 'closing' else 'eyelid opening')
    ax[0].set_ylabel('diameter error vs. reference (%)'); ax[1].legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)

if __name__ == '__main__':
    main(sys.argv[1])
