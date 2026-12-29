"""R3-A (revision3_plan.md): downstream task analysis of the six TEST recordings with strong amodal baselines (exploratory, post hoc).
  infer    decode every labelled row of each TEST video exactly as rev_downstream.py (DS1) and predict the pupil diameter with
           synthetic occlusion (3 seeds), real-lid paste (3), released EllSeg, EllSeg fine-tuned clean (3) and + TTS (3).
           Reproduction check: TTS seed 0 on subject 3 must match revision_20261107/downstream/sub3_pred.npz.
  analyze  pipelines (same cleaning at 17 / 100 ms; validation-derived padding), outcomes as in the plan -> revision3_20261108/downstream/.
Writes nothing outside revision3_20261108/downstream."""
import sys, json, glob, time, math, argparse
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_common as C

D3 = C.OUT / 'revision3_20261108' / 'downstream'; D3.mkdir(parents=True, exist_ok=True); D1 = C.REV / 'downstream'
# Amendment 1 (plan): GPU shared with other users' jobs -> paste dropped, EllSeg fine-tuned arms seed 0 only, rows limited to task blocks +-60 rows
UNETS = [f'synth_s{s}' for s in range(3)]
ELLS = ['ellseg_zs', 'ellseg_clean_s0', 'ellseg_tts_s0']
MARGIN = 60

def needed_rows(s, n):
    intask, v1, B = blocks(s, n); need = np.zeros(n, bool)
    for a, b, _ in B: need[max(0, a - MARGIN):min(n, b + MARGIN + 1)] = True
    return need

def load_models():
    import torch, amodal_train as M, amodal_train2 as M2
    nets = {}
    for nm in UNETS + ['tts_s0']:
        n = M.Net(0).cuda(); n.load_state_dict(torch.load(M.OUT / 'runs' / nm / 'best.pt', weights_only=True)); n.eval(); nets[nm] = ('unet', n)
    for nm in ELLS:
        n = M2.EllSegNet().cuda()
        if nm != 'ellseg_zs': n.load_state_dict(torch.load(M.OUT / 'runs' / nm / 'best.pt', weights_only=True))
        n.eval(); nets[nm] = ('ellseg', n)
    return nets

def run_chunk(nets, x, out, rows, check_only=False):
    import torch, amodal_train2 as M2
    with torch.no_grad():
        for nm, (kd, net) in nets.items():
            if check_only and nm != 'tts_s0': continue
            if not check_only and nm == 'tts_s0': continue
            bs = 16 if kd == 'ellseg' else 128; d = np.full(len(x), np.nan, np.float32)
            for b in range(0, len(x), bs):
                xb = torch.from_numpy(((x[b:b + bs].astype(np.float32) / 255 - 0.45) / 0.25)[:, None]).cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16): o = net(xb)
                if kd == 'ellseg': P = M2.ellseg_readout(o.float()); d[b:b + bs] = 2 * np.exp(P[:, 2])          # NaN where no pupil found
                else: d[b:b + bs] = 2 * np.exp(o['pupil'][:, 2].float().cpu().numpy())
            for j, rr in enumerate(rows): out[nm][rr] = d[j]

def infer(limit=0):
    nets = load_models(); subs = C.TEST
    for s in subs:
        f_out = D3 / f'sub{s}_pred3.npz'
        if f_out.exists() and not limit: print('skip', s); continue
        F = C.full_labels(s); n = len(F['ts']); vf = glob.glob(str(C.VID / f'eye*_sub{s}.mp4'))[0]; stem = Path(vf).stem
        cap = cv2.VideoCapture(vf); fps = cap.get(cv2.CAP_PROP_FPS); fr = np.round(F['ts'] * fps).astype(int)
        row_of = {}; need = needed_rows(s, n)
        for r in range(n):
            if need[r]: row_of.setdefault(int(fr[r]), []).append(r)
        last = max(row_of) if row_of else 0
        out = {nm: np.full(n, np.nan, np.float32) for nm in list(nets)}; t0 = time.time(); buf, rows_buf = [], []; cur = 0; done = 0
        check = s == 3
        def flush():
            nonlocal done
            if not buf: return
            x = np.stack(buf); rows = list(rows_buf)
            run_chunk(nets, x, out, rows)
            if check: run_chunk(nets, x, out, rows, check_only=True)
            done += len(x); buf.clear(); rows_buf.clear(); print('sub', s, 'frames', done, f'{time.time() - t0:.0f}s', flush=True)
        while cur <= last:
            if not cap.grab(): break
            if cur in row_of:
                ok, im = cap.retrieve()
                im = cv2.flip(im, 0) if stem.startswith('eye0') else im
                buf.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA)); rows_buf.append(row_of[cur])
                if len(buf) >= 4000: flush()
                if limit and done + len(buf) >= limit: break
            cur += 1
        flush(); cap.release()
        if limit: print('timing only', s, done, f'{time.time() - t0:.1f}s'); return
        if check:
            old = np.load(D1 / 'sub3_pred.npz')['tts'][0]; k = np.isfinite(old) & np.isfinite(out['tts_s0'])
            diff = float(np.nanmax(np.abs(np.log(out['tts_s0'][k]) - np.log(old[k])))); print('reproduction max |dlog d|', diff, 'n', int(k.sum()))
            (D3 / 'reproduction_check.json').write_text(json.dumps(dict(subject=3, model='tts_s0', max_abs_dlog_diam=diff, n=int(k.sum()), ok=bool(diff < 1e-3)), indent=1), encoding='utf8')
            if diff >= 1e-3: raise SystemExit('reproduction check failed')
        np.savez_compressed(f_out, need=need, **{k: v for k, v in out.items() if k != 'tts_s0'}); print('saved', s, f'{time.time() - t0:.0f}s', flush=True)

# ------------------------------------------------------------------ analysis
def blocks(s, n_rows):
    import rev_downstream as RD
    task = pd.read_csv(C.LAB / f'tasks_sub{s}.csv'); v1 = task['Var1'].astype(str).values[:n_rows]; v2 = task['Var2'].astype(str).values[:n_rows]
    intask = np.isin(v1, RD.CONDS) & ~np.isin(v2, list(RD.NOT_TASK))
    starts = np.where(intask & ~np.r_[False, intask[:-1] & (v1[1:] == v1[:-1])])[0]; B = []
    for a in starts:
        b = a
        while b + 1 < n_rows and intask[b + 1] and v1[b + 1] == v1[a]: b += 1
        if b - a + 1 >= 60: B.append((int(a), int(b), v1[a]))
    return intask, v1, B

def series_for(s):
    import rev_downstream as RD
    F = C.full_labels(s); st = F['state']; closed = (st >= 1) & (st <= 4); lab = C.diam(F['pupil'])
    z1 = np.load(D1 / f'sub{s}_pred.npz'); z3 = np.load(D3 / f'sub{s}_pred3.npz'); need = z3['need']
    def msk(x):   # every estimator, including the existing ones, restricted to the same rows (task blocks +-60 rows)
        x = np.asarray(x, float).copy(); x[~need] = np.nan; return x
    est = {'pure': [msk(z1['pure'])], 'tts': [msk(z1['tts'][k]) for k in range(3)], 'synth': [z3[f'synth_s{k}'] for k in range(3)],
           'ellseg_zs': [z3['ellseg_zs']], 'ellseg_clean': [z3['ellseg_clean_s0']], 'ellseg_tts': [z3['ellseg_tts_s0']]}
    VALPAD = dict(tts=1, synth=1, ellseg_zs=1, ellseg_tts=2, ellseg_clean=3, pure=4)
    S = {'LABEL': [RD.pipeline(msk(lab), (st != 0), 6)]}
    for a, xs in est.items():
        S[f'{a}|17ms'] = [RD.pipeline(x, closed, 1) for x in xs]; S[f'{a}|100ms'] = [RD.pipeline(x, closed, 6) for x in xs]
        if VALPAD[a] is not None and VALPAD[a] not in (1, 6): S[f'{a}|val{VALPAD[a]}'] = [RD.pipeline(x, closed, VALPAD[a]) for x in xs]
    S['pure|150ms'] = [RD.pipeline(est['pure'][0], closed, 9)]
    med = float(np.nanmedian(lab[F['clean']])); return S, med, len(st)

def rm_loa(d, subj):
    """Bland & Altman (2007) limits for repeated measures with a varying true value: one-way random effects on the differences."""
    d = np.asarray(d, float); subj = np.asarray(subj); us = np.unique(subj); k = len(us); n = len(d)
    mi = np.array([d[subj == u].mean() for u in us]); ni = np.array([(subj == u).sum() for u in us]); m = d.mean()
    ssw = sum(((d[subj == u] - d[subj == u].mean()) ** 2).sum() for u in us); msw = ssw / (n - k)
    msb = (ni * (mi - m) ** 2).sum() / (k - 1); n0 = (n ** 2 - (ni ** 2).sum()) / ((k - 1) * n)
    sb2 = max((msb - msw) / n0, 0.0); sd = math.sqrt(sb2 + msw); return float(m), float(m - 1.96 * sd), float(m + 1.96 * sd), float(math.sqrt(sb2)), float(math.sqrt(msw))

def analyze():
    from scipy import stats
    rng = np.random.default_rng(2026); rows = []; removed = {}; removed_hl = {}
    for s in C.TEST:
        S, med, n = series_for(s); intask, v1, B = blocks(s, n)
        for nm, lst in S.items():
            removed.setdefault(nm, {})[s] = float(np.mean([rn[intask].mean() * 100 for _, rn in lst]))
            hl = {}
            for t in ['cog', 'per', 'phy', 'com']:
                h = intask & (v1 == t + 'H'); l = intask & (v1 == t + 'L')
                if h.sum() and l.sum(): hl[t] = float(np.mean([rn[h].mean() * 100 - rn[l].mean() * 100 for _, rn in lst]))
            removed_hl.setdefault(nm, {})[s] = hl
        for (a, b, cond) in B:
            row = dict(subject=s, cond=cond, start=a)
            for nm, lst in S.items():
                vals = []
                for y, _ in lst:
                    base = np.nanmean(y[a:a + 30]) if np.isfinite(y[a:a + 30]).sum() >= 10 else np.nan
                    vals.append(float((np.nanmean(y[a:b + 1]) - base) / med * 100) if np.isfinite(base) and np.isfinite(y[a:b + 1]).sum() >= 30 else np.nan)
                row[nm] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            rows.append(row)
    E = pd.DataFrame(rows); E.to_csv(D3 / 'blocks.csv', index=False)
    pipes = [c for c in E.columns if c not in ('subject', 'cond', 'start')]
    res = dict(n_blocks=int(len(E)), pipelines={})
    for p in pipes:
        m = E[['subject', 'cond', 'LABEL', p]].dropna(); d = (m[p] - m['LABEL']).values; sj = m['subject'].values
        r_raw = float(np.corrcoef(m['LABEL'], m[p])[0, 1])
        g = m.groupby(['subject', 'cond']); wl = m['LABEL'] - g['LABEL'].transform('mean'); wp = m[p] - g[p].transform('mean'); r_w = float(np.corrcoef(wl, wp)[0, 1])
        lo_n, hi_n = float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1)); bias, lo, hi, sb, sw = rm_loa(d, sj)
        boot = []
        us = np.unique(sj)
        for _ in range(2000):
            pick = rng.choice(us, len(us), replace=True); dd = np.concatenate([d[sj == u] for u in pick]); ss = np.concatenate([np.full((sj == u).sum(), i) for i, u in enumerate(pick)])
            _, l2, h2, _, _ = rm_loa(dd, ss); boot.append((l2, h2))
        boot = np.array(boot)
        cm = E.groupby(['subject', 'cond'])[p].mean().unstack(); cl = E.groupby(['subject', 'cond'])['LABEL'].mean().unstack(); led = {}
        for t in ['cog', 'per', 'phy', 'com']:
            for s in cm.index:
                try:
                    e1 = cm.loc[s, t + 'H'] - cm.loc[s, t + 'L']; e0 = cl.loc[s, t + 'H'] - cl.loc[s, t + 'L']
                    if np.isfinite(e1) and np.isfinite(e0): led[f'{s}_{t}'] = float(e1 - e0)
                except KeyError: pass
        h1, h2 = [], []
        for (s, c), gg in E.groupby(['subject', 'cond']):
            v = gg.sort_values('start')[p].values; half = len(v) // 2
            if half >= 1 and np.isfinite(v[:half]).any() and np.isfinite(v[half:]).any(): h1.append(np.nanmean(v[:half])); h2.append(np.nanmean(v[half:]))
        res['pipelines'][p] = dict(n=int(len(m)), removed_pct_mean=float(np.mean(list(removed[p].values()))), removed_pct=removed[p], removed_high_minus_low=removed_hl[p],
            bias=bias, loa_naive=[lo_n, hi_n], loa_rm=[lo, hi], loa_rm_width=hi - lo, loa_rm_boot95=[np.percentile(boot[:, 0], [2.5, 97.5]).tolist(), np.percentile(boot[:, 1], [2.5, 97.5]).tolist()],
            sd_between=sb, sd_within=sw, r_raw=r_raw, r_within=r_w, load_effect_diff=dict(values=led, min=float(min(led.values())) if led else None, max=float(max(led.values())) if led else None,
            mean_abs=float(np.mean(np.abs(list(led.values())))) if led else None), split_half=dict(n=len(h1), r=float(np.corrcoef(h1, h2)[0, 1])))
    old = pd.read_csv(D1 / 'episodes.csv'); mg = old.merge(E, on=['subject', 'start'], how='inner')
    res['consistency_with_DS1'] = dict(n=int(len(mg)), max_abs_diff_tts17=float(np.nanmax(np.abs(mg[['TTS17_s0', 'TTS17_s1', 'TTS17_s2']].mean(1) - mg['tts|17ms']))),
                                       max_abs_diff_label=float(np.nanmax(np.abs(mg['LABEL_x'] - mg['LABEL_y']))))
    tw = res['pipelines']['tts|17ms']['loa_rm_width']
    amod = ['synth|17ms', 'ellseg_zs|17ms', 'ellseg_clean|17ms', 'ellseg_tts|17ms']
    res['decision'] = dict(rule='every amodal estimator at 17 ms within 10% of the TTS repeated-measures LoA width -> retention benefit shared; no TTS-specific claim',
                           tts_width=tw, widths={p: res['pipelines'][p]['loa_rm_width'] for p in amod}, within_10pct={p: bool(res['pipelines'][p]['loa_rm_width'] <= 1.1 * tw) for p in amod})
    res['decision']['shared'] = bool(all(res['decision']['within_10pct'].values()))
    C.jdump(res, D3 / 'downstream3.json')
    for p in pipes:
        v = res['pipelines'][p]
        print(f"{p:22s} removed {v['removed_pct_mean']:5.1f}  bias {v['bias']:+.2f}  LoA_rm {v['loa_rm'][0]:+.1f}..{v['loa_rm'][1]:+.1f} (naive {v['loa_naive'][0]:+.1f}..{v['loa_naive'][1]:+.1f})  r_w {v['r_within']:.3f}  load diff {v['load_effect_diff']['min']:+.1f}..{v['load_effect_diff']['max']:+.1f} |{v['load_effect_diff']['mean_abs']:.2f}|  split {v['split_half']['r']:.3f}")
    print('decision', res['decision'])

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['infer', 'analyze']); ap.add_argument('--limit', type=int, default=0); a = ap.parse_args()
    infer(a.limit) if a.stage == 'infer' else analyze()
