"""DS1 (revision_prereg.json): task-evoked pupil responses on the six TEST subjects, full recordings at 60 Hz.
  infer    decode every labelled row of each TEST video once (320x240, as in the cache), run TTS (3 frozen seeds) and PuRe (frozen x1 setting).
  analyze  pipelines LABEL / TTS17 / TTS100 / PURE100 (padding, interpolation <= 1 s), task blocks from tasks_subN.csv, outcomes as registered.
Eye state (closed rows) comes from the labels for every pipeline. Writes revision_20261107/downstream/."""
import sys, json, glob, time, math, argparse
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_common as C

D = C.REV / 'downstream'; D.mkdir(exist_ok=True)
CONDS = ['cogL', 'cogH', 'perL', 'perH', 'phyL', 'phyH', 'comL', 'comH']; NOT_TASK = {'pause', 'preTask', 'rating'}

def infer():
    import torch, amodal_train as M, amodal_classical as K
    from multiprocessing import get_context
    nets = []
    for s in range(3):
        n = M.Net(0).cuda(); n.load_state_dict(torch.load(M.OUT / 'runs' / f'tts_s{s}' / 'best.pt', weights_only=True)); n.eval(); nets.append(n)
    sc = json.loads((M.OUT / 'classical_val.json').read_text(encoding='utf8'))['scale_choice']['pure']
    with get_context('spawn').Pool(8) as pool:
        for s in C.TEST:
            f_out = D / f'sub{s}_pred.npz'
            if f_out.exists(): print('skip', s); continue
            F = C.full_labels(s); n = len(F['ts']); vf = glob.glob(str(C.VID / f'eye*_sub{s}.mp4'))[0]; stem = Path(vf).stem
            cap = cv2.VideoCapture(vf); fps = cap.get(cv2.CAP_PROP_FPS); fr = np.round(F['ts'] * fps).astype(int)
            row_of = {}
            for r in range(n): row_of.setdefault(int(fr[r]), []).append(r)
            tts = np.full((3, n), np.nan, np.float32); pure = np.full(n, np.nan, np.float32); t0 = time.time()
            buf, rows_buf = [], []; cur = 0; last = int(fr.max())
            def flush():
                if not buf: return
                x = np.stack(buf); tmp = D / 'tmp_chunk.npy'; np.save(tmp, x)
                with torch.no_grad():
                    for k, net in enumerate(nets):
                        for b in range(0, len(x), 256):
                            xb = torch.from_numpy(((x[b:b + 256].astype(np.float32) / 255 - 0.45) / 0.25)[:, None]).cuda()
                            with torch.autocast('cuda', dtype=torch.bfloat16): o = net(xb)
                            d = 2 * np.exp(o['pupil'][:, 2].float().cpu().numpy())
                            for j, rr in enumerate(rows_buf[b:b + 256]): tts[k, rr] = d[j]
                P, ok = K.to_params(K.detect(tmp, np.arange(len(x)), sc, 'pure', pool)); dp = np.where(ok, 2 * np.exp(P[:, 2]), np.nan)
                for j, rr in enumerate(rows_buf): pure[rr] = dp[j]
                buf.clear(); rows_buf.clear()
            while cur <= last:
                if not cap.grab(): break
                if cur in row_of:
                    ok, im = cap.retrieve()
                    im = cv2.flip(im, 0) if stem.startswith('eye0') else im
                    buf.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA)); rows_buf.append(row_of[cur])
                    if len(buf) >= 8000: flush()
                cur += 1
            flush(); cap.release(); (D / 'tmp_chunk.npy').unlink(missing_ok=True)
            np.savez_compressed(f_out, tts=tts, pure=pure); print('sub', s, 'rows', n, 'decoded', int(np.isfinite(tts[0]).sum()), f'{time.time() - t0:.0f}s', flush=True)

def pipeline(x, missing, pad):
    x = x.astype(float).copy(); miss = missing | ~np.isfinite(x)
    if pad > 0:
        k = np.convolve(miss.astype(float), np.ones(2 * pad + 1), 'same') > 0; removed = k
    else: removed = miss
    x[removed] = np.nan; raw_nan = ~np.isfinite(x)
    i = np.arange(len(x)); ok = np.isfinite(x); y = x.copy()
    if ok.sum() > 2:
        y = np.interp(i, i[ok], x[ok])
        # gaps longer than 60 rows stay missing
        run = np.zeros(len(x), int); c = 0
        for j in range(len(x)): c = c + 1 if raw_nan[j] else 0; run[j] = c
        gl = np.zeros(len(x), int); j = len(x) - 1
        while j >= 0:
            if raw_nan[j]:
                L = run[j]; gl[j - L + 1:j + 1] = L; j -= L
            else: j -= 1
        y[gl > 60] = np.nan
    return y, raw_nan

def analyze():
    res = dict(per_subject={}); episodes = []
    for s in C.TEST:
        F = C.full_labels(s); z = np.load(D / f'sub{s}_pred.npz'); st = F['state']; closed = (st >= 1) & (st <= 4)
        lab = C.diam(F['pupil']); med = float(np.nanmedian(lab[F['clean']]))
        task = pd.read_csv(C.LAB / f'tasks_sub{s}.csv'); v1 = task['Var1'].astype(str).values[:len(st)]; v2 = task['Var2'].astype(str).values[:len(st)]
        series = {'LABEL': pipeline(lab, (st != 0), 6), 'PURE100': pipeline(z['pure'], closed, 6)}
        for k in range(3):
            series[f'TTS17_s{k}'] = pipeline(z['tts'][k], closed, 1); series[f'TTS100_s{k}'] = pipeline(z['tts'][k], closed, 6)
        intask = np.isin(v1, CONDS) & ~np.isin(v2, list(NOT_TASK))
        # task episodes: contiguous rows with the same condition inside the task period
        starts = np.where(intask & ~np.r_[False, intask[:-1] & (v1[1:] == v1[:-1])])[0]
        rec = dict(removed_pct={}, n_episodes=0)
        for nm, (y, rn) in series.items(): rec['removed_pct'][nm] = float(rn[intask].mean() * 100); rec.setdefault('still_missing_pct', {})[nm] = float((~np.isfinite(y[intask])).mean() * 100)
        for a in starts:
            b = a
            while b + 1 < len(st) and intask[b + 1] and v1[b + 1] == v1[a]: b += 1
            if b - a + 1 < 60: continue
            row = dict(subject=s, cond=v1[a], start=int(a), length=int(b - a + 1))
            for nm, (y, _) in series.items():
                base = np.nanmean(y[a:a + 30]) if np.isfinite(y[a:a + 30]).sum() >= 10 else np.nan
                row[nm] = float((np.nanmean(y[a:b + 1]) - base) / med * 100) if np.isfinite(base) and np.isfinite(y[a:b + 1]).sum() >= 30 else np.nan
            episodes.append(row); rec['n_episodes'] += 1
        res['per_subject'][s] = rec
    E = pd.DataFrame(episodes); E.to_csv(D / 'episodes.csv', index=False)
    pipes = ['LABEL', 'PURE100'] + [f'TTS17_s{k}' for k in range(3)] + [f'TTS100_s{k}' for k in range(3)]
    agree = {}
    for p in pipes:
        m = E[['LABEL', p]].dropna(); agree[p] = dict(n=int(len(m)), r=float(np.corrcoef(m['LABEL'], m[p])[0, 1]), mad=float(np.mean(np.abs(m['LABEL'] - m[p]))))
    res['agreement_vs_LABEL'] = agree
    # condition means per subject, load effects, split-half
    load, split = {}, {}
    for p in pipes:
        cm = E.groupby(['subject', 'cond'])[p].mean().unstack()
        load[p] = {t: {int(s): float(cm.loc[s, t + 'H'] - cm.loc[s, t + 'L']) for s in cm.index if np.isfinite(cm.loc[s, t + 'H']) and np.isfinite(cm.loc[s, t + 'L'])} for t in ['cog', 'per', 'phy', 'com']}
        h1, h2 = [], []
        for (s, c), g in E.groupby(['subject', 'cond']):
            g = g.sort_values('start'); v = g[p].values; half = len(v) // 2
            if half >= 1 and np.isfinite(v[:half]).any() and np.isfinite(v[half:]).any(): h1.append(np.nanmean(v[:half])); h2.append(np.nanmean(v[half:]))
        split[p] = dict(n=len(h1), r=float(np.corrcoef(h1, h2)[0, 1]))
    res['load_effect'] = load; res['split_half'] = split
    tts17_removed = {s: np.mean([res['per_subject'][s]['removed_pct'][f'TTS17_s{k}'] for k in range(3)]) for s in C.TEST}
    res['DS1'] = dict(tts17_removes_fewer_than_label_all_subjects=bool(all(tts17_removed[s] < res['per_subject'][s]['removed_pct']['LABEL'] for s in C.TEST)),
                      tts17_r_vs_label_seed_mean=float(np.mean([agree[f'TTS17_s{k}']['r'] for k in range(3)])),
                      load_sign_agreement={t: int(sum(np.sign(np.mean([np.mean(list(load[f'TTS17_s{k}'][t].values())) for k in range(3)])) == np.sign(np.mean(list(load['LABEL'][t].values()))) for _ in [0])) for t in ['cog', 'per', 'phy', 'com']})
    res['DS1']['load_sign_agree_count'] = int(sum(res['DS1']['load_sign_agreement'].values()))
    C.jdump(res, D / 'downstream_results.json')
    print({s: {k: round(v, 2) for k, v in r['removed_pct'].items() if k in ('LABEL', 'PURE100', 'TTS17_s0', 'TTS100_s0')} for s, r in res['per_subject'].items()})
    print('agreement', {p: (round(v['r'], 3), round(v['mad'], 2)) for p, v in agree.items()}); print('split-half', {p: round(v['r'], 3) for p, v in split.items()})
    print('load (subject mean)', {p: {t: round(float(np.mean(list(v.values()))), 2) for t, v in load[p].items()} for p in ['LABEL', 'PURE100', 'TTS17_s0', 'TTS100_s0']}); print('DS1', res['DS1'])

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['infer', 'analyze']); a = ap.parse_args(); {'infer': infer, 'analyze': analyze}[a.stage]()
