"""Blink analysis, revision additions (TEST, saved per-frame predictions of the one-shot blink evaluation; no new inference):
per-subject blink-locked traces (for subject-level intervals in Fig. 6), the padding rule written as a formula, the aggregation order
of the d = 1-3 summary, and the recovered-sample accounting. Writes revision_20261107/blink_rev.json."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C

BC = C.ROOT / 'data/cache/amodal_blink'; PD = C.OUT / 'blink/test/preds'; KMAX = 12
SHOW = ['label', 'pure', 'cond', 'ellseg_zeroshot', 'tts', 'synth', 'ellseg_tts']

def main():
    mz = np.load(BC / 'test_meta.npz'); m = {k: mz[k] for k in mz.files}; E = np.load(BC / 'test_episodes.npy')
    P = {p.stem: np.load(p) for p in PD.glob('*.npy')}
    P['label'] = np.stack([M.to_param(l) if np.isfinite(l).all() else np.full(5, np.nan, np.float32) for l in m['label']])
    lab_r = np.sqrt(m['label'][:, 2] * m['label'][:, 3]); refall = np.where(m['episode'] >= 0, m['ref_r'], np.where(m['clean'], lab_r, np.nan))
    key = {(int(s), int(r)): i for i, (s, r) in enumerate(zip(m['subject'], m['row']))}
    def traces(X):
        e = (np.exp(X[:, 2]) / refall - 1) * 100; out = {}
        for ph, sign, col in [('closing', -1, 3), ('opening', 1, 4)]:
            per = {}
            for s in np.unique(E[:, 0]):
                rows = []
                for ep in E[E[:, 0] == s]:
                    v = []
                    for k in range(1, KMAX + 1):
                        kk = (int(s), int(ep[col]) + sign * k); v.append(e[key[kk]] if kk in key and m['state'][key[kk]] in (0, 5) else np.nan)
                    rows.append(v)
                per[int(s)] = np.nanmedian(np.array(rows, float), axis=0)
            out[ph] = per
        return out
    res = {}
    for a in SHOW:
        ks = [a] if a in P else [k for k in sorted(P) if k.rsplit('_s', 1)[0] == a]
        T = [traces(P[k]) for k in ks]; res[a] = {}
        for ph in ['closing', 'opening']:
            subs = sorted(T[0][ph]); arr = np.array([np.mean([t[ph][s] for t in T], axis=0) for s in subs])   # subjects x KMAX (seed mean)
            n = len(subs); mu = arr.mean(0); sd = arr.std(0, ddof=1); from scipy import stats; q = stats.t.ppf(0.975, n - 1)
            res[a][ph] = dict(mean=mu.tolist(), ci_lo=(mu - q * sd / np.sqrt(n)).tolist(), ci_hi=(mu + q * sd / np.sqrt(n)).tolist(), per_subject={int(s): arr[i].tolist() for i, s in enumerate(subs)})
    B = json.loads((C.OUT / 'blink/test_results.json').read_text(encoding='utf8'))
    T = B['totals']; rec = B['recovered']['fixed100ms_vs_tts']
    whole_ms = {s: sum(t['dist_hist'][d] for d in range(2, 7)) / t['episodes'] * 1000 / 60 for s, t in T.items()}
    out = dict(traces=res, padding_rule='p_req = min{p in 0..10 : subject-mean of per-subject median |error| at distance d <= 5% for every d with p < d <= 10 (curves need >= 3 subjects)}; frames with d <= p are discarded',
               d1_3_rule='per subject: median over all scored rows with 1 <= d <= 3 pooled (not the mean of the three per-d medians); then mean over subjects; seed mean for trained arms',
               recovered=dict(registered_inside_episode_pct=rec['mean_pct'], registered_ms_per_episode=rec['ms_per_episode_mean'],
                              whole_recording_two_sided_pct=rec['descriptive_whole_recording_mean_pct'], whole_recording_ms_per_episode=float(np.mean(list(whole_ms.values()))),
                              denominator='non-closed rows (states 0 and 5) of the whole recording', rule='rows with 1 < d <= 6 (17 ms padding kept, 100 ms padding removed), on both sides of each closed run'))
    C.jdump(out, C.REV / 'blink_rev.json')
    for a in ['tts', 'label', 'pure', 'cond']: print(a, 'opening k=1..3', [round(x, 1) for x in res[a]['opening']['mean'][:3]], 'CI k=1', [round(res[a]['opening']['ci_lo'][0], 1), round(res[a]['opening']['ci_hi'][0], 1)])
    print(out['recovered'])

if __name__ == '__main__':
    main()
