"""Direction One: TEST risk-coverage of the predicted uncertainty (descriptive; reads the SAVED one-shot TEST predictions
test/<run>_pred.npz written by amodal_test_eval.py; no inference, no re-evaluation, nothing tuned).
Occluded frames = touch + state5 TEST frames with a temporal-transfer reference. For each tts / tts_only / tts_couple seed:
frames are retained in order of increasing predicted log-scale (center: unc[:,0] for C5; diameter: unc[:,1] for |diam|);
curves vs coverage, with oracle (sorted by true error) and random (= full-set value) bounds; Spearman(uncertainty, error);
the VAL statistic (reject the 20% most uncertain) on the same frames. Output: research/.../uncertainty_test.json
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
COV = np.round(np.arange(0.1, 1.0001, 0.05), 2)

def curve(score, err, metric):
    o = np.argsort(score, kind='stable'); out = []
    for c in COV:
        k = o[:max(1, int(round(c * len(o))))]; out.append(float(np.mean(err[k] <= 5) * 100) if metric == 'C5' else float(np.median(err[k]) * 100))
    return out

def main():
    ds = M.Frames('test', False); tg_all = ds.m['amodal_target']; res = dict(coverage=COV.tolist(), runs={})
    for arm in ['tts', 'tts_only', 'tts_couple']:
        for s in range(3):
            d = np.load(M.OUT / 'test' / f'{arm}_s{s}_pred.npz'); idx = d['idx']; cat = ds.cat[idx]
            ok = np.isin(cat, [2, 3]) & np.isfinite(tg_all[idx]).all(1); i = idx[ok]
            tgt = np.stack([M.to_param(t) for t in tg_all[i]]); P = d['pupil'][ok]; U = d['unc'][ok]
            ec = np.linalg.norm(P[:, :2] - tgt[:, :2], axis=1); ed = np.abs(np.exp(P[:, 2] - tgt[:, 2]) - 1)
            q = np.quantile(U[:, 0], 0.8); lo, hi = U[:, 0] < q, U[:, 0] >= q; s5 = ds.cat[i] == 3
            res['runs'][f'{arm}_s{s}'] = dict(n=int(ok.sum()), n_state5=int(s5.sum()),
                C5=dict(unc=curve(U[:, 0], ec, 'C5'), oracle=curve(ec, ec, 'C5'), random=float(np.mean(ec <= 5) * 100), spearman=float(spearmanr(U[:, 0], ec).correlation)),
                absdiam=dict(unc=curve(U[:, 1], ed, 'D'), oracle=curve(ed, ed, 'D'), random=float(np.median(ed) * 100), spearman=float(spearmanr(U[:, 1], ed).correlation)),
                reject20=dict(C5_low80=float(np.mean(ec[lo] <= 5) * 100), C5_top20=float(np.mean(ec[hi] <= 5) * 100), state5_share_top20=float(np.mean(s5[hi])),
                              absdiam_low80=float(np.median(ed[lo]) * 100), absdiam_top20=float(np.median(ed[hi]) * 100)),
                state5_only=dict(C5_unc=curve(U[s5, 0], ec[s5], 'C5'), absdiam_unc=curve(U[s5, 1], ed[s5], 'D'), C5_all=float(np.mean(ec[s5] <= 5) * 100), absdiam_all=float(np.median(ed[s5]) * 100)))
    def mean(arm, path):
        vals = []
        for s in range(3):
            v = res['runs'][f'{arm}_s{s}']
            for p in path: v = v[p]
            vals.append(v)
        return np.mean(np.array(vals, float), axis=0).tolist() if isinstance(vals[0], list) else float(np.mean(vals))
    res['seed_mean'] = {arm: {k: mean(arm, p) for k, p in [('C5_unc', ['C5', 'unc']), ('C5_oracle', ['C5', 'oracle']), ('C5_random', ['C5', 'random']), ('C5_spearman', ['C5', 'spearman']),
                                                          ('D_unc', ['absdiam', 'unc']), ('D_oracle', ['absdiam', 'oracle']), ('D_random', ['absdiam', 'random']), ('D_spearman', ['absdiam', 'spearman']),
                                                          ('C5_low80', ['reject20', 'C5_low80']), ('C5_top20', ['reject20', 'C5_top20']), ('state5_share_top20', ['reject20', 'state5_share_top20']),
                                                          ('D_low80', ['reject20', 'absdiam_low80']), ('D_top20', ['reject20', 'absdiam_top20']),
                                                          ('s5_C5_unc', ['state5_only', 'C5_unc']), ('s5_D_unc', ['state5_only', 'absdiam_unc'])]} for arm in ['tts', 'tts_only', 'tts_couple']}
    (M.OUT / 'uncertainty_test.json').write_text(json.dumps(res, indent=1), encoding='utf8')
    for arm, v in res['seed_mean'].items():
        print(arm, 'spearman C/D', round(v['C5_spearman'], 3), round(v['D_spearman'], 3), '| reject top20: C5', round(v['C5_low80'], 1), 'vs', round(v['C5_top20'], 1), '|diam|', round(v['D_low80'], 1), 'vs', round(v['D_top20'], 1),
              '| state5 share top20', round(v['state5_share_top20'], 2), '| C5 at cov 0.5/0.8/1.0', [round(v['C5_unc'][list(COV).index(c)], 1) for c in (0.5, 0.8, 1.0)],
              '| |diam| at 0.5/0.8/1.0', [round(v['D_unc'][list(COV).index(c)], 1) for c in (0.5, 0.8, 1.0)])

if __name__ == '__main__':
    main()
