"""R4-A (revision4_plan.md): subject-level comparison of amodal estimators at the blink edge, from the saved predictions of the
one-shot TEST blink analysis (scoring as amodal_blink_eval.py). Post hoc; no inference. Writes revision4_20261111/blink_edge.json."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C

BC = M.ROOT / 'data/cache/amodal_blink'; PR = M.OUT / 'blink/test/preds'; OUT = M.OUT / 'revision4_20261111'

def main():
    mz = np.load(BC / 'test_meta.npz'); m = {k: mz[k] for k in mz.files}
    scored = (m['episode'] >= 0) & (m['d'] >= 1) & (m['d'] <= 10) & np.isin(m['state'], [0, 5]) & np.isfinite(m['ref_r'])
    def per_subject(X, ds):
        e = np.abs(np.exp(X[:, 2]) / m['ref_r'] - 1) * 100; out = {}
        for s in np.unique(m['subject']):
            k = scored & (m['subject'] == s) & np.isin(m['d'], ds) & np.isfinite(e)
            if k.sum() >= 10: out[int(s)] = float(np.median(e[k]))
        return out
    def arm(a, ds):
        files = [PR / f'{a}.npy'] if (PR / f'{a}.npy').exists() else [PR / f'{a}_s{k}.npy' for k in range(3)]
        vals = [per_subject(np.load(f), ds) for f in files]; us = set.intersection(*[set(v) for v in vals])
        return {u: float(np.mean([v[u] for v in vals])) for u in us}
    res = {}
    for lab, ds in [('d1', [1]), ('d1-3', [1, 2, 3])]:
        A = {a: arm(a, ds) for a in ['tts', 'tts_only', 'ellseg_tts', 'synth', 'ellseg_zeroshot', 'ellseg_clean', 'pure']}
        r = dict(macro={a: float(np.mean(list(v.values()))) for a, v in A.items()}, per_subject=A, comparisons={})
        for a, b in [('tts', 'synth'), ('tts', 'ellseg_zeroshot'), ('tts', 'ellseg_clean'), ('ellseg_tts', 'ellseg_clean')]:
            us = sorted(set(A[a]) & set(A[b])); d = [A[a][u] - A[b][u] for u in us]; inf = C.paired_inference(d, 'less')
            r['comparisons'][f'{a}_vs_{b}'] = dict(a=float(np.mean([A[a][u] for u in us])), b=float(np.mean([A[b][u] for u in us])), diff=inf['mean'], ci_t=inf['ci_t'],
                                                  n_lower=f"{int(sum(x < 0 for x in d))}/{len(d)}", wilcoxon_p=inf['wilcoxon_p'], per_subject={u: x for u, x in zip(us, d)})
        keys = list(r['comparisons']); hp = C.holm([r['comparisons'][k]['wilcoxon_p'] for k in keys])
        for k, h in zip(keys, hp): r['comparisons'][k]['wilcoxon_p_holm'] = h
        res[lab] = r
    OUT.mkdir(exist_ok=True); C.jdump(res, OUT / 'blink_edge.json')
    for lab, r in res.items():
        print(lab, {a: round(v, 1) for a, v in r['macro'].items()})
        for k, v in r['comparisons'].items(): print('  ', k, round(v['a'], 1), 'vs', round(v['b'], 1), 'diff', round(v['diff'], 1), [round(x, 1) for x in v['ci_t']], v['n_lower'], 'p', round(v['wilcoxon_p'], 3), 'holm', round(v['wilcoxon_p_holm'], 3))

if __name__ == '__main__':
    main()
