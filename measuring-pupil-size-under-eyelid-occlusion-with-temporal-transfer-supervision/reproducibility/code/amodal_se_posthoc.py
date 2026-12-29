"""SE-Occ POST HOC (not pre-registered; written after se_report.json): from the saved per-frame predictions only, no inference.
(a) signed diameter error on open vs heavy frames by user pupil-radius quartile (is the small-pupil overestimate occlusion-specific?),
(b) vertical centre offset on open vs heavy frames (is the U-Net centre offset specific to occlusion?),
(c) EllSeg + TTS vs EllSeg clean on heavy frames (user-level, as H4/K5). Writes swifteye/se_posthoc.json."""
import sys, json, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_se_eval as E, rev_common as RC

def main():
    m = E.meta(); s = 640 / m['hw'][:, 0]; ref = m['ref'].astype(np.float64); rad = np.sqrt(ref[:, 2] * ref[:, 3]) * s
    users = [u for u in np.unique(m['user']) if (m['mask']['open'] & (m['user'] == u)).sum() >= 10]
    urad = {u: float(np.median(rad[m['mask']['open'] & (m['user'] == u)])) for u in users}; q = np.percentile(list(urad.values()), [25, 50, 75])
    def load(a):
        fs = [E.PRED / f'{a}.npy'] if (E.PRED / f'{a}.npy').exists() else [E.PRED / f'{a}_s{k}.npy' for k in range(3)]; return [np.load(f) for f in fs]
    def per_user(P, cat, fn):
        out = {}
        for u in users:
            k = m['mask'][cat] & (m['user'] == u)
            if k.sum() >= E.MIN[cat]: out[u] = fn(P, k)
        return out
    def bias(P, k): return float(np.median(np.exp(P[k, 2].astype(np.float64)) / s[k] / np.sqrt(ref[k, 2] * ref[k, 3]) - 1) * 100)
    def dy(P, k): return float(np.median((P[k, 1] / s[k] - ref[k, 1]) * s[k]))
    out = dict(radius_quartile_edges_px640=q.tolist(), arms={})
    for a in ['tts', 'cond', 'modal', 'synth', 'paste', 'ellseg_zs', 'ellseg_clean', 'ellseg_tts']:
        Ps = load(a); r = {}
        for cat in ['open', 'heavy']:
            b = [per_user(P, cat, bias) for P in Ps]; d = [per_user(P, cat, dy) for P in Ps]; us = set.intersection(*[set(x) for x in b])
            bm = {u: float(np.mean([x[u] for x in b])) for u in us}; dm = {u: float(np.mean([x[u] for x in d])) for u in us}
            r[cat] = dict(bias_by_quartile={f'Q{k + 1}': float(np.mean([bm[u] for u in us if np.searchsorted(q, urad[u]) == k])) for k in range(4)},
                          dy_macro=float(np.mean(list(dm.values()))), dy_by_quartile={f'Q{k + 1}': float(np.mean([dm[u] for u in us if np.searchsorted(q, urad[u]) == k])) for k in range(4)})
        out['arms'][a] = r
    R = json.loads(E.RES.read_text(encoding='utf8'))['runs']
    def sm(a): us = set.intersection(*[set(R[f'{a}_s{k}']['heavy']['users']) for k in range(3)]); return {u: float(np.mean([R[f'{a}_s{k}']['heavy']['users'][u]['absdiam'] for k in range(3)])) for u in us}
    A, B = sm('ellseg_tts'), sm('ellseg_clean'); us = sorted(set(A) & set(B), key=int); inf = RC.paired_inference([A[u] - B[u] for u in us], 'less')
    out['ellseg_tts_vs_clean_heavy'] = dict(a=float(np.mean([A[u] for u in us])), b=float(np.mean([B[u] for u in us])), users_lower=f"{inf['n_favour']}/{len(us)}", mean=inf['mean'], ci_t=inf['ci_t'],
                                            seeds_lower=sum(R[f'ellseg_tts_s{k}']['heavy']['macro']['absdiam'] < R[f'ellseg_clean_s{k}']['heavy']['macro']['absdiam'] for k in range(3)))
    RC.jdump(out, E.OUT / 'se_posthoc.json')
    print('quartile edges', np.round(q, 1))
    for a, r in out['arms'].items(): print(f"{a:12s} open bias Q1-4 {[round(v, 1) for v in r['open']['bias_by_quartile'].values()]} heavy {[round(v, 1) for v in r['heavy']['bias_by_quartile'].values()]} | dy open {r['open']['dy_macro']:.1f} heavy {r['heavy']['dy_macro']:.1f}")
    print(json.dumps(out['ellseg_tts_vs_clean_heavy']))

if __name__ == '__main__':
    main()
