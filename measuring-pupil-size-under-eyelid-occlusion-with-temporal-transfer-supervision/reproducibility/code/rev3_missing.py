"""R3-A, secondary outcome listed in the plan ("difference in removed share between high and low load"): paired comparison of the
load-dependent missing data of the label pipeline and the 17 ms amodal pipelines, with the subject as the unit. Reads downstream3.json.
Writes revision3_20261108/downstream/missing_by_load.json."""
import sys, json, math
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
D3 = M.OUT / 'revision3_20261108' / 'downstream'

def main():
    P = json.loads((D3 / 'downstream3.json').read_text(encoding='utf8'))['pipelines']; out = {}
    def subj_mean(k): return {s: float(np.mean(list(v.values()))) for s, v in P[k]['removed_high_minus_low'].items() if v}
    L = subj_mean('LABEL')
    for k in ['tts|17ms', 'synth|17ms', 'ellseg_zs|17ms', 'ellseg_tts|17ms', 'pure|17ms', 'pure|100ms', 'tts|100ms', 'pure|150ms']:
        A = subj_mean(k); us = sorted(set(A) & set(L)); d = np.array([A[u] - L[u] for u in us]); n = len(d)
        h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
        out[k] = dict(label_mean=float(np.mean([L[u] for u in us])), pipeline_mean=float(np.mean([A[u] for u in us])), diff=float(d.mean()), ci_t=[float(d.mean() - h), float(d.mean() + h)],
                      subjects_lower=f'{int((d < 0).sum())}/{n}', per_subject={u: float(x) for u, x in zip(us, d)})
    (D3 / 'missing_by_load.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    for k, v in out.items(): print(f"{k:14s} label {v['label_mean']:+.2f} pipeline {v['pipeline_mean']:+.2f} diff {v['diff']:+.2f} CI {v['ci_t'][0]:+.2f}..{v['ci_t'][1]:+.2f} lower {v['subjects_lower']}")

if __name__ == '__main__':
    main()
