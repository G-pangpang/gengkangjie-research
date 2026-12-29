"""Annotation repeatability for the external sets (pre-registered metric) + exploratory label-noise sensitivity.

  python repeat_external.py spectrosense|aria [--annotator A]

Pre-registered: state agreement, centre difference (median, p90) and relative major-axis difference on the 50 repeat
items (pass 2 >= 12 h after pass 1). Exploratory (post hoc): centre difference as a fraction of the M1 tolerance, and
how many M1 verdicts change for key methods when the pass-2 label replaces the pass-1 label.
Writes <dataset folder>/repeatability_<A>.json; the one-time primary scoring is not touched.
"""
import common
import json, argparse
from datetime import datetime
import numpy as np
import spectrosense_eval as SE


def main(ds, annot):
    if ds == 'aria':
        import aria_eval as AE; SR = AE.SR; meth = AE.methods
    else:
        import spectrosense_run as SR; meth = SE.methods
    items = SR.checks(); aset = json.loads((SR.ANN / 'annotation_set.json').read_text(encoding='utf8'))
    A = SE.ann(SR.ANN / 'annotations' / f'{annot}_pass1.jsonl', len(items)); B = SE.ann(SR.ANN / 'annotations' / f'{annot}_pass2.jsonl', len(items))
    assert set(B) == set(aset['repeat_items']), 'pass 2 does not match the frozen repeat set'
    t = lambda r: datetime.fromisoformat(r['utc'])
    gap = (min(t(r) for r in B.values()) - max(t(r) for r in A.values())).total_seconds() / 3600
    agree = [B[k]['state'] == A[k]['state'] for k in B]; both = [k for k in B if B[k]['state'] == A[k]['state'] == 'visible']
    dc = np.array([np.hypot(B[k]['ellipse'][0] - A[k]['ellipse'][0], B[k]['ellipse'][1] - A[k]['ellipse'][1]) for k in both])
    dd = np.array([abs(max(B[k]['ellipse'][2:4]) - max(A[k]['ellipse'][2:4])) / max(A[k]['ellipse'][2:4]) for k in both])
    tol = np.array([.1 * max(A[k]['ellipse'][2:4]) for k in both])
    M, _ = meth(items); flips = {}
    for name, (f, c) in M.items():
        n = 0
        for k in both:
            ok = []
            for lab in (A[k], B[k]):
                g = np.array(lab['ellipse'][:2]); D = max(lab['ellipse'][2:4])
                ok.append(bool(f[k] and np.all(np.isfinite(c[k])) and np.linalg.norm(c[k] - g) <= .1 * D))
            n += ok[0] != ok[1]
        flips[name] = n
    states1 = {s: sum(A[k]['state'] == s for k in B) for s in ('visible', 'none', 'unusable')}
    out = dict(dataset=ds, annotator=annot, n=len(B), gap_hours_after_pass1_end=round(gap, 2), states_pass1=states1,
               state_agreement=round(float(np.mean(agree)), 4), state_changes=[dict(item=k, pass1=A[k]['state'], pass2=B[k]['state']) for k in B if B[k]['state'] != A[k]['state']],
               centre_diff_px=dict(median=round(float(np.median(dc)), 3), p90=round(float(np.percentile(dc, 90)), 3)) if len(dc) else None,
               rel_diam_diff_median=round(float(np.median(dd)), 4) if len(dd) else None,
               exploratory=dict(centre_diff_over_tol=dict(median=round(float(np.median(dc / tol)), 3), max=round(float(np.max(dc / tol)), 3)) if len(dc) else None,
                                verdict_flips={k: v for k, v in flips.items() if v}, verdict_flips_total=int(sum(flips.values())), n_visible_both=len(both)))
    common.dump(SR.D / f'repeatability_{annot}.json', out); print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dataset', choices=['spectrosense', 'aria']); ap.add_argument('--annotator', default='A'); a = ap.parse_args()
    main(a.dataset, a.annotator)
