"""PupilEXT pass-2 repeatability: exploratory follow-up (NOT pre-registered; the pre-registered numbers are in
results_A.json['repeatability']).

  python pupilext_repeat_posthoc.py [--annotator A]

- timing: gap between each item's pass-1 and pass-2 record (protocol: >= 12 h or a second annotator);
- per-item centre / relative-diameter differences, and the centre difference as a fraction of the M1 tolerance (0.1 x major axis);
- label-noise sensitivity: for every method, how many of the repeat items change their M1 verdict (correct / not)
  when the pass-2 label replaces the pass-1 label.
Output: research/v2_external_20261105/pupilext/results_<A>_repeat_posthoc.json
"""
import common
import json, argparse
from datetime import datetime
import numpy as np
import pupilext_data as X
import pupilext_eval as EV


def main(annotator):
    aset = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8')); items = aset['items']
    A = EV.read_annotations(annotator, 1); B = EV.read_annotations(annotator, 2)
    assert set(B) == set(aset['repeat_items']), 'pass-2 items differ from the frozen repeat subset'
    t = lambda r: datetime.fromisoformat(r['utc'])
    gaps = [(t(B[i]) - t(A[i])).total_seconds() / 3600 for i in B]
    timing = dict(pass1_last_utc=max(r['utc'] for r in A.values()), pass2_first_utc=min(r['utc'] for r in B.values()),
                  pass2_last_utc=max(r['utc'] for r in B.values()), min_item_gap_h=float(min(gaps)),
                  min_gap_after_pass1_end_h=float((min(t(r) for r in B.values()) - max(t(r) for r in A.values())).total_seconds() / 3600),
                  same_tool_version=sorted({r.get('tool_version') for r in B.values()}))
    M = {c: EV.methods_for(c) for c in X.CAMS}
    per = []; flips = {}; m1 = {}
    for i in sorted(B):
        a, b = A[i], B[i]; it = items[i]
        row = dict(item=i, cam=it['cam'], frame=it['frame'], state1=a['state'], state2=b['state'])
        if a['state'] == b['state'] == 'visible':
            D1 = max(a['ellipse'][2:4]); dc = float(np.hypot(b['ellipse'][0] - a['ellipse'][0], b['ellipse'][1] - a['ellipse'][1]))
            row.update(centre_diff_px=dc, rel_diam_diff=float(abs(max(b['ellipse'][2:4]) - D1) / D1), tol_px=float(.1 * D1), diff_over_tol=float(dc / (.1 * D1)))
        per.append(row)
    vis_both = [r['item'] for r in per if r['state1'] == r['state2'] == 'visible']
    for k in M['cam0']:
        v1 = []; v2 = []
        for i in vis_both:
            it = items[i]; f = M[it['cam']][k][0][it['frame']]; c = M[it['cam']][k][1][it['frame']]
            ok = []
            for lab in (A[i], B[i]):
                g = np.array(lab['ellipse'][:2]); D = max(lab['ellipse'][2:4])
                ok.append(bool(f and np.all(np.isfinite(c)) and np.linalg.norm(c - g) <= .1 * D))
            v1.append(ok[0]); v2.append(ok[1])
        v1 = np.array(v1); v2 = np.array(v2)
        flips[k] = int((v1 != v2).sum()); m1[k] = dict(pass1_labels=float(v1.mean()), pass2_labels=float(v2.mean()))
    d = np.array([r['diff_over_tol'] for r in per if 'diff_over_tol' in r])
    out = dict(note='exploratory, not pre-registered', annotator=annotator, n=len(B), states_pass1={s: sum(r['state1'] == s for r in per) for s in ('visible', 'none', 'unusable')},
               state_agreement=float(np.mean([r['state1'] == r['state2'] for r in per])), timing=timing,
               diff_over_tol=dict(median=float(np.median(d)), max=float(d.max())) if len(d) else None,
               verdict_flips_total=int(sum(flips.values())), methods_with_flips={k: v for k, v in flips.items() if v},
               m1_on_repeat_subset={k: m1[k] for k in ['original:MH', 'original:H0', 'pure_any', 'pure_any@raw', 'purest_any', 'ritnet:MH'] if k in m1},
               per_item=per)
    common.dump(X.OUTX / f'results_{annotator}_repeat_posthoc.json', out)
    print(json.dumps({k: v for k, v in out.items() if k != 'per_item'}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--annotator', default='A'); main(ap.parse_args().annotator)
