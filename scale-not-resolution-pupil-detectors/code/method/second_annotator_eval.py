"""Inter-annotator agreement: second annotator (default B), pass-2 subsets (50 images per device), against annotator A pass 1.
Plan: research/second_annotator_20261129/第二标注者方案.md (metrics fixed before any second-annotator record exists).
Reads annotation files only; no detector output is involved.
  python second_annotator_eval.py [--annotator B]
"""
import common
import json, argparse
from pathlib import Path
import numpy as np

R = common.ROOT / 'research'
SETS = {'pupilext': (R / 'v2_external_20261105' / 'pupilext' / 'annotations',) * 2,
        'spectrosense': (R / 'v2_external3_spectrosense_20261111' / 'annotation' / 'annotations',) * 2,
        'aria': (R / 'v2_external4_aria_20261112' / 'annotation' / 'annotations',) * 2,
        'apure': (common.ROOT.parent / '方向A_瞳孔尺度偏差' / 'research' / 'apure_protocol' / 'annotations', R / 'second_annotator_20261129' / 'apure' / 'annotations')}
OUT = R / 'second_annotator_20261129'


def read(p):
    return {r['item']: r for r in (json.loads(l) for l in Path(p).read_text(encoding='utf8').splitlines() if l.strip())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--annotator', default='B'); a = ap.parse_args(); res = {}
    for ds, (dir_a, dir_b) in SETS.items():
        fb = dir_b / f'{a.annotator}_pass2.jsonl'
        if not fb.exists(): print(ds, 'no file yet:', fb); continue
        A = read(dir_a / 'A_pass1.jsonl'); B = read(fb); items = sorted(B); sa = [A[i]['state'] for i in items]; sb = [B[i]['state'] for i in items]
        both = [i for i in items if A[i]['state'] == 'visible' and B[i]['state'] == 'visible']
        ea = np.array([A[i]['ellipse'] for i in both], float).reshape(-1, 5); eb = np.array([B[i]['ellipse'] for i in both], float).reshape(-1, 5)
        d = np.linalg.norm(ea[:, :2] - eb[:, :2], axis=1); Da = ea[:, 2:4].max(1); Db = eb[:, 2:4].max(1)
        res[ds] = dict(n_items=len(items), state_agreement=round(float(np.mean([x == y for x, y in zip(sa, sb)])) * 100, 1),
                       states_A={s: sa.count(s) for s in sorted(set(sa))}, states_B={s: sb.count(s) for s in sorted(set(sb))}, n_both_visible=len(both),
                       centre_diff_px=dict(median=round(float(np.median(d)), 2), p95=round(float(np.percentile(d, 95)), 2), max=round(float(d.max()), 2)) if len(both) else None,
                       centre_diff_within_10pct_of_diameter=round(float((d <= .1 * Da).mean()) * 100, 1) if len(both) else None,
                       rel_diameter_diff_pct=dict(median=round(float(np.median(np.abs(Db - Da) / Da)) * 100, 2), p95=round(float(np.percentile(np.abs(Db - Da) / Da, 95)) * 100, 2)) if len(both) else None,
                       signed_rel_diameter_diff_pct_median=round(float(np.median((Db - Da) / Da)) * 100, 2) if len(both) else None)
        print(ds, json.dumps(res[ds], ensure_ascii=False))
    if res: common.dump(OUT / f'agreement_{a.annotator}.json', res)


if __name__ == '__main__':
    main()
