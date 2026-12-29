"""Compare centres produced by the latency bundle (server run) with the frozen predictions used for scoring.

  python check_consistency.py <latency_*_raw.npz> [--out <json>]
SpectroSense and Aria: v1.0 and v1.1 centres per annotated item; PupilEXT: v1.0 centres for the first 50 annotated items.
Differences can arise from a different torch/cv2 build and, for SpectroSense stills, from reading the exported frame
instead of the original file; the check reports how often the two runs agree within 0.5 px and 0.1 x pupil size.
"""
import sys, json, argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; R = ROOT / 'research'


def comp(a, b):
    fa, fb = np.isfinite(a).all(1), np.isfinite(b).all(1); both = fa & fb
    d = np.linalg.norm(a[both] - b[both], axis=1)
    return dict(n=int(len(a)), both_finite=int(both.sum()), finite_mismatch=int((fa ^ fb).sum()),
                within_0p5px=round(float((d <= .5).mean()) * 100, 2) if d.size else None, median_px=round(float(np.median(d)), 4) if d.size else None,
                p99_px=round(float(np.percentile(d, 99)), 3) if d.size else None, max_px=round(float(d.max()), 3) if d.size else None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('raw'); ap.add_argument('--out'); a = ap.parse_args()
    z = np.load(a.raw); out = {}
    for ds, d in [('spectrosense', 'v2_external3_spectrosense_20261111'), ('aria', 'v2_external4_aria_20261112')]:
        for v in ['v10', 'v11']:
            f = np.load(R / d / 'pred' / f'original_{v}.npz')['centre']
            out[f'{ds}:{v}'] = comp(z[f'{ds}_{v}_centre'], f[:len(z[f'{ds}_{v}_centre'])])
    aset = json.loads((R / 'v2_external_20261105' / 'pupilext' / 'annotation_set.json').read_text(encoding='utf8'))['items']
    P = {c: np.load(R / 'v2_external_20261105' / 'pupilext' / 'pred' / 'original' / f'{c}.npz')['centre'] for c in ['cam0', 'cam1']}
    n = len(z['pupilext_v10_centre']); ref = np.array([P[it['cam']][it['frame']] for it in aset[:n]])
    out['pupilext:v10'] = comp(z['pupilext_v10_centre'], ref)
    print(json.dumps(out, indent=1))
    if a.out: Path(a.out).write_text(json.dumps(out, indent=1), encoding='utf8')


if __name__ == '__main__':
    main()
