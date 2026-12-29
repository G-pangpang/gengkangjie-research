"""Step 4 (POST HOC). Rows of the measurement table (v4 tab:measure) for MR-NIRP and IMVIA, 3DeepVOG original weights.

Definitions as in the v4 table note: ratio = predicted over annotated major axis (here: annotated major of the visible eye nearest to
the reported centre, as in the eval scripts), median over frames with a reported pupil (and a finite reported axis); within 10% =
share of included frames (>= 1 visible eye) whose reported diameter is within 10% of that annotation, misses counting as failures.
Also reported: the same restricted to correct centres (M1), and the ratio among found-but-wrong-place frames, because a legacy
'reported pupil' that lies elsewhere in the face is compared with the nearest eye's annotation.
Legacy = base:whole:H0; corrected (primary of both tests) = base:P:ms_seed (eye locator + exhaustive ladder on the crop);
also given: base:P:H0 (crop only), base:P:v10 (crop + MH-Canon v1.0), base:whole:v10 (MH-Canon v1.0 without locator).

  C:\\scale_rt\\python\\python.exe -I s4_measure.py
Writes out/measure_v5.json, out/manifest_s4.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np

METH = ['base:whole:H0', 'base:P:ms_seed', 'base:P:H0', 'base:P:v10', 'base:whole:v10']
r3 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 3)
p1 = lambda x: round(float(x) * 100, 1)


def main():
    out = dict(note='POST HOC; frozen predictions + pass-1 annotations (MR-NIRP annotator D; IMVIA annotator D filed as E). Units: frames with >= 1 visible eye.', devices={})
    for name in ('mrnirp', 'imvia'):
        t = C.public_test(name); inc = t['inc']; n = int(inc.sum()); d = dict(frames_included=n, s_median=round(float(np.median(t['fp'][inc])) / C.D_SRC, 3),
                                                                             footprint_median_px=round(float(np.median(t['fp'][inc])), 2), D_median_px=round(float(np.median(t['D'][inc])), 2), methods={})
        for m in METH:
            f = t['P'][m]['found'].astype(bool) & inc; r = t['ratio'][m]; ok = t['ok'][m] & inc; fin = f & np.isfinite(r)
            w10 = inc & np.isfinite(r) & (np.abs(r - 1) <= .1)
            wrong = f & ~ok
            d['methods'][m] = dict(found_pct=p1(f.sum() / n), M1_pct=p1(ok.sum() / n), found_wrong_place_pct=p1(wrong.sum() / n),
                                   n_found=int(f.sum()), n_found_finite_axis=int(fin.sum()),
                                   ratio_median_found=r3(np.median(r[fin])) if fin.any() else None,
                                   ratio_iqr_found=[r3(q) for q in np.percentile(r[fin], [25, 75])] if fin.any() else None,
                                   within10_pct=p1(w10.sum() / n),
                                   within10_and_correct_pct=p1((w10 & ok).sum() / n),
                                   ratio_median_correct=r3(np.median(r[ok & np.isfinite(r)])) if (ok & np.isfinite(r)).any() else None,
                                   ratio_median_wrong_place=r3(np.median(r[wrong & np.isfinite(r)])) if (wrong & np.isfinite(r)).any() else None)
            print(name, m, d['methods'][m])
        out['devices'][name] = d
    C.save_json(C.OUT / 'measure_v5.json', out); C.finish('s4', __file__)


if __name__ == '__main__':
    main()
