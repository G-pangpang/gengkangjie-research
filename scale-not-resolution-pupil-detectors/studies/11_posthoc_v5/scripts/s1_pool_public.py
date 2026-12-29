"""Step 1 (POST HOC). Per-frame tables of the two public low-end cameras (MR-NIRP Car, IMVIA-NIR) in the formats used by
work_tools/pool_real.py (pooled_<dev>.npz) and work_tools/full_frame_ellseg.py (P-format <dev>_all.npz), so that the v4 pooling
and P scoring code can be reused unchanged.

Unit: a frame with >= 1 visible eye (the eval scripts' denominator). footprint = S1 x mean visible annotated major axis
(S1 = 0.375 MR-NIRP, 0.234375 IMVIA). M1: centre within 0.1 x major of either visible eye. cluster = participant.
ratio = predicted major / major of the nearest visible eye (as in the eval scripts), NaN where no pupil was reported.

  C:\\scale_rt\\python\\python.exe -I s1_pool_public.py
Writes out/pooled_mrnirp.npz, out/pooled_imvia.npz, out/P_mrnirp_all.npz, out/P_imvia_all.npz, out/manifest_s1.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np


def main():
    summary = {}
    for name in ('mrnirp', 'imvia'):
        t = C.public_test(name); E = t['E']; inc = t['inc']; n = len(inc)
        fp = np.where(inc, t['fp'], np.nan)
        cols = {}
        for m in E.METHODS:
            cols[f'ok__{C.mkey(m)}'] = t['ok'][m] & inc
            cols[f'ratio__{C.mkey(m)}'] = np.where(inc, t['ratio'][m], np.nan)
            cols[f'found__{C.mkey(m)}'] = t['P'][m]['found'].astype(bool)
        dev = np.array([name] * n)
        C.save_npz(C.OUT / f'pooled_{name}.npz', footprint=fp, vis=inc, cluster=t['subj'].astype(str), device=dev, novis=t['novis'], **cols)
        # P format (EllSeg all-sets weights, whole frame; same letterbox and read-out as full_frame_ellseg.py, see mrnirp_run.py l.116-139)
        m = 'ellseg_all:whole:H0'
        C.save_npz(C.OUT / f'P_{name}_all.npz', footprint=fp, vis=inc, found=t['P'][m]['found'].astype(bool), ok=t['ok'][m] & inc,
                   ratio=np.where(inc, t['ratio'][m], np.nan), cluster=t['subj'].astype(str), device=dev, novis=t['novis'])
        summary[name] = dict(frames=n, frames_included=int(inc.sum()), frames_no_visible_eye=int(t['novis'].sum()),
                             participants=len(t['subjects']), participants_with_frames=int(len(np.unique(t['subj'][inc]))),
                             footprint_median=round(float(np.median(t['fp'][inc])), 2), s_median=round(float(np.median(t['fp'][inc])) / C.D_SRC, 4),
                             M1_whole_H0={k: round(float(t['ok'][k][inc].mean()) * 100, 2) for k in ('base:whole:H0', 'ritnet:whole:H0', 'pure:whole:H0', 'ellseg_all:whole:H0')})
        print(name, summary[name])
    C.save_json(C.OUT / 's1_summary.json', dict(note='POST HOC; per-frame tables rebuilt from frozen predictions + pass-1 annotations and checked '
                                                     'against the frozen results/per_frame.npz and results.json (exact match asserted)', devices=summary))
    C.finish('s1', __file__)


if __name__ == '__main__':
    main()
