"""Check frozen MH-Canon v1.0 (online, mh_canon.py) against the Phase-0 offline three-way arbitration."""
import common
import sys, json
import numpy as np
import phase0_eval as E, phase0b_eval as B, three_way as T
import mh_run as R

out = {}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
for model in ['original', 'replay_s0']:
    for ds in ['openeds', 'neepu_halves', 'excuse']:
        f = R.OUT1 / 'check' / model / f'{ds}_first{N}.npz'
        if not f.exists(): R.run(model, ds, N, f)
        z = np.load(f)
        m, _ = T.three(model, ds); off_f, off_c = m['sel3']; po_f = B.select(model, ds)[0]['pupil_only'][0]
        off_f, off_c, po_f = off_f[:N], off_c[:N], po_f[:N]
        d = np.linalg.norm(z['centre'] - off_c, axis=1)
        both_nan = ~np.isfinite(z['centre']).all(1) & ~np.isfinite(off_c).all(1)
        out[f'{model}/{ds}'] = dict(n=N, found_equal=float((z['found'] == off_f).mean()), found_pupil_equal=float((z['found_pupil'] == po_f).mean()),
                                    centre_equal=float(((d < 1e-6) | both_nan).mean()), centre_maxdiff_finite=float(np.nanmax(np.where(np.isfinite(d), d, np.nan))) if np.isfinite(d).any() else None,
                                    differing_idx=np.flatnonzero(~((d < 1e-6) | both_nan)).tolist()[:20], mean_forwards=float(z['forwards'].mean()), sec_per_img=float(z['seconds'] / N))
        print(model, ds, out[f'{model}/{ds}'], flush=True)
common.dump(R.OUT1 / 'check' / 'repro_vs_phase0.json', out)
