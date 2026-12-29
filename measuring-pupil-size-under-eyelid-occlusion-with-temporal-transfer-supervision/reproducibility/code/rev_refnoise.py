"""A2: reference-noise distributions from labels only (TEST and VAL subjects). Clean->clean pairs at gaps 1 and 2, split by
upper-lid phase (closing / opening / still, from the mean y change of the upper-lid chain), eye-motion tercile (iris-centre
displacement) and adjacency to an occlusion episode. Writes revision_20261107/refnoise.json."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train2 as M2, rev_common as C

def upper_y(L):
    P = L[0:12]; up, _ = M2.chains(P); return float(P[up, 1].mean())

def pairs(s):
    F = C.full_labels(s); cl = F['clean'] & np.isfinite(F['pupil']).all(1) & np.isfinite(F['iris']).all(1); n = len(cl)
    nc = ~F['clean']; ep_adj = np.zeros(n, bool)
    for k in (1, 2, 3): ep_adj[:-k] |= nc[k:]; ep_adj[k:] |= nc[:-k]       # within 3 rows of a non-clean row
    uy = np.full(n, np.nan)
    for i in np.where(cl)[0]: uy[i] = upper_y(F['landmarks'][i])
    rows = []
    for g in (1, 2):
        i = np.where(cl[:-g] & cl[g:])[0]; j = i + g
        P, Q = F['pupil'][i], F['pupil'][j]
        dc = np.hypot(P[:, 0] - Q[:, 0], P[:, 1] - Q[:, 1]); dd = np.abs(np.exp(Q[:, 2] - P[:, 2]) - 1) * 100
        eye = np.hypot(F['iris'][i, 0] - F['iris'][j, 0], F['iris'][i, 1] - F['iris'][j, 1]); lid = uy[j] - uy[i]
        rows.append(np.column_stack([np.full(len(i), g), dc, dd, eye, lid, ep_adj[i] | ep_adj[j], np.full(len(i), s)]))
    return np.vstack(rows)

def summ(X):
    if len(X) == 0: return None
    return dict(n=int(len(X)), centre_med=float(np.median(X[:, 1])), centre_p90=float(np.percentile(X[:, 1], 90)), within5=float(np.mean(X[:, 1] <= 5) * 100),
                diam_med=float(np.median(X[:, 2])), diam_p90=float(np.percentile(X[:, 2], 90)))

def main():
    out = {}
    for split, subs in [('test', C.TEST), ('val', C.VAL)]:
        X = np.vstack([pairs(s) for s in subs]); res = {}
        q = np.percentile(X[:, 3], [33.3, 66.7])
        for g in (1, 2):
            G = X[X[:, 0] == g]; res[f'gap{g}'] = dict(all=summ(G))
            for nm, mk in [('lid_closing', G[:, 4] > 1), ('lid_opening', G[:, 4] < -1), ('lid_still', np.abs(G[:, 4]) <= 1)]:
                res[f'gap{g}'][nm] = summ(G[mk])
            for nm, mk in [('eye_low', G[:, 3] <= q[0]), ('eye_mid', (G[:, 3] > q[0]) & (G[:, 3] <= q[1])), ('eye_high', G[:, 3] > q[1])]:
                res[f'gap{g}'][nm] = summ(G[mk])
            A = G[G[:, 5] > 0]; res[f'gap{g}']['adjacent_to_episode'] = summ(A)
            for nm, mk in [('closing', A[:, 4] > 1), ('opening', A[:, 4] < -1)]: res[f'gap{g}'][f'adjacent_{nm}'] = summ(A[mk])
            res[f'gap{g}']['per_subject_adjacent'] = {int(s): summ(A[A[:, 6] == s]) for s in subs}
        res['eye_motion_tercile_edges_px'] = [float(x) for x in q]; out[split] = res
    C.jdump(out, C.REV / 'refnoise.json')
    for sp in out:
        for g in ('gap1', 'gap2'):
            r = out[sp][g]; print(sp, g, {k: (r[k]['n'], round(r[k]['centre_med'], 2), round(r[k]['within5'], 1), round(r[k]['diam_med'], 2)) for k in ['all', 'lid_still', 'lid_closing', 'lid_opening', 'eye_high', 'adjacent_to_episode', 'adjacent_closing', 'adjacent_opening'] if r.get(k)})

if __name__ == '__main__':
    main()
