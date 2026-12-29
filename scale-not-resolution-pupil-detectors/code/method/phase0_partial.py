"""Partial evaluation on whatever external prediction files already exist (debug / early look)."""
import common
import json, sys
import numpy as np
import phase0_eval as E
avail = lambda m, ds: (E.PRED / m / f'{ds}.npz').exists()
for m in E.MODELS:
    row = {}
    if avail(m, 'openeds'): row['openeds'] = {k: {kk: round(vv * 100, 2) for kk, vv in v.items()} for k, v in E.openeds_scores(m).items()}
    if avail(m, 'neepu_halves'): row['neepu'] = {k: {kk: round(vv * 100, 2) for kk, vv in v.items()} for k, v in E.neepu_scores(m).items()}
    if avail(m, 'popeye') and avail(m, 'closed'): row['state'] = E.state_scores(m)
    print(m, json.dumps(row, ensure_ascii=False))
for m in E.ESC_MODELS:
    if not avail(m, 'openeds'): continue
    z = E.load(m, 'openeds'); F = E.esc_features(z); ref = np.load(E.CONF / 'openeds/references.npz'); valid = ref['pupil_area'] > 0
    f, c = E.methods(z)['g2']; e = np.linalg.norm(c - ref['centers'], axis=1); e[~np.isfinite(e)] = 1e9
    acc = f & valid & F['first']; bad = acc & (e > 5); good = acc & (e <= 5)
    print(m, 'openeds g2 bad among accepted', bad.sum(), '/', acc.sum(), {k: E.auroc(s * F[k][good], s * F[k][bad]) for k, s in [('score', 1), ('frac', 1), ('disp', -1), ('dcv', -1), ('cyc', -1)]})
    print(m, 'g2 zoom scale median', float(np.nanmedian(z['scale'][:, 3])), 'letterbox', float(np.nanmedian(z['scale'][:, 2])))
