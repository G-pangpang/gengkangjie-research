"""Verify variant g0 reproduces archived frozen predictions exactly."""
import common
import numpy as np
import p1_confirmation_predict as C
R = C.R
EXT = common.ROOT / 'research/p1_confirmation_20261103/external_predictions'
for model, ds in [('original', 'openeds'), ('replay_s0', 'openeds'), ('replay_s0', 'excuse')]:
    z = np.load(common.OUT / 'preds' / model / f'{ds}_first60.npz')
    if ds == 'openeds':
        old = np.load(EXT / model / 'openeds.npz'); oe = old['ellipse'][:60, :2]; of = old['base'][:60]
        ne = z['ellipse'][:, 0, :2]
    else:
        old = R.cache(ds, 0, 'replay'); oe = old['ellipse'][:60, :2]; of = old['found'][:60]
        ne = (z['ellipse'][:, 0, :2] + .5) * (640 / 384) - .5
    nf = z['found'][:, 0]
    both = of & nf
    print(model, ds, 'found_equal', bool((of == nf).all()), 'max_center_diff', float(np.nanmax(np.abs(oe[both] - ne[both]))) if both.any() else None,
          'g0w/g1/g2 found', z['found'][:, 1].mean(), z['found'][:, 2].mean(), z['found'][:, 3].mean(), 'scales g2 median', float(np.nanmedian(z['scale'][:, 3])))
