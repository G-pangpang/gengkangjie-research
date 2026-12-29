"""Check that frozen modules import and enumerate dataset geometry."""
import common
import numpy as np
import p1_confirmation_predict as C
import p1_external_predict as EX
D = C.D; P = C.P; R = C.R
print('DATASETS', list(D.F.DATASETS))
for ds in list(D.F.DATASETS) + ['mrl']:
    shapes = {}
    n = 0
    for im, _, sc, off in P.P.rows(ds):
        shapes[(im.shape, round(float(sc), 4), tuple(np.round(off, 1)))] = shapes.get((im.shape, round(float(sc), 4), tuple(np.round(off, 1))), 0) + 1
        n += 1
        if n >= 400: break
    print(ds, 'first400', shapes)
    ref, sub, sensor = R.V.cohort(ds)
    print('  ref keys', {k: (np.shape(v)) for k, v in ref.items()}, 'groups', len(np.unique(sub)))
