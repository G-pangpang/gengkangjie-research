import common
import numpy as np
import phase0_eval as E
cl = E.popeye_classes()
for m in E.ESC_MODELS:
    z = E.load(m, 'popeye'); F = E.esc_features(z)
    for pass1, i in [('g0', 0), ('g1', 2)]:
        acc = z['found'][:, i] & F['first']
        o = acc & (cl == 'correct'); c = acc & (cl == 'closed')
        print(m, pass1, 'accepted open', int(o.sum()), 'accepted closed', int(c.sum()), {k: E.auroc(s * F[k][o], s * F[k][c]) for k, s in [('score', 1), ('frac', 1), ('disp', -1), ('dcv', -1)]})
        thr = np.quantile(F['score'][o], .05)
        print('   keep95% open -> closed accepted', round(float(c.sum() / 256), 3), '->', round(float((c & (F['score'] >= thr)).sum() / 256), 3))
