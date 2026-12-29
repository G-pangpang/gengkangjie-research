"""Where do adapted-model letterbox failures land on OpenEDS? (padding vs image interior)"""
import common
import numpy as np, cv2
import phase0_eval as E
ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers']; valid = ref['pupil_area'] > 0
for m in ['original', 'replay_s0', 'replay_s1']:
    z = E.load(m, 'openeds'); sh = z['shapes']
    for name, i in [('g1', 2), ('g2', 3)]:
        f = z['found'][:, 2]; c = z['ellipse'][:, i, :2]; e = np.linalg.norm(c - g, axis=1)
        bad = valid & f & (e > 5)
        ins = E.inside(c, sh)
        maj = np.nanmax(z['ellipse'][:, i, 2:4], axis=1)
        print(m, name, 'bad', int(bad.sum()), 'bad&outside_image', int((bad & ~ins).sum()),
              'bad x quantiles', np.round(np.nanquantile(c[bad, 0], [.1, .5, .9]), 1) if bad.any() else None,
              'bad y q', np.round(np.nanquantile(c[bad, 1], [.1, .5, .9]), 1) if bad.any() else None,
              'major bad/good', np.round(np.nanmedian(maj[bad]), 1) if bad.any() else None, np.round(np.nanmedian(maj[valid & f & (e <= 5)]), 1))
# save a few example views for visual check
out = common.OUT / 'diag_views'; out.mkdir(exist_ok=True)
import phase0_predict as PP
z = E.load('replay_s0', 'openeds'); c = z['ellipse'][:, 2, :2]; e = np.linalg.norm(c - g, axis=1); bad = np.flatnonzero(valid & z['found'][:, 2] & (e > 5))[:6]
frames = list(PP.frames('openeds'))
for k in bad:
    im = frames[k]; H, W = im.shape; s1, ux, uy = PP.lb_params(H, W); v = cv2.cvtColor(PP.make_view(im, s1, s1, ux, uy), cv2.COLOR_GRAY2BGR)
    p = (c[k] + .5 - [ux, uy]) * s1 - .5; q = (g[k] + .5 - [ux, uy]) * s1 - .5
    cv2.circle(v, tuple(int(round(t)) for t in p), 4, (0, 0, 255), 1); cv2.circle(v, tuple(int(round(t)) for t in q), 4, (0, 255, 0), 1)
    cv2.imencode('.png', v)[1].tofile(str(out / f'replay_s0_g1_bad_{k}.png'))
print('saved', len(bad))

