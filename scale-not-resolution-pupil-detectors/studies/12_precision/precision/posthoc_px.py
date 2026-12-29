"""POST HOC, after results_S.json: why is the PupilEXT diameter ratio large?  Descriptive only; the frozen results are not changed."""
import sys
import numpy as np
import stability_eval as S
for cam in ('cam0', 'cam1'):
    z = np.load(S.PX / 'original' / f'{cam}.npz'); t = z['timestamps'] / 1000.; t = t - t[0]; h, m = S.mh(z); ok = np.diff(t) <= .060
    v = h['valid'] & m['valid']; d = np.linalg.norm(h['c'] - m['c'], axis=1)[v]
    print(cam, 'diameter px quartiles H0', np.percentile(h['d'][v], [25, 50, 75]).round(1), 'v10', np.percentile(m['d'][v], [25, 50, 75]).round(1),
          '| centre distance H0-v10 quartiles', np.percentile(d, [25, 50, 75]).round(1), '| pick share', np.bincount(z['pick'][m['valid']], minlength=3) / m['valid'].sum())
    p = z['pick']; sw = p[1:] != p[:-1]; pair = ok & v[1:] & v[:-1]
    for nm, q in (('same pick', pair & ~sw), ('pick switched', pair & sw)):
        dc = np.linalg.norm(np.diff(m['c'], axis=0), axis=1)[q]; dd = np.abs(np.diff(m['d']))[q]
        print('   ', nm, 'pairs', q.sum(), 'median centre step', np.median(dc).round(3) if q.any() else '-', 'median |diameter step|', np.median(dd).round(3) if q.any() else '-')
    for nm, q in (('H0', h), ('v10', m)):
        print('   ', nm, 'median |diameter step| px', np.median(np.abs(np.diff(q['d']))[pair]).round(3), 'median centre step px', np.median(np.linalg.norm(np.diff(q['c'], axis=0), axis=1)[pair]).round(3))
