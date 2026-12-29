"""Three-candidate arbitration: {legacy g0 (unrefined), A refined, B refined} by detector confidence.
Pre-specified variant tested after seeing a PupilNet regression of the two-candidate rule (development)."""
import common, json
import numpy as np
import phase0_eval as E, phase0b_eval as B


def three(model, ds):
    a = E.load(model, ds); b = dict(np.load(B.PB / model / f'{ds}.npz')); meth, _, _ = B.select(model, ds)
    cf0 = np.where(a['pupilvalid'][:, 0], np.nan_to_num(a['conf'][:, 0], nan=-1.), -1.)
    cfA = np.where(a['pupilvalid'][:, 3], np.nan_to_num(a['conf'][:, 3], nan=-1.), -1.)
    cfB = np.where(b['pupilvalid'][:, 0], np.nan_to_num(b['conf'][:, 0], nan=-1.), -1.)
    c0 = a['ellipse'][:, 0, :2]; cA = meth['A_g1g2'][1]; cB = meth['B_g0g2'][1]
    k = np.argmax(np.stack([cf0, cfA, cfB], 1), 1)
    c = np.choose(k[:, None], [c0, cA, cB]); f = meth['sel_conf'][0]
    return dict(g0=meth['g0'], sel2=meth['sel_conf'], sel3=(f, c)), np.bincount(k, minlength=3) / len(k)


def score(model):
    out = {}
    ref = np.load(E.CONF / 'openeds/references.npz'); g = ref['centers']; valid = ref['pupil_area'] > 0
    m, frac = three(model, 'openeds')
    out['openeds'] = {k: (round(float((np.nan_to_num(np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1), nan=1e9)[valid] <= 2).mean()) * 100, 2),
                          round(float((np.nan_to_num(np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1), nan=1e9)[valid] <= 5).mean()) * 100, 2)) for k, (f, c) in m.items()}
    out['openeds']['pick_frac'] = frac.round(3).tolist()
    rows = E.neepu_rows(); gn = np.array([r['center'] for r in rows]); people = np.array([r['person'] for r in rows]); allv = np.ones(len(rows), bool)
    m, frac = three(model, 'neepu_halves')
    out['neepu'] = {}
    for k, (f, c) in m.items():
        e = np.nan_to_num(np.linalg.norm(np.where(f[:, None], c, np.nan) - gn, axis=1), nan=1e9)
        out['neepu'][k] = (round(E.macro(e <= 2, people, allv) * 100, 2), round(E.macro(e <= 5, people, allv) * 100, 2))
    for ds in ['excuse', 'else', 'pupilnet', 'itmo', 'meye', 'meyelens', 'mrl']:
        ref, sub, sensor = E.R.V.cohort(ds); m, frac = three(model, ds); sh = E.load(model, ds)['shapes']; keep = B.subset(ds, len(sub))
        for k, (f, c) in m.items():
            cc = E.to_canonical(np.where(f[:, None], c, np.nan), sh); err = np.nan_to_num(np.linalg.norm(cc - ref['centers'], axis=1), nan=1e9); nerr = err / ref['native_scale']
            for u in (E.P.P.M.SENSORS if ds == 'mrl' else [ds]):
                ix = ((sensor == u) if ds == 'mrl' else np.ones(len(sub), bool)) & keep & ref['valid']; key = 'mrl' + u if ds == 'mrl' else ds
                out.setdefault(key, {})[k] = (round(E.macro(err <= 5, sub, ix) * 100, 2), round(E.macro(nerr <= 2, sub, ix) * 100, 2))
    return out


if __name__ == '__main__':
    res = {m: score(m) for m in E.ESC_MODELS}
    common.dump(common.OUT / 'three_way.json', res)
    for m, r in res.items():
        for k, v in r.items(): print(m, k, v)
