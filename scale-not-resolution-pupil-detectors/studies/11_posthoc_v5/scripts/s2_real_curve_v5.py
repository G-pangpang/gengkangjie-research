"""Step 2 (POST HOC). Real-image footprint curve without the two self-recorded cameras.

The pooling/statistics are copied line for line from work_tools/real_curve.py (bins EDGES, >= 10 images per bin, cluster bootstrap
2,000 resamples with one default_rng(20261207) stream consumed detector by detector and bin by bin, sweep predictor = OpenEDS
field-of-view curve of band_law.json interpolated in log footprint). Before the v5 run the same function is applied to the six v4
pooled files and must reproduce elevation_20261207/A1_real_curve/real_curve.json exactly (otherwise the script stops).

v5 inputs: A1_real_curve/pooled_{apure,aria,aria2,pupilext,spectrosense}.npz (frozen; 'own' dropped) + out/pooled_{mrnirp,imvia}.npz
(step 1). Optional later: --extra <pooled-format npz> (e.g. EV-Eye after its single scoring; not used here).

  C:\\scale_rt\\python\\python.exe -I s2_real_curve_v5.py [--extra file.npz ...] [--tag name]
Writes out/real_curve_v5[_<tag>].json, out/check_real_curve_v4_reproduced.json, out/manifest_s2[_<tag>].json.
"""
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np

COL = {'3DeepVOG': ['ok__original_whole_H0', 'ok__original_H0', 'ok__H0'], 'RITnet': ['ok__ritnet_whole_H0', 'ok__ritnet_H0'],
       'PuRe': ['ok__pure_whole_H0', 'ok__pure_H0_at_fix', 'ok__pure']}
EDGES = [0, 6, 8, 10, 13, 16, 20, 26, 34, 44, 60, 200]
UNIT = {'mrnirp': 'frame (2 eyes, >=1 visible)', 'imvia': 'frame (2 eyes, >=1 visible)'}


def curve(files, band, seed=20261207):
    rows = {}
    for f in sorted(files, key=lambda p: Path(p).name):
        z = C.load_npz(f); v = z['vis'].astype(bool)
        for det, cands in COL.items():
            c = next((k for k in cands if k in z.files), None)
            if c is None: continue
            rows.setdefault(det, []).append((z['footprint'][v], z[c][v].astype(float), np.char.add(np.char.add(z['device'][v].astype(str), ':'), z['cluster'][v].astype(str)), z['device'][v].astype(str)))
    res = dict(note='POST HOC; frozen predictions and pass-1 annotations; unchanged pipeline (H0, whole image); cluster bootstrap over subjects/sequences/time blocks', detectors={})
    rng = np.random.default_rng(seed)
    for det, parts in rows.items():
        P, O, Cl, Dv = (np.concatenate([p[i] for p in parts]) for i in range(4))
        b = band[f'openeds|{det}']; sp = np.array(b['fov_footprint_median']); sa = np.array(b['fov_rate'])
        pred = np.interp(np.log(np.clip(P, sp[0], sp[-1])), np.log(sp), sa)
        per_dev = {}
        for dv in np.unique(Dv):
            m = Dv == dv; per_dev[dv] = dict(n=int(m.sum()), footprint_median=round(float(np.median(P[m])), 1), observed=round(float(O[m].mean() * 100), 1), sweep_predicted=round(float(pred[m].mean()), 1))
        bins = []
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            m = (P >= lo) & (P < hi)
            if m.sum() < 10: continue
            u = np.unique(Cl[m]); idx = [np.where(m & (Cl == c))[0] for c in u]; bs = []
            for _ in range(2000):
                ii = np.concatenate([idx[p] for p in rng.integers(0, len(u), len(u))]); bs.append(O[ii].mean())
            bins.append(dict(px=f'{lo}-{hi}', n=int(m.sum()), clusters=int(len(u)), devices={dv: int((m & (Dv == dv)).sum()) for dv in np.unique(Dv[m])},
                             observed=round(float(O[m].mean() * 100), 1), ci95=[round(float(np.percentile(bs, 2.5) * 100), 1), round(float(np.percentile(bs, 97.5) * 100), 1)],
                             sweep_predicted=round(float(pred[m].mean()), 1)))
        res['detectors'][det] = dict(n=int(len(P)), per_device=per_dev, bins=bins)
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--extra', nargs='*', default=[]); ap.add_argument('--tag', default=''); a = ap.parse_args()
    band = C.load_json(C.BAND)['results']
    # 1) reproduce v4
    v4_files = [C.A1 / f'pooled_{d}.npz' for d in ('apure', 'aria', 'aria2', 'own', 'pupilext', 'spectrosense')]
    v4 = C.load_json(C.A1 / 'real_curve.json'); rep = curve(v4_files, band)
    same = rep['detectors'] == v4['detectors']
    C.save_json(C.OUT / 'check_real_curve_v4_reproduced.json', dict(identical_to_v4_real_curve_json=bool(same), reproduced=rep))
    assert same, 'v4 curve not reproduced: stop'
    print('v4 real_curve.json reproduced exactly')
    # 2) v5
    files = [C.A1 / f'pooled_{d}.npz' for d in ('apure', 'aria', 'aria2', 'pupilext', 'spectrosense')] + [C.OUT / 'pooled_mrnirp.npz', C.OUT / 'pooled_imvia.npz'] + [Path(x) for x in a.extra]
    res = curve(files, band)
    devs = sorted({d for det in res['detectors'].values() for d in det['per_device']})
    res['note'] = ('POST HOC (v5, self-recorded cameras removed). ' + res['note'] + '. MR-NIRP and IMVIA units are frames with >= 1 visible eye '
                   '(footprint = letterbox factor x mean visible major axis; M1 within 0.1 x major of either visible eye; cluster = participant). '
                   'Aria and Aria-2 are two tests of the same device model.')
    res['totals'] = {det: dict(n=r['n'], test_sets=sorted(r['per_device']), n_test_sets=len(r['per_device']),
                               n_devices=len({('aria' if d == 'aria2' else d) for d in r['per_device']}),
                               n_frames_public_lowend=int(sum(r['per_device'].get(d, {}).get('n', 0) for d in ('mrnirp', 'imvia'))),
                               n_single_pupil_images=int(sum(v['n'] for d, v in r['per_device'].items() if d not in ('mrnirp', 'imvia'))))
                     for det, r in res['detectors'].items()}
    res['inputs_pooled'] = [C.rel(f) for f in files]; res['extra'] = [C.rel(x) for x in a.extra]
    tag = f'_{a.tag}' if a.tag else ''
    C.save_json(C.OUT / f'real_curve_v5{tag}.json', res)
    for det, r in res['detectors'].items():
        print('==', det, res['totals'][det])
        for k, v in r['per_device'].items(): print('  ', k, v)
        for b in r['bins']: print('   ', b['px'], 'n', b['n'], 'cl', b['clusters'], 'obs', b['observed'], b['ci95'], 'sweep', b['sweep_predicted'], b['devices'])
    C.finish(f's2{tag}', __file__)


if __name__ == '__main__':
    main()
