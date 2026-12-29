"""POST HOC check (not pre-registered): does the controlled-sweep curve predict each external device's baseline accuracy?

  python -I scale_predict_check.py        (any python with numpy; reads result files only, runs no detector)
Predictor: accuracy-versus-scale-ratio curve of the single isotropic pass (H1) on the OpenEDS field-of-view sweep
(development data, metric 'error <= 0.1 x pupil diameter', the same rule as M1), interpolated linearly in log s and
held constant outside the swept range. s is recomputed per detector: s = D * s1 / d_src in that detector's own view.
Observed: per-image M1 of each detector's unchanged pipeline on the four external sets (paper/draft_v1/data/pooled_*.npz).
Writes research/prediction_check_20261202/prediction_check.json.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; R = ROOT / 'research'; OUT = R / 'prediction_check_20261202'
D3 = 43.925716400146484                                   # 3DeepVOG source scale, 320x240 view
# detector -> (sweep file, key, method, view width, view height, d_src, column in pooled_*.npz)
DET = {'3DeepVOG': ('v2_phase1_20261104/scale_sweep/sweep_results.json', 'original/openeds', 'H1', 320, 240, D3, 'H0'),
       'RITnet': ('v2_phase1_20261104/scale_sweep/sweep_results_ritnet.json', 'ritnet/openeds', 'H1', 640, 480, 56.2, 'ritnet_H0'),
       'PuRe': ('v2_phase1_20261104/pure_baseline/pure_results.json', 'openeds', 'pure_any', 320, 240, 47.3, 'pure')}
OPENEDS = (640, 400)                                      # H, W
BINS = [0.0, 0.3, 0.45, 0.6, 0.8, 1.25, 10.0]


def J(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def curve(det):
    f, key, m, vw, vh, d, _ = DET[det]; j = J(R / f); e = (j['sweep'] if det == 'PuRe' else j)[key]
    px = np.array(J(R / DET['3DeepVOG'][0])['original/openeds']['pupil_px'])          # native OpenEDS pupil px per condition
    fov = [i for i, c in enumerate(e['conds']) if c.startswith('fov')]; s1 = min(vw / OPENEDS[1], vh / OPENEDS[0])
    return px[fov] * s1 / d, np.array(e[m]['rel10'])[fov]


def predict(s, cs, ca): return np.interp(np.log(np.clip(s, cs[0], cs[-1])), np.log(cs), ca)


def main():
    OUT.mkdir(exist_ok=True); res = dict(note='POST HOC; development-sweep curve applied to the external sets; not a pre-registered test', curves={}, devices={}, bins={})
    for det, (_, _, _, vw, vh, d, col) in DET.items():
        cs, ca = curve(det); res['curves'][det] = dict(s=[round(float(v), 3) for v in cs], acc=[float(v) for v in ca]); k = (vw / 320) * D3 / d      # s_det = k * s_3DeepVOG
        print(f'\n== {det}: sweep curve  ' + '  '.join(f's={a:.2f}:{b:.0f}%' for a, b in zip(cs, ca)))
        allp, allo, alls = [], [], []
        for ds in ['pupilext', 'aria', 'spectrosense', 'apure']:
            z = np.load(ROOT / 'paper' / 'draft_v1' / 'data' / f'pooled_{ds}.npz')
            if col not in z.files: continue
            v = z['vis']; s = z['s'][v] * k; o = z[col][v].astype(float) * 100; p = predict(s, cs, ca)
            res['devices'][f'{det}|{ds}'] = dict(n=int(v.sum()), s_median=round(float(np.median(s)), 3), predicted=round(float(p.mean()), 1), observed=round(float(o.mean()), 1))
            print(f'  {ds:13s} n={v.sum():3d}  median s={np.median(s):.2f}   predicted {p.mean():5.1f}%   observed {o.mean():5.1f}%   difference {o.mean() - p.mean():+5.1f}')
            allp.append(p); allo.append(o); alls.append(s)
        p, o, s = map(np.concatenate, (allp, allo, alls)); print('  by scale ratio (all devices pooled):')
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = (s >= lo) & (s < hi)
            if m.sum() < 5: continue
            res['bins'][f'{det}|{lo}-{hi}'] = dict(n=int(m.sum()), predicted=round(float(p[m].mean()), 1), observed=round(float(o[m].mean()), 1))
            print(f'    s {lo:4.2f}-{hi:5.2f}  n={m.sum():4d}   predicted {p[m].mean():5.1f}%   observed {o[m].mean():5.1f}%   difference {o[m].mean() - p[m].mean():+5.1f}')
        res['devices'][f'{det}|per_image_mae_of_bins'] = None
    (OUT / 'prediction_check.json').write_text(json.dumps(res, indent=1), encoding='utf8')


if __name__ == '__main__':
    main()
