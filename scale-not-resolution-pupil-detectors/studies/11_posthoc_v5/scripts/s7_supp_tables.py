"""Step 7 (POST HOC helper for the v5 supplement). Numbers that the frozen result files do not store directly:
  - window analysis: per camera and detector, the share of valid windows whose reported diameter is within 10% of the annotation
    (misses count as failures; >= 10 valid windows), checked against results_A4.json for PupilEXT;
  - MR-NIRP and IMVIA: median per participant of the frame diameter D (mean of the visible eyes), checked for MR-NIRP against
    v4 supplement Table S14 (values typed below from the v4 table).
  C:\\scale_rt\\python\\python.exe -I s7_supp_tables.py      -> out/supp_tables_v5.json, out/manifest_s7.json
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np

V4_MR_MEDIAN_D = {'Subject3': 15.3, 'Subject4': 17.4, 'Subject5': 11.0, 'Subject6': 15.1, 'Subject7': 12.3, 'Subject8': 15.1, 'Subject9': 12.5, 'Subject11': 16.2,
                  'Subject12': 8.3, 'Subject13': 12.1, 'Subject14': 14.8, 'Subject15': 12.3, 'Subject17': 10.2, 'Subject18': 12.9, 'Subject19': 14.5}


def main():
    out = dict(note='POST HOC helper numbers for the v5 supplement (frozen data only)', windows={}, median_D={})
    A4j = C.load_json(C.A4 / 'results_A4.json')
    for det, stem in (('3DeepVOG', 'original'), ('RITnet', 'ritnet'), ('PuRe', 'pure')):
        out['windows'][det] = {}
        for cam in ('pupilext', 'mrnirp', 'imvia'):
            z = C.load_npz(C.A4 / f'pupilext_{stem}.npz') if cam == 'pupilext' else C.load_npz(C.WDIR / 'out' / f'{cam}_{stem}.npz')
            v, ra = z['valid'], z['ratio']
            w10 = [round(float(np.mean(np.abs(ra[:, i][v[:, i]] - 1) <= .1) * 100), 1) if v[:, i].sum() >= 10 else None for i in range(v.shape[1])]
            if cam == 'pupilext': assert w10 == A4j['results'][stem]['pupilext']['within10pct'], (det, w10)
            out['windows'][det][cam] = dict(T=[int(t) for t in z['T']], valid=v.sum(0).tolist(), within10=w10)
    for name in ('mrnirp', 'imvia'):
        t = C.public_test(name); inc = t['inc']
        md = {u: round(float(np.median(t['D'][inc & (t['subj'] == u)])), 1) for u in t['subjects'] if (inc & (t['subj'] == u)).any()}
        md['All'] = round(float(np.median(t['D'][inc])), 1)
        if name == 'mrnirp':
            assert all(abs(md[u] - V4_MR_MEDIAN_D[u]) < 1e-9 for u in V4_MR_MEDIAN_D), md
        out['median_D'][name] = md
        print(name, md)
    print({d: {c: v['within10'] for c, v in x.items()} for d, x in out['windows'].items()})
    C.save_json(C.OUT / 'supp_tables_v5.json', out); C.finish('s7', __file__)


if __name__ == '__main__':
    main()
