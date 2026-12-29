"""Step 3 (POST HOC). Analysis P (EllSeg weights on whole frames; criteria in elevation_20261207/P_ellseg/协议_P.md) re-scored
without the self-recorded cameras.

Statistics are copied from work_tools/p_eval.py (bins, paired cluster bootstrap 2,000, default_rng(20261208) consumed in the order
all -> openeds -> riteyes, criteria P1-P4). The same function first reproduces elevation_20261207/P_ellseg/results_P.json from the
six v4 devices (must match exactly), then runs:
  v5_public5 : PupilEXT, Aria, Aria-2, SpectroSense, APURE (all three weight sets; frozen P_ellseg npz) - same image sets as v4 minus own
  v5_public7 : the five above + MR-NIRP + IMVIA (all-sets weights only; whole-frame 'ellseg_all:whole:H0' of the frozen test
               predictions, same letterbox and read-out; unit = frame, see s1). Reference = frozen 'base:whole:H0'.
Each run starts its own default_rng(20261208).

  C:\\scale_rt\\python\\python.exe -I s3_p_v5.py
Writes out/results_P_v5.json, out/check_results_P_v4_reproduced.json, out/manifest_s3.json.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np

REF = ['ok__original_whole_H0', 'ok__original_H0', 'ok__H0']; EDGES = [0, 6, 8, 10, 13, 16, 20, 26, 34, 44, 60, 200]


def src(dev, w):
    if dev in ('mrnirp', 'imvia'):
        assert w == 'all'; return C.OUT / f'P_{dev}_{w}.npz', C.OUT / f'pooled_{dev}.npz'
    return C.PDIR / f'{dev}_{w}.npz', C.A1 / f'pooled_{dev}.npz'


def score(devs, weights, seed=20261208):
    res = {}; rng = np.random.default_rng(seed); extra = {}
    for w in weights:
        P, O, R, RA, Cl, DV = [], [], [], [], [], []; fpos = {}
        for dev in devs:
            pz, az = src(dev, w); z = C.load_npz(pz); a = C.load_npz(az); v = z['vis'].astype(bool); assert (v == a['vis'].astype(bool)).all(), dev
            assert np.allclose(z['footprint'][v], a['footprint'][v], rtol=.02), dev
            c = next(k for k in REF if k in a.files)
            P.append(z['footprint'][v]); O.append(z['ok'][v].astype(float)); R.append(a[c][v].astype(float)); RA.append(z['ratio'][v])
            Cl.append(np.char.add(np.char.add(z['device'][v].astype(str), ':'), z['cluster'][v].astype(str))); DV.append(z['device'][v].astype(str))
            fpos[dev] = dict(no_visible_pupil=int((~v).sum()), reported=int((z['found'] & ~v).sum()))
        P, O, R, RA, Cl, DV = map(np.concatenate, (P, O, R, RA, Cl, DV)); bins = []
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            m = (P >= lo) & (P < hi)
            if m.sum() < 10: continue
            u = np.unique(Cl[m]); idx = [np.where(m & (Cl == c))[0] for c in u]; bs = []
            for _ in range(2000):
                ii = np.concatenate([idx[p] for p in rng.integers(0, len(u), len(u))]); bs.append((O[ii].mean(), O[ii].mean() - R[ii].mean()))
            bs = np.array(bs) * 100; r = RA[m]; fin = np.isfinite(r)
            bins.append(dict(px=f'{lo}-{hi}', n=int(m.sum()), clusters=int(len(u)), devices={x: int((m & (DV == x)).sum()) for x in np.unique(DV[m])},
                             ellseg=round(float(O[m].mean() * 100), 1), ellseg_ci=[round(float(q), 1) for q in np.percentile(bs[:, 0], [2.5, 97.5])],
                             deepvog=round(float(R[m].mean() * 100), 1), diff=round(float((O[m].mean() - R[m].mean()) * 100), 1),
                             diff_ci=[round(float(q), 1) for q in np.percentile(bs[:, 1], [2.5, 97.5])],
                             diam_ratio_median=round(float(np.median(r[fin])), 3) if fin.sum() >= 10 else None,
                             diam_within10=round(float((np.abs(r - 1) <= .1).mean() * 100), 1)))
        per_dev = {x: dict(n=int((DV == x).sum()), footprint_median=round(float(np.median(P[DV == x])), 1), ellseg=round(float(O[DV == x].mean() * 100), 1),
                           deepvog=round(float(R[DV == x].mean() * 100), 1)) for x in np.unique(DV)}
        res[w] = dict(n=int(len(P)), bins=bins, per_device=per_dev)
        lt8 = P < 8
        extra[w] = dict(below_8px=dict(n=int(lt8.sum()), ellseg_correct=int(O[lt8].sum()), deepvog_correct=int(R[lt8].sum())),
                        false_reports_no_visible_pupil=dict(per_device=fpos, total_reported=sum(d['reported'] for d in fpos.values()),
                                                            total_images=sum(d['no_visible_pupil'] for d in fpos.values())))
    B = {b['px']: b for b in res['all']['bins']}
    g = lambda k, f: B[k][f] if k in B else None
    crit = dict(P1=dict(bin_10_13=g('10-13', 'ellseg'), met=bool('10-13' in B and B['10-13']['ellseg'] >= 60)),
                P2=dict(bin_8_10_diff=g('8-10', 'diff'), ci=g('8-10', 'diff_ci'), met=bool('8-10' in B and B['8-10']['diff'] >= 30 and B['8-10']['diff_ci'][0] > 0)),
                P3=dict(diffs={k: b['diff'] for k, b in B.items() if int(k.split('-')[0]) >= 16 and b['n'] >= 30},
                        met=bool(all(b['diff'] >= -5 for k, b in B.items() if int(k.split('-')[0]) >= 16 and b['n'] >= 30))),
                P4=dict(ratios={k: b['diam_ratio_median'] for k, b in B.items() if int(k.split('-')[0]) >= 20 and b['n'] >= 30},
                        met=bool(all(b['diam_ratio_median'] is not None and .9 <= b['diam_ratio_median'] <= 1.1 for k, b in B.items() if int(k.split('-')[0]) >= 20 and b['n'] >= 30))))
    res['criteria'] = crit
    return res, extra


def show(tag, res, extra):
    print('=====', tag)
    for w in [k for k in res if k != 'criteria']:
        print('==', w, 'n', res[w]['n'])
        for k, v in res[w]['per_device'].items(): print('  ', k, v)
        for b in res[w]['bins']: print('   ', b['px'], 'n', b['n'], 'cl', b['clusters'], 'EllSeg', b['ellseg'], b['ellseg_ci'], '3DeepVOG', b['deepvog'], 'diff', b['diff'], b['diff_ci'], 'ratio', b['diam_ratio_median'], 'w10', b['diam_within10'], b['devices'])
        print('   extra', extra[w])
    print('criteria', res['criteria'])


def main():
    # 1) reproduce v4 results_P.json
    v4 = C.load_json(C.PDIR / 'results_P.json'); rep, rep_extra = score(['own', 'aria2', 'spectrosense', 'aria', 'pupilext', 'apure'], ['all', 'openeds', 'riteyes'])
    same = all(rep[k] == v4[k] for k in ('all', 'openeds', 'riteyes', 'criteria'))
    C.save_json(C.OUT / 'check_results_P_v4_reproduced.json', dict(identical_to_v4_results_P_json=bool(same), reproduced=rep, extra=rep_extra))
    assert same, 'v4 P not reproduced: stop'
    print('v4 results_P.json reproduced exactly; v4 extra:', rep_extra['all'])
    # 2) v5
    out = dict(note='POST HOC re-scoring of P (criteria of 协议_P.md, written 2026-12-08) without the self-recorded cameras. The images had been '
                    'scored before and the P results with own cameras were known; this is not a new test. MR-NIRP/IMVIA units are frames '
                    '(>=1 visible eye; M1 within 0.1 x major of either visible eye; diameter ratio against the nearest visible eye).')
    r5, e5 = score(['aria2', 'spectrosense', 'aria', 'pupilext', 'apure'], ['all', 'openeds', 'riteyes']); show('v5_public5', r5, e5)
    r7, e7 = score(['aria2', 'spectrosense', 'aria', 'pupilext', 'apure', 'mrnirp', 'imvia'], ['all']); show('v5_public7', r7, e7)
    out.update(v5_public5=dict(results=r5, extra=e5), v5_public7=dict(results=r7, extra=e7), v4_reproduced_extra=rep_extra)
    C.save_json(C.OUT / 'results_P_v5.json', out)
    C.finish('s3', __file__)


if __name__ == '__main__':
    main()
