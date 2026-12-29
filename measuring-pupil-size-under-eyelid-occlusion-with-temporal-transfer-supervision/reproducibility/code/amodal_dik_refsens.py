"""Direction One: POST-HOC reference-robustness sensitivity analysis for DK-Occ (exploratory; pre-registered K1-K7 unchanged).
Uses per-frame predictions (dkocc/preds/, from amodal_dik_dump.py) and the TEyeD pupil ellipses. References for occluded frames:
  R0  registered: TEyeD ellipse of the nearest clean frame (gap +1, -1, +2, -2)            [= meta 'ref', as in dkocc_results.json]
  R2  two-sided: mean radius of the nearest clean frame before AND after, each within 3 frames (frames lacking a side dropped)
  R2s stable two-sided: R2 frames whose before/after clean radii agree within 10%
Metric: median |relative diameter error| per subject (>=10 frames), subject macro, seed mean; also split by subject pupil radius
(below / at-or-above IRE-train p5 from dkocc/posthoc.json). Output: research/.../dkocc/refsens.json (+ printed tables)
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
from amodal_dik_eval import C
from teyed_label_audit import read
D = M.OUT / 'dkocc'; PD = D / 'preds'; ANN = M.ROOT / 'data/cache/teyed_peek/Dikablis/ANNOTATIONS'
ARMS = ['modal', 'cond', 'tts', 'tts_only', 'tts_couple', 'synth', 'tts_synth', 'ellseg_clean', 'ellseg_tts']
SHOW = ['modal', 'cond', 'tts', 'tts_only', 'synth', 'ellseg_clean', 'ellseg_tts', 'ellseg_zeroshot', 'teyed_label']

def main():
    mz = np.load(C / 'meta.npz'); m = {k: mz[k] for k in mz.files}; N = len(m['rec']); s = 640 / m['hw'][:, 0]
    occ = m['kind'] == 'occ'; rb = np.full(N, np.nan); ra = np.full(N, np.nan)
    for rec in np.unique(m['rec'][occ]):
        st = str(ANN / f'{rec}.mp4'); E = np.array([r[1:6] for r in read(st + 'pupil_eli.txt')]); cl = np.load(D / f'{rec}.npz')['clean']; rad = np.sqrt(E[:, 3] * E[:, 4]) / 2
        for k in np.where(occ & (m['rec'] == rec))[0]:
            i = int(m['frame'][k])
            for g in (1, 2, 3):
                if np.isnan(rb[k]) and 0 <= i - g < len(cl) and cl[i - g]: rb[k] = rad[i - g]
                if np.isnan(ra[k]) and 0 <= i + g < len(cl) and cl[i + g]: ra[k] = rad[i + g]
    r0 = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]); r2 = (rb + ra) / 2; both = occ & np.isfinite(r2); stable = both & (np.abs(rb / ra - 1) <= 0.10)
    REF = {'R0_registered': (r0, occ), 'R2_two_sided': (r2, both), 'R2s_stable_two_sided': (r2, stable)}
    lab_r = np.sqrt(m['label'][:, 2] * m['label'][:, 3])
    preds = {p.stem: np.load(p) for p in PD.glob('*.npy')}
    PR = {a: [np.exp(preds[f'{a}_s{i}'][:, 2]) / s for i in range(3)] for a in ARMS}; PR['ellseg_zeroshot'] = [np.exp(preds['ellseg_all_zeroshot'][:, 2]) / s]; PR['teyed_label'] = [lab_r]
    P = json.loads((D / 'posthoc.json').read_text(encoding='utf8')); p5 = P['pupil_size']['ire_train_clean_radius_px640']['p5']
    srad = {str(t): float(np.median((r0 * s)[(m['subject'] == t) & (m['kind'] == 'clean')])) for t in np.unique(m['subject']) if ((m['subject'] == t) & (m['kind'] == 'clean')).any()}
    def macro(rpred, rref, mask, subjects):
        de = np.abs(rpred / rref - 1) * 100; per = {}
        for t in subjects:
            k = mask & (m['subject'] == t)
            if k.sum() >= 10: per[t] = float(np.median(de[k]))
        return per
    out = dict(note='POST-HOC / exploratory; K1-K7 in dkocc_report.json unchanged', frames={n: int(mk.sum()) for n, (_, mk) in REF.items()},
               two_sided_radius_disagreement_median_pct=float(np.median(np.abs(rb[both] / ra[both] - 1)) * 100), ire_p5=p5, results={})
    for rn, (rref, mask) in REF.items():
        subs = sorted({str(t) for t in np.unique(m['subject'][mask])}); res = {}
        for a in SHOW:
            pers = [macro(rp, rref, mask, subs) for rp in PR[a]]; com = sorted(set.intersection(*[set(p) for p in pers]))
            res[a] = {t: float(np.mean([p[t] for p in pers])) for t in com}
        common = sorted(set.intersection(*[set(v) for v in res.values()]))
        split = {'all': common, 'small_lt_p5': [t for t in common if srad[t] < p5], 'in_range_ge_p5': [t for t in common if srad[t] >= p5]}
        tab = {sn: dict(n_subjects=len(ts), absdiam={a: (float(np.mean([res[a][t] for t in ts])) if ts else None) for a in SHOW}) for sn, ts in split.items()}
        def rule(a, b, ts):
            nl = sum(res[a][t] < res[b][t] for t in ts); ma, mb = np.mean([res[a][t] for t in ts]), np.mean([res[b][t] for t in ts])
            return dict(a=float(ma), b=float(mb), subjects_lower=f'{nl}/{len(ts)}', meets_mean_and_subject_rule=bool(ma < mb and nl >= int(np.ceil(2 * len(ts) / 3))))
        cmp = {sn: {f'{a}_vs_{b}': rule(a, b, ts) for a, b in [('tts', 'cond'), ('tts', 'modal'), ('tts', 'synth'), ('tts', 'ellseg_zeroshot'), ('ellseg_tts', 'ellseg_clean')]} for sn, ts in split.items() if len(ts) >= 5}
        out['results'][rn] = dict(table=tab, comparisons=cmp)
    (D / 'refsens.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    print('frames', out['frames'], 'two-sided radius disagreement median %', round(out['two_sided_radius_disagreement_median_pct'], 2))
    print('| reference | subset | n | ' + ' | '.join(SHOW) + ' |')
    for rn, v in out['results'].items():
        for sn, t in v['table'].items(): print(f'| {rn} | {sn} | {t["n_subjects"]} | ' + ' | '.join(f'{t["absdiam"][a]:.1f}' if t['absdiam'][a] is not None else '-' for a in SHOW) + ' |')
    for rn, v in out['results'].items():
        print('\n', rn)
        for sn, c in v['comparisons'].items(): print(' ', sn, {k: (round(x['a'], 1), round(x['b'], 1), x['subjects_lower'], x['meets_mean_and_subject_rule']) for k, x in c.items()})

if __name__ == '__main__':
    main()
