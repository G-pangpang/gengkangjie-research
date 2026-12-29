"""Direction One: POST-HOC analysis of the one-shot DK-Occ evaluation (no model inference, pre-registered K1-K7 untouched).
Reads dkocc/dkocc_results.json, data/cache/dkocc/meta.npz and IRE train labels.
Questions: (1) where does tts fail (recording group / pupil size)? (2) do failing subjects have pupils smaller than the IRE training range?
Every decision rule re-applied here is EXPLORATORY (subsets chosen after seeing results) and does not replace K1-K7.
Output: research/amodal_occlusion_20261104/dkocc/posthoc.json (+ printed tables)
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
D = M.OUT / 'dkocc'; C = M.ROOT / 'data/cache/dkocc'
ARMS = ['modal', 'cond', 'tts', 'tts_only', 'tts_couple', 'synth', 'tts_synth', 'ellseg_clean', 'ellseg_tts']
SHOW = ['modal', 'cond', 'tts', 'tts_only', 'synth', 'ellseg_clean', 'ellseg_tts', 'ellseg_zeroshot', 'teyed_label']

def main():
    R = json.loads((D / 'dkocc_results.json').read_text(encoding='utf8')); mz = np.load(C / 'meta.npz'); m = {k: mz[k] for k in mz.files}
    s = 640 / m['hw'][:, 0]; rr = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * s   # reference radius in 640x480-equivalent px (= model output frame)
    subj = {}
    for t in np.unique(m['subject']):
        k = (m['subject'] == t) & (m['kind'] == 'clean')
        if k.any(): subj[str(t)] = dict(r=float(np.median(rr[k])), g=str(t).rsplit('_', 1)[0])
    def arm(a, q, cat='occ'):
        out = {}
        for t in subj:
            v = [R[f'{a}_s{i}'][cat]['subjects'].get(t, {}).get(q) for i in range(3)]
            if all(x is not None for x in v): out[t] = float(np.mean(v))
        return out
    A = {a: dict(absdiam=arm(a, 'absdiam'), bias=arm(a, 'bias'), clean_bias=arm(a, 'bias', 'clean')) for a in ARMS}
    for nm, key in [('ellseg_zeroshot', 'ellseg_all_zeroshot'), ('teyed_label', 'teyed_label')]:
        z = R[key]['occ']['subjects']; c = R[key]['clean']['subjects']
        A[nm] = dict(absdiam={t: v['absdiam'] for t, v in z.items()}, bias={t: v['bias'] for t, v in z.items()}, clean_bias={t: v['bias'] for t, v in c.items()})
    T = sorted(set(A['tts']['absdiam']) & set(subj))

    # IRE training pupil size: official pupil-landmark ellipse on clean frames, 640x480 px (training aug scale 0.85-1.15 on top)
    ds = M.Frames('train', False); idx = np.where((ds.cat == 0) & ds.valid)[0]; idx = np.random.default_rng(0).choice(idx, min(5000, len(idx)), replace=False)
    ire_r = np.array([np.sqrt(np.prod(M.fit5(ds.m['landmarks'][j][20:28])[2:4])) for j in idx])
    ire = {f'p{p}': float(np.percentile(ire_r, p)) for p in [1, 5, 25, 50, 75, 95, 99]}
    dk_r = np.array([subj[t]['r'] for t in T])
    size = dict(ire_train_clean_radius_px640=ire, dk_subject_radius_px640={f'p{p}': float(np.percentile(dk_r, p)) for p in [5, 25, 50, 75, 95]},
                dk_subjects_below_ire_p1=int((dk_r < ire['p1']).sum()), dk_subjects_below_ire_p5=int((dk_r < ire['p5']).sum()), n=len(T))

    def mean_over(a, q, ts): v = [A[a][q][t] for t in ts if t in A[a][q]]; return float(np.mean(v)) if v else None
    groups = sorted({subj[t]['g'] for t in T}); G = {}
    for g in groups:
        ts = [t for t in T if subj[t]['g'] == g]
        rho, p = spearmanr([subj[t]['r'] for t in ts], [A['tts']['bias'][t] for t in ts]) if len(ts) >= 8 else (float('nan'), float('nan'))
        G[g] = dict(n_subjects=len(ts), n_occ_frames=int(((m['kind'] == 'occ') & np.isin(m['subject'], ts)).sum()), radius_median=float(np.median([subj[t]['r'] for t in ts])),
                    absdiam={a: mean_over(a, 'absdiam', ts) for a in SHOW}, bias={a: mean_over(a, 'bias', ts) for a in SHOW},
                    within_group_spearman_radius_vs_tts_bias=dict(rho=float(rho), p=float(p)))
    qs = np.percentile(dk_r, [25, 50, 75]); B = {}
    for i, (lo, hi) in enumerate(zip([-np.inf, *qs], [*qs, np.inf])):
        ts = [t for t in T if lo <= subj[t]['r'] < hi]
        B[f'Q{i + 1}'] = dict(radius_range=[float(min(subj[t]['r'] for t in ts)), float(max(subj[t]['r'] for t in ts))], n_subjects=len(ts),
                             groups={g: sum(subj[t]['g'] == g for t in ts) for g in groups},
                             absdiam={a: mean_over(a, 'absdiam', ts) for a in SHOW}, bias={a: mean_over(a, 'bias', ts) for a in SHOW},
                             clean_bias={a: mean_over(a, 'clean_bias', ts) for a in SHOW})

    def rule(a, b, ts):   # subject-level part of the K rule only (exploratory)
        ts = [t for t in ts if t in A[a]['absdiam'] and t in A[b]['absdiam']]; nl = sum(A[a]['absdiam'][t] < A[b]['absdiam'][t] for t in ts)
        ma, mb = mean_over(a, 'absdiam', ts), mean_over(b, 'absdiam', ts)
        return dict(a=ma, b=mb, subjects_lower=f'{nl}/{len(ts)}', meets_mean_and_subject_rule=bool(ma < mb and nl >= int(np.ceil(2 * len(ts) / 3))))
    subsets = {'all': T, 'radius_ge_ire_p5': [t for t in T if subj[t]['r'] >= ire['p5']], 'excl_DikablisSA': [t for t in T if subj[t]['g'] != 'DikablisSA']}
    pairs = [('tts', 'cond'), ('tts', 'modal'), ('tts', 'synth'), ('tts', 'ellseg_zeroshot'), ('ellseg_tts', 'ellseg_clean'), ('ellseg_tts', 'ellseg_zeroshot')]
    X = {sn: {f'{a}_vs_{b}': rule(a, b, ts) for a, b in pairs} for sn, ts in subsets.items()}
    rho_abs = spearmanr([subj[t]['r'] for t in T], [A['tts']['absdiam'][t] for t in T])

    out = dict(note='POST-HOC / exploratory; pre-registered K1-K7 decisions are in dkocc_report.json and are not changed by this file',
               pupil_size=size, by_group=G, by_radius_quartile=B, exploratory_rules=X,
               spearman_radius_vs_tts_absdiam=dict(rho=float(rho_abs[0]), p=float(rho_abs[1])))
    (D / 'posthoc.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    print(json.dumps(size, indent=1))
    hdr = '| ' + ' | '.join(['subset', 'n', 'r med'] + SHOW) + ' |'
    print('\nocc |diam| % by group'); print(hdr)
    for g, v in G.items(): print(f"| {g} | {v['n_subjects']} | {v['radius_median']:.1f} | " + ' | '.join(f"{v['absdiam'][a]:.1f}" for a in SHOW) + ' |')
    print('\nocc |diam| % by radius quartile'); print(hdr)
    for q, v in B.items(): print(f"| {q} {v['radius_range'][0]:.0f}-{v['radius_range'][1]:.0f} | {v['n_subjects']} | {v['groups']} | " + ' | '.join(f"{v['absdiam'][a]:.1f}" for a in SHOW) + ' |')
    print('\nsigned bias % by radius quartile'); print(hdr)
    for q, v in B.items(): print(f"| {q} | {v['n_subjects']} | | " + ' | '.join(f"{v['bias'][a]:+.1f}" for a in SHOW) + ' |')
    print('\nCLEAN-frame signed bias % by radius quartile'); print(hdr)
    for q, v in B.items(): print(f"| {q} | {v['n_subjects']} | | " + ' | '.join(f"{v['clean_bias'][a]:+.1f}" for a in SHOW) + ' |')
    print('\nwithin-group spearman radius vs tts bias', {g: v['within_group_spearman_radius_vs_tts_bias'] for g, v in G.items()})
    print('spearman radius vs tts absdiam', out['spearman_radius_vs_tts_absdiam'])
    print('\nexploratory rules'); print(json.dumps(X, indent=1))

if __name__ == '__main__':
    main()
