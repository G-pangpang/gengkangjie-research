"""Evaluate the pre-registered TEST hypotheses (research/amodal_occlusion_20261104/test_hypotheses.json).
Reads only test/test_results.json and deep_eval_test.json (both produced once after final_freeze.json). No inference.
Writes test/test_report.json and test/test_report.md.
"""
import sys, json
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parents[1] / 'research/amodal_occlusion_20261104'
CATS = ['clean', 'mid', 'touch', 'state5']
ARMS = ['modal', 'cond', 'cond_clean', 'tts', 'tts_couple', 'tts_only', 'synth', 'tts_synth', 'ellseg_clean', 'ellseg_tts']
BINS = ['d1-2', 'd3-6', 'd7-15']

def main():
    R = json.loads((OUT / 'test/test_results.json').read_text(encoding='utf8'))
    D = json.loads((OUT / 'deep_eval_test.json').read_text(encoding='utf8')) if (OUT / 'deep_eval_test.json').exists() else {}
    run = lambda a, s: R.get(f'{a}_s{s}')
    def m(r, c, k): return r[c]['macro'][k]
    def subj(r, c, k='C5'): return {t: v[k] for t, v in r[c]['subjects'].items()}
    def paired(a, b):
        d = []
        for s in [0, 1, 2]:
            x, y = run(a, s), run(b, s)
            if x is None or y is None: continue
            sx, sy = subj(x, 'state5'), subj(y, 'state5')
            d.append(dict(seed=s, state5_C5=m(x, 'state5', 'C5') - m(y, 'state5', 'C5'), state5_absdiam=m(x, 'state5', 'absdiam') - m(y, 'state5', 'absdiam'),
                          touch_C5=m(x, 'touch', 'C5') - m(y, 'touch', 'C5'), clean_C5=m(x, 'clean', 'C5') - m(y, 'clean', 'C5'),
                          subj={t: sx[t] - sy[t] for t in sx if t in sy}))
        if not d: return None
        subj_mean = {t: float(np.mean([x['subj'][t] for x in d if t in x['subj']])) for t in d[0]['subj']}
        return dict(n_seeds=len(d), per_seed=d, state5_C5=float(np.mean([x['state5_C5'] for x in d])), state5_absdiam=float(np.mean([x['state5_absdiam'] for x in d])),
                    touch_C5=float(np.mean([x['touch_C5'] for x in d])), clean_C5=float(np.mean([x['clean_C5'] for x in d])),
                    seeds_pos=int(sum(x['state5_C5'] > 0 for x in d)), subj_mean=subj_mean, subj_pos=int(sum(v > 0 for v in subj_mean.values())), n_subj=len(subj_mean),
                    subj_need=int(np.ceil(2 * len(subj_mean) / 3)))
    H = {}
    p = paired('tts', 'cond')
    H['H1_tts_vs_cond'] = dict(pass_=bool(p and p['n_seeds'] == 3 and p['state5_C5'] >= 5 and p['state5_absdiam'] < 0 and p['seeds_pos'] >= 2 and p['subj_pos'] >= p['subj_need'] and p['clean_C5'] >= -1), **(p or {}))
    p = paired('tts', 'synth')
    H['H2_tts_vs_synth'] = dict(pass_=bool(p and p['n_seeds'] == 3 and p['state5_C5'] > 0 and p['state5_absdiam'] < 0 and p['seeds_pos'] >= 2 and p['subj_pos'] >= p['subj_need']), **(p or {}))
    zs = R['ellseg_all_zeroshot']; tt = [run('tts', s) for s in [0, 1, 2]]
    tC5 = float(np.mean([m(r, 'state5', 'C5') for r in tt])); tD = float(np.mean([m(r, 'state5', 'absdiam') for r in tt]))
    zsub = subj(zs, 'state5'); tsub = {t: float(np.mean([subj(r, 'state5')[t] for r in tt])) for t in zsub}
    npos = int(sum(tsub[t] > zsub[t] for t in zsub))
    H['H3_tts_vs_ellseg_zeroshot'] = dict(pass_=bool(tC5 > m(zs, 'state5', 'C5') and tD < m(zs, 'state5', 'absdiam') and npos >= int(np.ceil(2 * len(zsub) / 3))), tts_state5_C5=tC5, zs_state5_C5=m(zs, 'state5', 'C5'),
                                          tts_state5_absdiam=tD, zs_state5_absdiam=m(zs, 'state5', 'absdiam'), subj_pos=npos, n_subj=len(zsub))
    p = paired('ellseg_tts', 'ellseg_clean')
    H['H4_ellseg_tts_vs_ellseg_clean'] = dict(pass_=bool(p and p['n_seeds'] == 3 and p['state5_C5'] > 0 and p['state5_absdiam'] < 0 and p['seeds_pos'] >= 2), **(p or {}))
    need = [f'{a}_s{s}' for a in ['tts', 'tts_couple', 'tts_only', 'synth'] for s in [0, 1, 2]] + ['ellseg_all_zeroshot']
    if D and not all(k in D for k in need):
        H['H5_deep_coupling'] = H['H6_deep_completion'] = H['H7_deep_vis_tradeoff'] = 'incomplete: missing ' + ', '.join(k for k in need if k not in D)
    elif D:
        dd = lambda a, s, b: D[f'{a}_s{s}'][f'state5_{b}']['absdiam_med_macro']
        def deep_lower(a, ref):
            h = {}
            for b in ['d3-6', 'd7-15']:
                diff = [dd(a, s, b) - dd(ref, s, b) for s in [0, 1, 2]]
                h[b] = dict(per_seed=diff, mean=float(np.mean(diff)), seeds_lower=int(sum(x < 0 for x in diff)))
            return dict(pass_=bool(all(h[b]['mean'] < 0 and h[b]['seeds_lower'] >= 2 for b in h)), **h)
        H['H5_deep_coupling'] = deep_lower('tts_couple', 'tts')
        H['H7_deep_vis_tradeoff'] = deep_lower('tts_only', 'tts')
        h6 = {}
        for b in ['d3-6', 'd7-15']:
            t = float(np.mean([dd('tts', s, b) for s in [0, 1, 2]])); sy = float(np.mean([dd('synth', s, b) for s in [0, 1, 2]]))
            z = D['ellseg_all_zeroshot'][f'state5_{b}']['absdiam_med_macro']; h6[b] = dict(tts=t, synth=sy, ellseg_zeroshot=z, ok=bool(t < sy and t < z))
        H['H6_deep_completion'] = dict(pass_=bool(all(v['ok'] for v in h6.values())), **h6)
    desc = {k: paired(*k.split('|')) for k in ['tts_only|tts', 'tts_synth|tts', 'tts_couple|tts', 'cond_clean|cond', 'modal|cond']}
    # tables
    L = ['| arm | n | ' + ' | '.join(f'{c} C5' for c in CATS) + ' | state5 C10 | state5 med px | state5 abs diam % | state5 diam bias % | clean abs diam % |', '|' + '---|' * 11]
    summ = {}
    for a in ARMS:
        rs = [run(a, s) for s in [0, 1, 2] if run(a, s)]
        if not rs: continue
        f = lambda c, k: (float(np.mean([m(r, c, k) for r in rs])), float(np.std([m(r, c, k) for r in rs])))
        summ[a] = {c: {k: f(c, k) for k in ['C2', 'C5', 'C10', 'med', 'absdiam', 'diam_bias']} for c in CATS}
        L.append('| ' + ' | '.join([a, str(len(rs))] + ['%.1f±%.1f' % f(c, 'C5') for c in CATS] + ['%.1f' % f('state5', 'C10')[0], '%.1f' % f('state5', 'med')[0], '%.1f±%.1f' % f('state5', 'absdiam'), '%.1f' % f('state5', 'diam_bias')[0], '%.1f' % f('clean', 'absdiam')[0]]) + ' |')
    for k in ['label_modal', 'ellseg_all_zeroshot']:
        r = R[k]; L.append('| ' + ' | '.join([k, '-'] + ['%.1f' % m(r, c, 'C5') for c in CATS] + ['%.1f' % m(r, 'state5', 'C10'), '%.1f' % m(r, 'state5', 'med'), '%.1f' % m(r, 'state5', 'absdiam'), '%.1f' % m(r, 'state5', 'diam_bias'), '%.1f' % m(r, 'clean', 'absdiam')]) + ' |')
    if D:
        L += ['', '| deep state5 median abs diam % | ' + ' | '.join(BINS) + ' |', '|---|---|---|---|']
        for a in ARMS:
            ks = [f'{a}_s{s}' for s in [0, 1, 2] if f'{a}_s{s}' in D]
            if ks: L.append('| ' + ' | '.join([a] + ['%.1f' % np.mean([D[k][f'state5_{b}']['absdiam_med_macro'] for k in ks]) for b in BINS]) + ' |')
        for k in ['label_modal', 'ellseg_all_zeroshot']:
            L.append('| ' + ' | '.join([k] + ['%.1f' % D[k][f'state5_{b}']['absdiam_med_macro'] for b in BINS]) + ' |')
        L.append('| reference floor: label vs interpolated label on clean frames (span 2/5/10) | ' + ' | '.join('%.1f' % D['label_modal'][f'floor_clean_span{d}']['absdiam_med_macro'] for d in (2, 5, 10)) + ' |')
        L.append('| n frames (state5 bins) | ' + ' | '.join(str(D['label_modal'][f'state5_{b}']['n']) for b in BINS) + ' |')
    L += ['', 'TEST frame counts: ' + json.dumps(R.get('counts')), '', '## Hypotheses', '```', json.dumps(H, indent=1, default=float), '```', '## Descriptive paired deltas (A - B, seed mean)', '```',
          json.dumps({k: (None if v is None else {kk: v[kk] for kk in ['state5_C5', 'state5_absdiam', 'touch_C5', 'clean_C5', 'seeds_pos', 'subj_pos']}) for k, v in desc.items()}, indent=1, default=float), '```']
    (OUT / 'test/test_report.json').write_text(json.dumps(dict(hypotheses=H, descriptive=desc, summary=summ), indent=1, default=float), encoding='utf8')
    (OUT / 'test/test_report.md').write_text('\n'.join(L), encoding='utf8'); print('\n'.join(L))

if __name__ == '__main__':
    main()
