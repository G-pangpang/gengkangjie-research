"""POST HOC, descriptive (2026-11-08): the frozen TTS + synthetic arm (tts_synth, registered as descriptive-only before TEST in
test_hypotheses.json and in dkocc_hypotheses.json) across all references. No inference, no model, no threshold changes:
reads saved results only (stats_main.json, deep_rev.json, ltb/test_results.json, dkocc/dkocc_results.json, dkocc meta).
Question asked after the revision results were known: is the combination close to the best arm under both references?
Writes revision_20261107/tts_synth_descriptive.json."""
import sys, json, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_common as C

def pair(A, B, alt='less'):
    subs = sorted(set(A) & set(B)); d = [A[s] - B[s] for s in subs]
    st = C.paired_inference(d, alt); st['A_macro'] = float(np.mean([A[s] for s in subs])); st['B_macro'] = float(np.mean([B[s] for s in subs])); st['subjects'] = subs
    return st

def main():
    out = dict(note='POST HOC and descriptive. tts_synth was frozen before TEST (final_freeze.json) and listed as descriptive-only for TEST and DK-Occ. '
                    'This summary was requested after all revision results were known; it changes no registered decision.')
    # 1. real heavily occluded TEST frames, neighbouring-frame reference (seed means per subject)
    S = json.loads((C.REV / 'stats_main.json').read_text(encoding='utf8')); A5 = S['arms_state5']
    get = lambda a, q: {s: v[q] for s, v in A5[a].items() if isinstance(v, dict) and q in v}
    out['real'] = {f'tts_synth_vs_{b}': {q: pair(get('tts_synth', q), get(b, q), 'less' if q == 'absdiam' else 'greater') for q in ['absdiam', 'C5']} for b in ['tts', 'synth']}
    out['real']['registered_descriptive_tts_synth_vs_tts'] = S['descriptive']['tts_synth|tts']
    # 2. deep occlusion, interpolated reference
    Dp = json.loads((C.REV / 'deep_rev.json').read_text(encoding='utf8'))['arms']
    out['deep'] = {a: {b: dict(macro=Dp[a][b]['macro'], ci_t=Dp[a][b]['ci_t']) for b in Dp[a]} for a in ['tts', 'tts_synth', 'synth']}
    # 3. lid-transplant composites (heavy), per seed and per subject
    R = json.loads((C.REV / 'ltb/test_results.json').read_text(encoding='utf8'))['runs']
    def ltb(a, q='absdiam', i=None):
        ks = [f'{a}_s{s}' for s in range(3)] if i is None else [f'{a}_s{i}']
        subs = sorted(set.intersection(*[set(R[k]['heavy']) for k in ks])); return {s: float(np.mean([R[k]['heavy'][s][q] for k in ks])) for s in subs}
    out['ltb'] = {}
    for b in ['synth', 'tts', 'paste']:
        st = {q: pair(ltb('tts_synth', q), ltb(b, q), 'less' if q == 'absdiam' else 'greater') for q in ['absdiam', 'C5']}
        st['absdiam']['per_seed'] = [float(np.mean(list(ltb('tts_synth', 'absdiam', i).values())) - np.mean(list(ltb(b, 'absdiam', i).values()))) for i in range(3)]
        out['ltb'][f'tts_synth_vs_{b}'] = st
    # 4. DK-Occ (registered scoring), unit level, seed means
    K = json.loads((C.OUT / 'dkocc/dkocc_results.json').read_text(encoding='utf8'))
    units = sorted(set.intersection(*[set(K[f'tts_s{s}']['occ']['subjects']) for s in range(3)]))
    mz = np.load(C.ROOT / 'data/cache/dkocc/meta.npz'); m = {k: mz[k] for k in ['hw', 'ref', 'subject', 'kind']}
    P = json.loads((C.OUT / 'dkocc/posthoc.json').read_text(encoding='utf8')); p5 = P['pupil_size']['ire_train_clean_radius_px640']['p5']
    rr = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * (640 / m['hw'][:, 0])
    rad = {u: float(np.median(rr[(m['subject'] == u) & (m['kind'] == 'clean')])) for u in units}
    small = [u for u in units if rad[u] < p5]; inr = [u for u in units if rad[u] >= p5]
    def unit(a, cat='occ', q='absdiam'):
        return {u: float(np.mean([K[f'{a}_s{s}'][cat]['subjects'][u][q] for s in range(3)])) for u in units if all(u in K[f'{a}_s{s}'][cat]['subjects'] for s in range(3))}
    dk = {}
    for a in ['tts', 'synth', 'tts_synth']:
        U = unit(a); dk[a] = dict(occ=float(np.mean(list(U.values()))), small=float(np.mean([U[u] for u in small])), in_range=float(np.mean([U[u] for u in inr])),
                                  occ_50plus=float(np.mean(list(unit(a, 'occ_50plus').values()))), clean_C5=float(np.mean(list(unit(a, 'clean', 'C5').values()))))
    for b in ['tts', 'synth']:
        A_, B_ = unit('tts_synth'), unit(b); us = sorted(set(A_) & set(B_)); d = [A_[u] - B_[u] for u in us]
        dk[f'tts_synth_vs_{b}'] = dict(mean=float(np.mean(d)), units_tts_synth_lower=f'{sum(x < 0 for x in d)}/{len(d)}',
                                       per_seed=[float(K[f'tts_synth_s{s}']['occ']['macro']['absdiam'] - K[f'{b}_s{s}']['occ']['macro']['absdiam']) for s in range(3)])
    dk['n_small'] = len(small); dk['n_in_range'] = len(inr); out['dkocc'] = dk
    C.jdump(out, C.REV / 'tts_synth_descriptive.json')
    sh = lambda st: dict(A=round(st['A_macro'], 2), B=round(st['B_macro'], 2), mean=round(st['mean'], 2), ci=[round(x, 2) for x in st['ci_t']], fav=f"{st['n_favour']}/{st['n']}")
    for k in ['real', 'ltb']:
        for c, v in out[k].items():
            if c.startswith('tts_synth_vs'): print(k, c, {q: sh(v[q]) for q in ['absdiam', 'C5']}, 'seeds', [round(x, 2) for x in v['absdiam'].get('per_seed', [])])
    print('deep', {a: {b: round(v['macro'], 2) for b, v in d.items()} for a, d in out['deep'].items()})
    print('dk', json.dumps({k: (v if not isinstance(v, dict) else {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items()}) for k, v in dk.items()}))

if __name__ == '__main__':
    main()
