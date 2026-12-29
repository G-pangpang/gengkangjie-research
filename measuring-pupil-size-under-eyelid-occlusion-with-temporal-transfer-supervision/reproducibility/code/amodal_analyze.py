"""VAL analysis for the amodal study: per arm x seed (best & last), deltas vs cond, G1/G2 checks.
Reads runs/*/complete.json and val_{best,last}_pred.npz; never touches TEST.
Writes research/amodal_occlusion_20261104/val_analysis.json and val_analysis.md
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
OUT = M.OUT; CATS = ['clean', 'mid', 'touch', 'state5']
ALL_ARMS = list(M.ARMS) + ['synth', 'tts_synth', 'ellseg_clean', 'ellseg_tts']
PAIRS = [(a, r) for a in ['tts', 'tts_couple', 'cond_clean', 'cond_couple', 'tts_only', 'modal', 'synth', 'tts_synth'] for r in ['cond', 'tts', 'synth'] if a != r] + [('ellseg_tts', 'ellseg_clean')]

def load(arm, seed, cp):
    run = OUT / 'runs' / f'{arm}_s{seed}'
    if not (run / 'complete.json').exists(): return None
    d = np.load(run / f'val_{cp}_pred.npz'); return {k: d[k] for k in d.files}

def main():
    va = M.Frames('val', False); res = {}
    for arm in ALL_ARMS:
        for s in [0, 1, 2]:
            for cp in ['best', 'last']:
                p = load(arm, s, cp)
                if p is None: continue
                res[f'{arm}|{s}|{cp}'] = M.metrics(p, va, p['idx'])
    base = json.loads((OUT / 'baselines_val.json').read_text(encoding='utf8')) if (OUT / 'baselines_val.json').exists() else {}
    lines = ['| arm | cp | seeds | ' + ' | '.join(f'{c} C5' for c in CATS) + ' | state5 C10 | state5 |diam|% | clean |diam|% |', '|' + '---|' * 10]
    summary = {}
    for arm in ALL_ARMS:
        for cp in ['best', 'last']:
            rs = [res[k] for k in res if k.startswith(f'{arm}|') and k.endswith(cp)]
            if not rs: continue
            f = lambda c, m: (np.mean([r[c]['macro'][m] for r in rs]), np.std([r[c]['macro'][m] for r in rs]))
            summary[f'{arm}|{cp}'] = {c: {m: f(c, m) for m in ['C2', 'C5', 'C10', 'med', 'absdiam', 'diam_bias']} for c in CATS}
            row = [arm, cp, str(len(rs))] + ['%.1f±%.1f' % f(c, 'C5') for c in CATS] + ['%.1f' % f('state5', 'C10')[0], '%.1f' % f('state5', 'absdiam')[0], '%.1f' % f('clean', 'absdiam')[0]]
            lines.append('| ' + ' | '.join(row) + ' |')
    for k in ['label_modal', 'ellseg_all', 'ellseg_openeds']:
        if k in base:
            lines.append('| ' + ' | '.join([k, '-', '-'] + ['%.1f' % base[k][c]['macro']['C5'] for c in CATS] + ['%.1f' % base[k]['state5']['macro']['C10'], '%.1f' % base[k]['state5']['macro']['absdiam'], '%.1f' % base[k]['clean']['macro']['absdiam']]) + ' |')
    # paired deltas vs cond (same seed), per seed and per subject, best checkpoints
    gates = {}
    for arm, ref in PAIRS:
            d = []
            for s in [0, 1, 2]:
                a, b = res.get(f'{arm}|{s}|best'), res.get(f'{ref}|{s}|best')
                if a is None or b is None: continue
                subj = sorted(set(a['state5']['subjects']) & set(b['state5']['subjects']))
                d.append(dict(seed=s, state5_C5=a['state5']['macro']['C5'] - b['state5']['macro']['C5'], state5_absdiam=a['state5']['macro']['absdiam'] - b['state5']['macro']['absdiam'],
                              clean_C5=a['clean']['macro']['C5'] - b['clean']['macro']['C5'], touch_C5=a['touch']['macro']['C5'] - b['touch']['macro']['C5'],
                              subj_state5_C5={str(t): a['state5']['subjects'][t]['C5'] - b['state5']['subjects'][t]['C5'] for t in subj}))
            if d: gates[f'{arm}-{ref}'] = d
    def g1(arm):
        d = gates.get(f'{arm}-cond', [])
        if len(d) < 3: return 'incomplete (%d seeds)' % len(d)
        m = np.mean([x['state5_C5'] for x in d]); dd = np.mean([x['state5_absdiam'] for x in d]); cl = np.mean([x['clean_C5'] for x in d])
        seeds_pos = sum(x['state5_C5'] > 0 for x in d); subj = {}
        for x in d:
            for t, v in x['subj_state5_C5'].items(): subj.setdefault(t, []).append(v)
        subj_pos = sum(np.mean(v) > 0 for v in subj.values())
        ok = m >= 5 and dd < 0 and seeds_pos >= 2 and subj_pos >= 2 and cl >= -1
        return dict(pass_=bool(ok), state5_C5_delta=m, absdiam_delta=dd, clean_C5_delta=cl, seeds_positive=seeds_pos, subjects_positive=f'{subj_pos}/{len(subj)}')
    def g2():
        d = gates.get('tts_couple-tts', [])
        if len(d) < 3: return 'incomplete'
        m = np.mean([x['state5_C5'] for x in d]); pos = sum(x['state5_C5'] > 0 for x in d)
        return dict(coupling_claimable=bool(m >= 1 and pos >= 2), state5_C5_delta=m, seeds_positive=pos, absdiam_delta=float(np.mean([x['state5_absdiam'] for x in d])))
    def paired(key):
        d = gates.get(key, [])
        if not d: return 'incomplete'
        return dict(seeds=len(d), state5_C5_delta=float(np.mean([x['state5_C5'] for x in d])), state5_absdiam_delta=float(np.mean([x['state5_absdiam'] for x in d])),
                    touch_C5_delta=float(np.mean([x['touch_C5'] for x in d])), clean_C5_delta=float(np.mean([x['clean_C5'] for x in d])),
                    seeds_state5_positive=int(sum(x['state5_C5'] > 0 for x in d)))
    decision = dict(G1_tts_couple=g1('tts_couple'), G1_tts=g1('tts'), G2=g2(), tts_vs_synth=paired('tts-synth'), tts_synth_vs_tts=paired('tts_synth-tts'),
                    tts_only_vs_tts=paired('tts_only-tts'), ellseg_tts_vs_ellseg_clean=paired('ellseg_tts-ellseg_clean'))
    (OUT / 'val_analysis.json').write_text(json.dumps(dict(per_run=res, summary=summary, paired=gates, decision=decision), indent=1, default=float), encoding='utf8')
    md = '\n'.join(lines) + '\n\nDecision: ```' + json.dumps(decision, indent=1, default=float) + '```\n'
    (OUT / 'val_analysis.md').write_text(md, encoding='utf8'); print(md)

if __name__ == '__main__':
    main()
