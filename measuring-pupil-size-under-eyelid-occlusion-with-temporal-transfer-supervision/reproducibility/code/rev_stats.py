"""R1: inference statistics for the main TEST comparisons from saved per-frame predictions (no new inference except the
re-run released EllSeg weights, rev_ellseg_zs.py). Writes revision_20261107/stats_main.json."""
import sys, json, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C

def per_frame():
    ds = C.dataset('test'); idx = np.load(M.OUT / 'test/tts_s0_pred.npz')['idx']
    R = C.reference(ds, idx); cat = ds.cat[idx]; sub = ds.m['subject'][idx]; ep = C.episode_of(ds, idx)
    runs = {}
    for a in C.MAIN_ARMS + ['paste']:
        for s in range(3):
            f = M.OUT / 'test' / f'{a}_s{s}_pred.npz'
            if not f.exists(): f = C.REV / 'preds' / f'{a}_s{s}_test_pred.npz'      # revision arms (post hoc)
            if f.exists():
                z = np.load(f); assert (z['idx'] == idx).all(); runs[f'{a}_s{s}'] = z['pupil']
    lab = np.stack([C.label_param(ds.m['landmarks'][j]) for j in idx]); runs['label'] = lab
    z = np.load(C.REV / 'preds/ellseg_zs_test.npz'); assert (z['idx'] == idx).all(); runs['ellseg_zs'] = z['pupil']
    return ds, idx, R, cat, sub, ep, runs

def subject_values(P, R, cat, sub, c=3):
    ce, de, me = C.frame_errors(P, R); mk = (cat == c) & np.isfinite(R).all(1)
    out = {}
    for s in np.unique(sub[mk]):
        m = mk & (sub == s)
        out[int(s)] = dict(absdiam=float(np.median(np.abs(de[m])) * 100), bias=float(np.median(de[m]) * 100), C5=float(np.mean(ce[m] <= 5) * 100),
                           absmajor=float(np.median(np.abs(me[m])) * 100), n=int(m.sum()))
    return out

def keys_of(runs, arm):
    import re
    return [k for k in runs if k == arm or re.fullmatch(re.escape(arm) + r'_s\d', k)]

def arm_subject(runs, arm, R, cat, sub, c=3):
    keys = keys_of(runs, arm)
    per = [subject_values(runs[k], R, cat, sub, c) for k in keys]
    subs = sorted(per[0]); return {s: {q: float(np.mean([p[s][q] for p in per])) for q in ['absdiam', 'bias', 'C5', 'absmajor']} for s in subs}, keys

def hier_boot(runs, A, B, R, cat, sub, ep, metric='absdiam', nb=2000, seed=C.RNG_SEED):
    """Subjects resampled, then episodes within subject; per-subject median |error| (or C5) per run; seed-mean per arm; macro diff."""
    r = np.random.default_rng(seed); mk = (cat == 3) & np.isfinite(R).all(1)
    ka = keys_of(runs, A); kb = keys_of(runs, B)
    err = {}
    for k in ka + kb:
        ce, de, _ = C.frame_errors(runs[k], R); err[k] = np.abs(de) * 100 if metric == 'absdiam' else (ce <= 5) * 100.0
    subs = np.unique(sub[mk]); groups = {}
    for s in subs:
        f = np.where(mk & (sub == s))[0]; e = ep[f]; ue = np.unique(e); groups[s] = [f[e == u] for u in ue]
    agg = np.median if metric == 'absdiam' else np.mean; out = []
    for _ in range(nb):
        diffs = []
        for s in r.choice(subs, len(subs), replace=True):
            g = groups[s]; f = np.concatenate([g[i] for i in r.integers(0, len(g), len(g))])
            va = np.mean([agg(err[k][f]) for k in ka]); vb = np.mean([agg(err[k][f]) for k in kb]); diffs.append(va - vb)
        out.append(np.mean(diffs))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]

def compare(runs, A, B, R, cat, sub, ep, metrics=('absdiam', 'C5', 'absmajor'), hier=True):
    va, ka = arm_subject(runs, A, R, cat, sub); vb, kb = arm_subject(runs, B, R, cat, sub); subs = sorted(set(va) & set(vb)); res = {}
    for q in metrics:
        d = [va[s][q] - vb[s][q] for s in subs]; alt = 'greater' if q == 'C5' else 'less'
        res[q] = C.paired_inference(d, alternative=alt); res[q]['A_macro'] = float(np.mean([va[s][q] for s in subs])); res[q]['B_macro'] = float(np.mean([vb[s][q] for s in subs]))
        if hier and q in ('absdiam', 'C5'): res[q]['ci_hierarchical'] = hier_boot(runs, A, B, R, cat, sub, ep, q)
        # seed-level spread of the macro difference
        if len(ka) == 3 and len(kb) == 3:
            per_seed = []
            for s_ in range(3):
                pa = subject_values(runs[f'{A}_s{s_}'], R, cat, sub); pb = subject_values(runs[f'{B}_s{s_}'], R, cat, sub)
                per_seed.append(float(np.mean([pa[s][q] - pb[s][q] for s in subs])))
            res[q]['per_seed_macro_diff'] = per_seed; res[q]['sd_over_seeds'] = float(np.std(per_seed, ddof=1)); res[q]['sd_over_subjects'] = float(np.std(d, ddof=1))
    res['subjects'] = subs; res['A_runs'] = ka; res['B_runs'] = kb; return res

def main():
    ds, idx, R, cat, sub, ep, runs = per_frame(); out = {}
    # number checks
    lab = subject_values(runs['label'], R, cat, sub); ce, de, _ = C.frame_errors(runs['label'], R); mk = (cat == 3) & np.isfinite(R).all(1)
    out['label_bias_definitions'] = dict(subject_mean_of_medians=float(np.mean([v['bias'] for v in lab.values()])), pooled_median_all_frames=float(np.median(de[mk]) * 100),
                                         subject_mean_absdiam=float(np.mean([v['absdiam'] for v in lab.values()])), per_subject=lab)
    t, _ = arm_subject(runs, 'tts', R, cat, sub); c_, _ = arm_subject(runs, 'cond', R, cat, sub)
    out['C5_unrounded'] = dict(tts=float(np.mean([v['C5'] for v in t.values()])), cond=float(np.mean([v['C5'] for v in c_.values()])))
    out['C5_unrounded']['diff'] = out['C5_unrounded']['tts'] - out['C5_unrounded']['cond']
    fam = {'H1': ('tts', 'cond'), 'H2': ('tts', 'synth'), 'H3': ('tts', 'ellseg_zs'), 'H4': ('ellseg_tts', 'ellseg_clean')}
    out['H'] = {k: compare(runs, a, b, R, cat, sub, ep) for k, (a, b) in fam.items()}
    for q in ['absdiam', 'C5']:
        for test in ['wilcoxon_p', 'sign_p']:
            adj = C.holm([out['H'][k][q][test] for k in fam]);
            for k, p in zip(fam, adj): out['H'][k][q][test + '_holm'] = p
    desc = {'modal|cond': ('modal', 'cond'), 'cond_clean|cond': ('cond_clean', 'cond'), 'tts_only|tts': ('tts_only', 'tts'), 'tts_couple|tts': ('tts_couple', 'tts'),
            'tts_synth|tts': ('tts_synth', 'tts'), 'tts|label': ('tts', 'label'), 'cond|label': ('cond', 'label')}
    if 'paste_s0' in runs: desc['tts|paste'] = ('tts', 'paste')
    out['descriptive'] = {k: compare(runs, a, b, R, cat, sub, ep, hier=False) for k, (a, b) in desc.items()}
    # per-arm subject tables (state5 and touch) for figures/tables
    out['arms_state5'] = {a: arm_subject(runs, a, R, cat, sub, 3)[0] for a in C.MAIN_ARMS + ['label', 'ellseg_zs'] + (['paste'] if 'paste_s0' in runs else [])}
    out['arms_touch'] = {a: arm_subject(runs, a, R, cat, sub, 2)[0] for a in ['tts', 'cond', 'label']}
    # classical detectors: subject-level only (per-frame detections were not stored)
    K = json.loads((M.OUT / 'test/classical_results.json').read_text(encoding='utf8'))['runs']
    for det in ['pure']:
        pd = {int(s): v for s, v in K[det]['metrics']['state5']['subjects'].items()}
        for q, alt in [('absdiam', 'less'), ('C5', 'greater')]:
            d = [t[s][q] - pd[s][q] for s in sorted(t)]; out.setdefault('B', {})[f'tts_vs_{det}_{q}'] = C.paired_inference(d, alternative=alt)
    adj = C.holm([out['B']['tts_vs_pure_absdiam']['wilcoxon_p'], out['B']['tts_vs_pure_C5']['wilcoxon_p']])
    out['B']['tts_vs_pure_absdiam']['wilcoxon_p_holm'], out['B']['tts_vs_pure_C5']['wilcoxon_p_holm'] = adj
    C.jdump(out, C.REV / 'stats_main.json')
    for k, v in out['H'].items():
        print(k, {q: (round(v[q]['mean'], 2), [round(x, 2) for x in v[q]['ci_t']], v[q].get('ci_hierarchical') and [round(x, 2) for x in v[q]['ci_hierarchical']], f"{v[q]['n_favour']}/{v[q]['n']}", round(v[q]['wilcoxon_p'], 4)) for q in ['absdiam', 'C5', 'absmajor']})
    print('label bias', {k: round(v, 2) for k, v in out['label_bias_definitions'].items() if not isinstance(v, dict)}, 'C5', out['C5_unrounded'])

if __name__ == '__main__':
    main()
