"""R2-G: supplementary tables generated from the saved result files (no inference). Writes revision2_20261108/supp_tables.md,
one block per table, each starting with a line '@@ <key>'."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_common as C

R2 = C.OUT / 'revision2_20261108'
def J(p): return json.loads(Path(p).read_text(encoding='utf8'))
def f1(x, sign=True): return '–' if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f'{x:+.1f}' if sign else f'{x:.1f}')

def s4():
    S = J(C.REV / 'stats_main.json'); L = J(C.REV / 'ltb/test_report.json')['hypotheses']; P = J(C.REV / 'priors_test.json')['P1']
    rows = [('H1', 'TTS − CondSeg-style', S['H']['H1']['absdiam'], S['H']['H1']['subjects']), ('H1, C5', 'TTS − CondSeg-style (C5, pp)', S['H']['H1']['C5'], S['H']['H1']['subjects']),
            ('H2', 'TTS − synthetic occlusion', S['H']['H2']['absdiam'], S['H']['H2']['subjects']), ('H3', 'TTS − EllSeg released', S['H']['H3']['absdiam'], S['H']['H3']['subjects']),
            ('H4', 'EllSeg + TTS − EllSeg clean', S['H']['H4']['absdiam'], S['H']['H4']['subjects']), ('H2b', 'TTS − real-lid paste', S['descriptive']['tts|paste']['absdiam'], S['descriptive']['tts|paste']['subjects']),
            ('B1', 'TTS − PuRe', S['B']['tts_vs_pure_absdiam'], C.TEST), ('P1', 'TTS − subject size prior', P['prior_subject_median'], C.TEST),
            ('L1', 'composites: TTS − CondSeg-style', L['L1'], C.TEST), ('L4', 'composites: TTS − subject size prior', L['L4'], C.TEST), ('L5', 'composites: TTS − synthetic occlusion', L['L5'], C.TEST)]
    md = ['| Test | Difference | ' + ' | '.join(f'S{s}' for s in C.TEST) + ' | Mean (95% CI) |', '|---|---|' + '---|' * (len(C.TEST) + 1)]
    for k, nm, a, subs in rows:
        v = dict(zip([int(s) for s in subs], a['per_subject']))
        md.append(f'| {k} | {nm} | ' + ' | '.join(f1(v.get(s)) for s in C.TEST) + f" | {a['mean']:+.1f} ({a['ci_t'][0]:+.1f}, {a['ci_t'][1]:+.1f}) |")
    return md

def s5():
    R = J(C.REV / 'refnoise.json')['test']; md = ['| Gap | Pairs | n | Centre change, median (px) | Centre within 5 px (%) | Diameter change, median (%) | Diameter change, 90th pct (%) |', '|---|---|---|---|---|---|---|']
    names = [('all', 'all clean pairs'), ('lid_still', 'lid still'), ('lid_closing', 'lid closing'), ('lid_opening', 'lid opening'), ('adjacent_to_episode', 'next to an occlusion episode'),
             ('adjacent_closing', 'next to an episode, lid closing'), ('adjacent_opening', 'next to an episode, lid opening')]
    for g in ('gap1', 'gap2'):
        for k, nm in names:
            r = R[g].get(k)
            if r: md.append(f"| {g[-1]} | {nm} | {r['n']:,} | {r['centre_med']:.2f} | {r['within5']:.1f} | {r['diam_med']:.2f} | {r['diam_p90']:.2f} |")
    return md

def s6():
    t = (C.REV / 'timeline.md').read_text(encoding='utf8').splitlines(); return [l for l in t if l.startswith('|')] + ['', [l for l in t if l.startswith('**Prior use')][0]]

def s7():
    M = J(R2 / 'motion.json'); md = ['| Frames | n | No compensation | Translation ±6 px | ±12 px | ±20 px | ±20 px and scale 0.85–1.15 | Iris-based translation | Best shift on the edge (±6 / ±12 / ±20 px) |', '|---|---|---|---|---|---|---|---|---|']
    for k, nm in [('clean_vs_neighbour', 'Control: clean frame vs clean neighbour'), ('touch', 'Lid-contact'), ('state5', 'Heavily occluded')]:
        r = M[k]; c = lambda q: f"{r[q]['iou_median']:.2f} / {r[q]['iou_lt_0_7_pct']:.1f}%"
        e = r['best_shift_on_edge_pct']
        md.append(f"| {nm} | {r['uncompensated']['n']:,} | {c('uncompensated')} | {c('oracle_translation_6')} | {c('oracle_translation_12')} | {c('oracle_translation_20')} | {c('oracle_translation_scale_20')} | {c('iris_aligned')} | {e['6']:.0f}% / {e['12']:.0f}% / {e['20']:.0f}% |")
    return md

def s8():
    T = J(R2 / 'task_rejection.json'); nm = {'cog': 'cognitive', 'per': 'perceptual (search)', 'phy': 'physical (walking)', 'com': 'communication'}
    md = ['| Task type | ' + ' | '.join(f'S{s}' for s in C.TEST) + ' | Mean (95% CI) |', '|---|' + '---|' * (len(C.TEST) + 1)]
    for t in ['cog', 'per', 'phy', 'com']:
        p = T['per_type'][t]
        md.append(f'| {nm[t]} | ' + ' | '.join(('–' if T['per_subject'][str(s)][t] is None else f"{T['per_subject'][str(s)][t]:.1f}") + f" ({T['frames'][f'{s}_{t}']})" for s in C.TEST) + f" | {p['mean']:.1f} ({p['ci_t'][0]:.1f}, {p['ci_t'][1]:.1f}) |")
    return md

def s10():
    D = J(R2 / 'dk_clusters.json'); md = ['| Test | Units: in direction | Units: mean difference (95% CI) | Clusters: in direction | Clusters: mean difference (95% CI) | Clusters: Wilcoxon p (Holm) |', '|---|---|---|---|---|---|']
    for k in ['K1', 'K2', 'K3', 'K4', 'K5', 'K7', 'B3']:
        u, c = D['units'][k], D['clusters'][k]; ph = f" ({c['wilcoxon_p_holm']:.3g})" if 'wilcoxon_p_holm' in c else ''
        md.append(f"| {k} | {u['n_favour']}/{u['n']} | {u['mean_diff']:+.1f} ({u['ci_t'][0]:+.1f}, {u['ci_t'][1]:+.1f}) | {c['n_favour']}/{c['n_clusters']} | {c['mean_diff']:+.1f} ({c['ci_t'][0]:+.1f}, {c['ci_t'][1]:+.1f}) | {c['wilcoxon_p']:.2g}{ph} |")
    k = D['K6']; md += ['', f"K6: Spearman ρ = {k['rho']:.2f} over {k['n_units']} units; 95% cluster-bootstrap interval {k['cluster_bootstrap_ci'][0]:.2f} to {k['cluster_bootstrap_ci'][1]:.2f} over {k['n_clusters']} clusters."]
    return md

def s11():
    B = J(R2 / 'blink_accounting.json'); md = ['| Subject | Non-closed rows | Closed runs | Qualifying blink episodes | Rows kept by 17 ms but not 100 ms padding | % of non-closed rows | ms per closed run |', '|---|---|---|---|---|---|---|']
    for s, v in B['per_subject'].items(): md.append(f"| {s} | {v['nonclosed']:,} | {v['closed_runs']} | {v['qualifying_episodes']} | {v['rows_kept']:,} | {v['pct_of_nonclosed']:.1f} | {v['ms_per_closed_run']:.0f} |")
    s = B['summary']; md.append(f"| Mean | | {s['closed_runs']} (total) | {s['qualifying_episodes']} (total) | | {s['pct_of_nonclosed']:.1f} | {s['ms_per_closed_run']:.0f} |"); return md

def s12():
    D = J(R2 / 'downstream_agreement.json'); md = ['| Pipeline | Bias (points) | 95% limits of agreement | Within-cell r | Raw r | Load-effect difference, range over subjects (points) |', '|---|---|---|---|---|---|']
    for p, nm in [('TTS17', 'TTS, 17 ms padding'), ('TTS100', 'TTS, 100 ms padding'), ('PURE100', 'PuRe, 100 ms padding')]:
        r = D[p]; lo = min(v['min'] for v in r['load_effect_diff'].values()); hi = max(v['max'] for v in r['load_effect_diff'].values())
        md.append(f"| {nm} | {r['bias']:+.2f} | {r['loa'][0]:+.1f} to {r['loa'][1]:+.1f} | {r['r_within_cell']:.2f} | {r['r_raw']:.2f} | {lo:+.1f} to {hi:+.1f} |")
    md.append(''); md.append(f"Within-cell standard deviation of label-pipeline block responses: {D['TTS17']['sd_within_label']:.1f} points ({D['TTS17']['n_within']} blocks).")
    return md

SE = C.OUT / 'swifteye'
SE_ARMS = [('modal', 'Label-trained'), ('cond', 'CondSeg-style'), ('pure', 'PuRe'), ('synth', 'Synthetic occlusion'), ('paste', 'Real-lid paste'), ('ellseg_zs', 'EllSeg, released weights'),
           ('ellseg_clean', 'EllSeg, fine-tuned clean'), ('ellseg_tts', 'EllSeg, fine-tuned + TTS'), ('tts_only', 'TTS without L_vis'), ('tts_synth', 'TTS + synthetic'), ('tts', '**TTS**')]

def t8():
    T = J(SE / 'se_report.json')['table']; md = ['| Method | Heavy: diameter error | Heavy: signed bias | Heavy: C10 | Heavy: vertical offset (px) | Occlusion ≥ 0.8: diameter error | Open: diameter error | Open: C5 |', '|---|---|---|---|---|---|---|---|']
    for a, nm in SE_ARMS:
        v = T[a]; md.append(f"| {nm} | {v['heavy_absdiam']:.1f} | {v['heavy_bias']:+.1f} | {v['heavy_C10']:.1f} | {v['heavy_dy']:+.1f} | {v['heavy80_absdiam']:.1f} | {v['open_absdiam']:.1f} | {v['open_C5']:.1f} |")
    return md

def t7e():
    H = J(SE / 'se_report.json')['hypotheses']; fp = lambda p: (f'{p:.0e}'.replace('e-0', '×10⁻').replace('e-', '×10⁻') if p < 0.001 else f'{p:.3f}'); md = []
    for k, nm in [('E1_tts_vs_cond', 'E1 | TTS vs CondSeg-style (primary)'), ('E2_tts_vs_modal', 'E2 | TTS vs label-trained'), ('E3_tts_vs_pure', 'E3 | TTS vs PuRe'),
                  ('E5_tts_vs_synth', 'E5 | TTS vs synthetic occlusion'), ('E6_tts_vs_ellseg_zs', 'E6 | TTS vs EllSeg released')]:
        h = H[k]; sd = f", {h['seeds_lower']}/3" if h.get('seeds_lower') is not None else ''
        md.append(f"| {nm.split(' | ')[0]} | T | SE-Occ | {nm.split(' | ')[1]} | {h['mean_diff']:+.1f} ({h['ci_t'][0]:+.1f}, {h['ci_t'][1]:+.1f}) | {h['users_lower']} users{sd} | {fp(h['wilcoxon_p'])} / {fp(h['wilcoxon_p_holm'])} | {'yes' if h['pass_'] else 'no'} |")
    return md

def s13():
    R = J(SE / 'se_report.json'); S = R['sensitivity']; md = ['| Subset | Users | E1: TTS vs CondSeg-style | E2: vs label-trained | E3: vs PuRe | E5: vs synthetic occlusion | E6: vs EllSeg released |', '|---|---|---|---|---|---|---|']
    for cat, nm in [('heavy_adjusted', 'Heavy, axes adjusted by hand (not copied)'), ('heavy80', 'Occlusion ≥ 0.8'), ('partial', 'Partial (0.25–0.5)')]:
        c = lambda k: f"{S[cat][k]['a']:.1f} vs {S[cat][k]['b']:.1f}; {S[cat][k]['users_lower']}; {'yes' if S[cat][k]['pass_'] else 'no'}"
        md.append(f"| {nm} | {R['n_users'][cat]} | {c('E1')} | {c('E2')} | {c('E3')} | {c('E5')} | {c('E6')} |")
    return md

def s14():
    P = J(SE / 'se_posthoc.json'); q = P['radius_quartile_edges_px640']
    md = [f"| Method | Open: Q1 | Q2 | Q3 | Q4 | Heavy: Q1 | Q2 | Q3 | Q4 | Vertical offset, open (px) | Vertical offset, heavy (px) |", '|---|---|---|---|---|---|---|---|---|---|---|']
    for a, nm in [x for x in SE_ARMS if x[0] in ('modal', 'cond', 'synth', 'paste', 'ellseg_zs', 'ellseg_clean', 'ellseg_tts', 'tts')]:
        r = P['arms'][a]; o = list(r['open']['bias_by_quartile'].values()); h = list(r['heavy']['bias_by_quartile'].values())
        md.append(f"| {nm} | " + ' | '.join(f'{x:+.1f}' for x in o) + ' | ' + ' | '.join(f'{x:+.1f}' for x in h) + f" | {r['open']['dy_macro']:+.1f} | {r['heavy']['dy_macro']:+.1f} |")
    md += ['', f"Quartile edges of user pupil radius (open frames, 640×480 scale): {q[0]:.1f}, {q[1]:.1f} and {q[2]:.1f} px."]
    return md

def main():
    out = []
    for k, fn in [('S4', s4), ('S5', s5), ('S6', s6), ('S7', s7), ('S8', s8), ('S10', s10), ('S11', s11), ('S12', s12), ('T8', t8), ('T7E', t7e), ('S13', s13), ('S14', s14)]: out += [f'@@ {k}'] + fn() + ['']
    (R2 / 'supp_tables.md').write_text('\n'.join(out), encoding='utf8'); print('\n'.join(out))

if __name__ == '__main__':
    main()
