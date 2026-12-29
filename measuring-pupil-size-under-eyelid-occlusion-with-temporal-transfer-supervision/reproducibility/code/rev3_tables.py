"""Third revision: markdown tables for the supplement from the revision3 result files (no computation beyond formatting).
Usage: rev3_tables.py centre | window | iou | downstream | deep  -> prints markdown rows."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
R3 = M.OUT / 'revision3_20261108'
NAMES = dict(modal='Label-trained', cond='CondSeg-style', synth='Synthetic occlusion', synth_deep='Synthetic occlusion, deep', paste='Real-lid paste', tts='**TTS**', tts_only='TTS without L_vis',
             ellseg_zs='EllSeg, released weights', ellseg_clean='EllSeg, fine-tuned clean', ellseg_tts='EllSeg, fine-tuned + TTS', pure='PuRe', tts_synth='TTS + synthetic', tts_couple='TTS + coupling',
             cond_clean='CondSeg-style + clean', excuse='ExCuSe', pupillabs2d='Pupil Labs 2D')
NAMES['else'] = 'ElSe'

def mr(v, d=1):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v: return '–'
    return f'{np.mean(v):+.{d}f}' if len(v) == 1 else f'{np.mean(v):+.{d}f} ({min(v):+.{d}f} to {max(v):+.{d}f})'

def centre():
    R = json.loads((R3 / 'centre_diag.json').read_text(encoding='utf8'))['runs']
    arms = {}
    for k, r in R.items(): arms.setdefault(k.rsplit('_s', 1)[0] if k[-3:-1] == '_s' else k, []).append(r)
    print('| Method | Open: stored | Open: window | Heavy: stored | Heavy: window | Heavy: input zoomed 1.5× | Heat-map weight in window (heavy) | Segmentation centroid (open) | Open size bias: stored / zoomed (%) |')
    print('|---|---|---|---|---|---|---|---|---|')
    for a in ['modal', 'cond', 'synth', 'paste', 'tts_only', 'tts', 'ellseg_zs', 'ellseg_clean', 'ellseg_tts']:
        L = arms[a]; g = lambda ro, c, q='dy': [r[ro][c][q] for r in L if ro in r]
        conc = [r['conc']['heavy'] for r in L if 'conc' in r]
        print(f"| {NAMES[a]} | {mr(g('stored', 'open'))} | {mr(g('window', 'open')) if 'window' in L[0] else '–'} | {mr(g('stored', 'heavy'))} | {mr(g('window', 'heavy')) if 'window' in L[0] else '–'} | {mr(g('zoom', 'heavy'))} | "
              f"{(f'{np.mean(conc):.2f}' + (f' ({min(conc):.2f}–{max(conc):.2f})' if len(conc) > 1 else '')) if conc else '–'} | {mr(g('segc', 'open')) if 'segc' in L[0] else '–'} | {np.mean(g('stored', 'open', 'bias')):+.1f} / {np.mean(g('zoom', 'open', 'bias')):+.1f} |")

def window():
    S = json.loads((R3 / 'centre_window_readout.json').read_text(encoding='utf8'))['arm_seed_mean']
    print('| Method | Readout | Heavy: diameter error | Heavy: signed bias | Heavy: C10 | Heavy: vertical offset (px) | Occlusion ≥ 0.8: diameter error | Open: diameter error | Open: C5 |')
    print('|---|---|---|---|---|---|---|---|---|')
    for a in ['modal', 'cond', 'synth', 'paste', 'tts_only', 'tts']:
        for ro, lab in [('full', 'stored (whole map)'), ('window', 'window around peak')]:
            v = S[a][ro]; print(f"| {NAMES[a] if ro == 'full' else ''} | {lab} | {v['heavy']['absdiam']:.1f} | {v['heavy']['bias']:+.1f} | {v['heavy']['C10']:.1f} | {v['heavy']['dy']:+.1f} | {v['heavy80']['absdiam']:.1f} | {v['open']['absdiam']:.1f} | {v['open']['C5']:.1f} |")

def iou():
    J = json.loads((R3 / 'se_iou.json').read_text(encoding='utf8'))
    print('| Method | Input | IoU, occlusion > 0.8 | Dice, occlusion > 0.8 | IoU, heavy (≥ 0.5) | IoU, open (< 0.25) |'); print('|---|---|---|---|---|---|')
    print('| Swift-Eye (published) | frames + events, 5,000 fps interpolation, open-frame template | 0.702 | 0.817 | – | – |')
    print('| EllSeg retrained by the Swift-Eye authors (published) | interpolated frames | 0.58 | 0.726 | – | – |')
    for a in ['ellseg_tts', 'ellseg_zs', 'ellseg_clean', 'tts_only', 'tts', 'synth', 'paste', 'cond', 'modal', 'pure']:
        v = J['arms'][a]; print(f"| {NAMES[a]} | single frame | {v['iou_gt80_frame_mean']:.3f} | {v['dice_gt80_frame_mean']:.3f} | {v['iou_heavy_frame_mean']:.3f} | {v['iou_open_frame_mean']:.3f} |")

def deep():
    J = json.loads((R3 / 'synth_deep.json').read_text(encoding='utf8')); T = J['table']; Cp = J['comparisons']
    rows = [('ire_heavy', 'IREye4Task, heavily occluded (neighbouring-frame reference)', '6'), ('deep_d3-6', 'IREye4Task, 3–6 frames into occlusion (interpolated)', '6'),
            ('deep_d7-15', 'IREye4Task, 7–15 frames into occlusion (interpolated)', '6'), ('ltb_heavy', 'Composites, heavy', '6'), ('ltb_partial', 'Composites, partial', '6'),
            ('dk_occ', 'DK-Occ, all occluded', '95'), ('dk_occ_25_50', 'DK-Occ, occlusion 0.25–0.5', ''), ('dk_occ_50plus', 'DK-Occ, occlusion ≥ 0.5', ''),
            ('se_heavy_absdiam', 'SE-Occ, occlusion ≥ 0.5', '46'), ('se_heavy80_absdiam', 'SE-Occ, occlusion ≥ 0.8', '31'), ('se_partial_absdiam', 'SE-Occ, occlusion 0.25–0.5', ''), ('se_open_absdiam', 'SE-Occ, open', '')]
    print('| Reference and subset | TTS | Synthetic occlusion | Synthetic, seed 0 | Synthetic, deep (seed 0) | TTS lower than deep arm (units) |'); print('|---|---|---|---|---|---|')
    for k, lab, _ in rows:
        t = T[k]; c = Cp[k]['tts_vs_synth_deep']
        print(f"| {lab} | {t['tts']:.1f} | {t['synth']:.1f} | {t['synth_s0']:.1f} | {t['synth_deep']:.1f} | {c['a_lower']}/{c['n']} |")
    extra = [('ire_heavy_C5', 'IREye4Task heavily occluded C5 (%)'), ('ltb_heavy_C5', 'Composites heavy C5 (%)'), ('dk_clean', 'DK-Occ clean C5 (%)'), ('se_heavy_dy', 'SE-Occ heavy vertical offset (px)'), ('se_open_C5', 'SE-Occ open C5 (%)'), ('dk_small', 'DK-Occ small-pupil units'), ('dk_in_range', 'DK-Occ units in training range')]
    for k, lab in extra:
        t = T[k]; print(f"| {lab} | {t['tts']:.1f} | {t['synth']:.1f} | – | {t['synth_deep']:.1f} | – |")

def downstream():
    J = json.loads((R3 / 'downstream' / 'downstream3.json').read_text(encoding='utf8')); P = J['pipelines']
    lab = {'tts': '**TTS**', 'synth': 'Synthetic occlusion', 'ellseg_zs': 'EllSeg, released weights', 'ellseg_clean': 'EllSeg, fine-tuned clean ᵇ', 'ellseg_tts': 'EllSeg, fine-tuned + TTS ᵇ', 'pure': 'PuRe'}
    pad = lambda s: {'17ms': '17 ms', '100ms': '100 ms', '150ms': '150 ms', 'val1': '17 ms', 'val2': '33 ms', 'val3': '50 ms', 'val4': '67 ms'}[s]
    order = ['tts|17ms', 'tts|100ms', 'synth|17ms', 'synth|100ms', 'ellseg_zs|17ms', 'ellseg_zs|100ms', 'ellseg_tts|17ms', 'ellseg_tts|val2', 'ellseg_tts|100ms',
             'ellseg_clean|17ms', 'ellseg_clean|val3', 'ellseg_clean|100ms', 'pure|17ms', 'pure|val4', 'pure|100ms', 'pure|150ms']
    print('| Estimator | Padding | Removed task samples (%) | Bias (points) | 95% limits of agreement, repeated measures | Within-cell r | Load-effect difference, range (mean abs.) | Split-half r | Removed, high − low load (pp) ᶜ |')
    print('|---|---|---|---|---|---|---|---|---|')
    v = P['LABEL']; hl = [x for s in v['removed_high_minus_low'].values() for x in s.values()]
    print(f"| Official labels (reference) | 100 ms, state 5 missing | {v['removed_pct_mean']:.1f} | – | – | – | – | {v['split_half']['r']:.2f} | {np.mean(hl):+.2f} ({min(hl):+.1f} to {max(hl):+.1f}) |")
    for k in order:
        if k not in P: continue
        v = P[k]; e, p_ = k.split('|'); hl = [x for s in v['removed_high_minus_low'].values() for x in s.values()]; L = v['load_effect_diff']
        print(f"| {lab[e]} | {pad(p_)} | {v['removed_pct_mean']:.1f} | {(0.0 if abs(v['bias']) < 0.005 else v['bias']):+.2f} | {v['loa_rm'][0]:+.1f} to {v['loa_rm'][1]:+.1f} | {v['r_within']:.2f} | {L['min']:+.1f} to {L['max']:+.1f} ({L['mean_abs']:.2f}) | {v['split_half']['r']:.2f} | {np.mean(hl):+.2f} ({min(hl):+.1f} to {max(hl):+.1f}) |")

if __name__ == '__main__':
    {'centre': centre, 'window': window, 'iou': iou, 'deep': deep, 'downstream': downstream}[sys.argv[1]]()
