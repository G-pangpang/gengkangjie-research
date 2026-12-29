"""Revision figures (read saved revision results only). Same style and colours as amodal_figures.py; identity is never colour-alone
(line styles, markers and legends). Output: paper/figs/<name>.{pdf,png}; the original figures are kept.
  fig4_deep_v2    deep-occlusion error with subject-level 95% CIs, n per bin, symmetric and matched noise floors
  fig5_riskcov_v2 risk-coverage: predicted uncertainty vs label-based occlusion ranking vs oracle vs random
  fig6_blink_v2   blink-locked traces with subject-level 95% CI bands
  fig7_dksize_v2  DK-Occ by pupil-radius quartile: signed relative error and absolute error in px, unit counts and groups
  fig8_ltb        lid-transplant benchmark: examples and |diameter error| by method with subject-level 95% CIs
  fig9_scale      controlled down-scaling: signed diameter bias vs scale, occluded and clean frames"""
import sys, json, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import amodal_figures as AF
from amodal_figures import plt, STY, save
import rev_common as C
from scipy import stats
REV = C.REV
STY = dict(STY); STY.update({'ellseg_zs': STY['ellseg_zeroshot'], 'paste': ('real-lid paste', '#e377c2', '-'), 'perfect_modal': ('perfect visible-region fit', '#7f7f7f', '-.'),
                             'prior_subject_median': ('subject size prior', '#000000', ':'), 'ideal_arc_circle': ('ideal arc fit', '#2ca02c', '--')})
MK = {'tts': 'o', 'cond': 's', 'label': 'D', 'synth': '^', 'ellseg_zs': 'v', 'ellseg_tts': 'P', 'tts_only': 'o', 'pure': 'X', 'paste': '*', 'perfect_modal': 'D',
      'prior_subject_median': 'h', 'ideal_arc_circle': '<', 'ellseg_zeroshot': 'v'}

def tci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; n = len(v)
    if n < 2: return float(np.mean(v)) if n else np.nan, np.nan
    return float(v.mean()), float(stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n))

def fig4_deep_v2():
    D = json.loads((REV / 'deep_rev.json').read_text(encoding='utf8')); A = D['arms']; bins = ['d1-2', 'd3-6', 'd7-15']; x = np.arange(3)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for k, off in [('label', -0.12), ('cond', -0.06), ('synth', 0.0), ('ellseg_zs', 0.06), ('tts', 0.12)]:
        mu = [A[k][b]['macro'] for b in bins]; ci = [A[k][b]['ci_t'] for b in bins]; err = [[m - c[0] for m, c in zip(mu, ci)], [c[1] - m for m, c in zip(mu, ci)]]
        ax.errorbar(x + off, mu, yerr=err, color=STY[k][1], ls=STY[k][2], marker=MK[k], ms=3.5, lw=1.5 if k == 'tts' else 1.0, capsize=2, elinewidth=0.8, label=STY[k][0])
    ax.plot(x, [D['floor_symmetric_span'][d] for d in ('2', '5', '10')], color='k', ls=':', marker='x', ms=3, lw=0.8, label='noise floor (symmetric spans 2/5/10)')
    ax.plot(x, [D['matched_near_blink'][b]['macro'] for b in bins], color='k', ls='--', marker='+', ms=4, lw=0.8, label='noise floor (matched brackets, near blinks)')
    ax.set_xticks(x); ax.set_xticklabels([f"1–2 (supervised)\nn = {D['counts']['state5_d1-2']}", f"3–6\nn = {D['counts']['state5_d3-6']}", f"7–15\nn = {D['counts']['state5_d7-15']}"])
    ax.set_xlabel('frames to nearest clean frame (heavily occluded, test)'); ax.set_ylabel('median |diameter error| (%)'); ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.32)); save(fig, 'fig4_deep_v2')

def fig5_riskcov_v2():
    U = json.loads((REV / 'uncert_rev.json').read_text(encoding='utf8'))['summary']; cov = [float(c) for c in U['pred_size_unc']]
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.2))
    lines = [('pred_size_unc', 'TTS predicted size uncertainty', STY['tts'][1], '-'), ('label_margin_occlusion', 'label-based occlusion (lid margin)', '#7f7f7f', '-.'),
             ('oracle_size_error', 'oracle (true diameter error)', 'k', '--'), ('random', 'random', '#7f7f7f', ':')]
    for ax, q, yl in [(axs[0], 'C5', 'centre error ≤ 5 px (%)'), (axs[1], 'absdiam', 'median |diameter error| (%)')]:
        for k, lab, c, ls in lines: ax.plot([x * 100 for x in cov], [U[k][str(cv) if str(cv) in U[k] else str(cv)][q] for cv in cov], color=c, ls=ls, lw=1.5 if k == 'pred_size_unc' else 1.0, label=lab)
        ax.set_xlabel('coverage (% of occluded frames kept)'); ax.set_ylabel(yl); ax.invert_xaxis()
    h, l = axs[1].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=6, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.1)); save(fig, 'fig5_riskcov_v2')

def fig6_blink_v2():
    B = json.loads((REV / 'blink_rev.json').read_text(encoding='utf8'))['traces']; ms = np.arange(1, 13) * 1000 / 60
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for j, ph in enumerate(['closing', 'opening']):
        for k in ['label', 'pure', 'cond', 'ellseg_zeroshot', 'tts']:
            t = B[k][ph]; xx = -ms[::-1] if ph == 'closing' else ms; f = (lambda a: np.array(a)[::-1]) if ph == 'closing' else np.array
            axs[j].plot(xx, f(t['mean']), color=STY[k][1], ls=STY[k][2], lw=1.6 if k == 'tts' else 1.0, label=STY[k][0])
            axs[j].fill_between(xx, f(t['ci_lo']), f(t['ci_hi']), color=STY[k][1], alpha=0.15, lw=0)
        axs[j].axhline(0, color='k', lw=0.5); axs[j].axhspan(-5, 5, color='#dddddd', alpha=0.5, lw=0)
        axs[j].set_xlabel('ms before the first closed frame' if ph == 'closing' else 'ms after the last closed frame'); axs[j].set_title('eyelid closing' if ph == 'closing' else 'eyelid opening')
    axs[0].set_ylabel('diameter error vs reference (%)'); axs[1].legend(frameon=False, fontsize=6.5); save(fig, 'fig6_blink_v2')

def fig7_dksize_v2():
    z = np.load(C.ROOT / 'data/cache/dkocc/meta.npz'); m = {k: z[k] for k in z.files}; dk = json.loads((REV / 'dk_rev.json').read_text(encoding='utf8'))
    R = json.loads((C.OUT / 'dkocc/dkocc_results.json').read_text(encoding='utf8')); units = sorted(set.intersection(*[set(R[f'tts_s{s}']['occ']['subjects']) for s in range(3)]))
    s640 = 640 / m['hw'][:, 0]; rad = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * s640; occ = m['kind'] == 'occ'; cl = m['kind'] == 'clean'
    size = {u: float(np.median(rad[(m['subject'] == u) & cl])) for u in units}; q = np.percentile(list(size.values()), [25, 50, 75]); quart = {u: int(np.searchsorted(q, size[u])) for u in units}
    P = C.OUT / 'dkocc/preds'; fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    sets = [('tts', [P / f'tts_s{s}.npy' for s in range(3)]), ('cond', [P / f'cond_s{s}.npy' for s in range(3)]), ('synth', [P / f'synth_s{s}.npy' for s in range(3)]), ('ellseg_zs', [P / 'ellseg_all_zeroshot.npy'])]
    for k, files in sets:
        pr = [np.load(f) for f in files]; rel = {u: [] for u in units}; ab = {u: [] for u in units}
        for u in units:
            mk = (m['subject'] == u) & occ; ref_d = 2 * rad[mk]
            rel[u] = float(np.mean([np.median(2 * np.exp(p[mk, 2].astype(float)) / ref_d - 1) * 100 for p in pr])); ab[u] = float(np.mean([np.median(np.abs(2 * np.exp(p[mk, 2].astype(float)) - ref_d)) for p in pr]))
        for ax, d in [(axs[0], rel), (axs[1], ab)]:
            st = [tci([d[u] for u in units if quart[u] == g]) for g in range(4)]
            ax.errorbar(np.arange(4) + {'tts': 0.09, 'cond': -0.09, 'synth': -0.03, 'ellseg_zs': 0.03}[k], [s[0] for s in st], yerr=[s[1] for s in st], color=STY[k][1], ls=STY[k][2], marker=MK[k], ms=3.5, lw=1.5 if k == 'tts' else 1.0, capsize=2, elinewidth=0.8, label=STY[k][0])
    G = dk['groups_by_quartile']; lab = []
    for g in range(4):
        us = [u for u in units if quart[u] == g]; lo = min(size[u] for u in us); hi = max(size[u] for u in us); gg = G[f'Q{g + 1}']
        lab.append(f"Q{g + 1}\n{lo:.0f}–{hi:.0f} px\nn = {len(us)}\n" + ' '.join(f'{k}{v}' for k, v in gg.items() if v))
    for ax in axs:
        ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=6); ax.axvspan(-0.4, 0.4, color='#f3d6d6', alpha=0.6, lw=0)
    axs[0].axhline(0, color='k', lw=0.5); axs[0].set_ylabel('signed diameter error (%)'); axs[1].set_ylabel('median |diameter error| (px)')
    axs[0].set_xlabel('subject-unit pupil radius quartile'); axs[1].set_xlabel('subject-unit pupil radius quartile'); axs[0].legend(frameon=False, fontsize=6); save(fig, 'fig7_dksize_v2')

def fig8_ltb():
    import cv2, amodal_train as M
    R = json.loads((REV / 'ltb/test_results.json').read_text(encoding='utf8'))['runs']; ims = np.load(REV / 'ltb/test_images.npy', mmap_mode='r'); mz = np.load(REV / 'ltb/test_meta.npz'); P = np.load(REV / 'ltb/test_preds.npz')
    fig = plt.figure(figsize=(6.0, 4.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.35], hspace=0.45)
    r = np.random.default_rng(2026); heavy = np.where(mz['f'] >= 0.5)[0]; pick = []
    for s in sorted(set(mz['subject'][heavy]))[:3]: pick.append(int(r.choice(heavy[mz['subject'][heavy] == s])))
    for j, i in enumerate(pick):
        ax = fig.add_subplot(gs[0, j]); img = cv2.resize(np.array(ims[i]), (640, 480)); e = mz['truth'][i]
        AF.crop(ax, img, e[0], e[1], 200, 150)
        from matplotlib.patches import Ellipse
        ax.add_patch(Ellipse((e[0], e[1]), 2 * e[2], 2 * e[3], angle=math.degrees(e[4]), fill=False, ec=STY['ref'][1], lw=1.4))
        if j == 0:
            from matplotlib.lines import Line2D
            ax.legend(handles=[Line2D([0], [0], color=STY[k][1], ls=STY[k][2], lw=1.2, label=lab) for k, lab in [('ref', 'true pupil'), ('tts', 'TTS'), ('cond', 'CondSeg-style'), ('synth', 'synthetic occl.'), ('perfect_modal', 'visible-region fit')]],
                      frameon=False, fontsize=5.8, loc='upper right', bbox_to_anchor=(-0.05, 1.0), ncol=1)
            ax.text(-0.95, 1.12, '(a) heavy composites, test subjects', transform=ax.transAxes, fontsize=7)
        for k, key in [('tts_s0', 'tts'), ('cond_s0', 'cond'), ('synth_s0', 'synth'), ('perfect_modal', 'perfect_modal')]:
            cx, cy, a, b, t = AF.ell_from_param(P[k][i]); ax.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=math.degrees(t), fill=False, ec=STY[key][1], ls=STY[key][2], lw=1.0))
        ax.set_title(f"f = {mz['f'][i]:.2f}", fontsize=7)
    ax = fig.add_subplot(gs[1, :]); keys = ['synth', 'paste', 'ellseg_tts', 'ellseg_zs', 'tts', 'prior_subject_median', 'cond', 'perfect_modal']
    for y, k in enumerate(keys):
        ks = [k] if k in R else [f'{k}_s{s}' for s in range(3) if f'{k}_s{s}' in R]
        if not ks: continue
        subs = sorted(set.intersection(*[set(R[kk]['heavy']) for kk in ks])); v = [np.mean([R[kk]['heavy'][s]['absdiam'] for kk in ks]) for s in subs]; mu, h = tci(v)
        ax.errorbar(mu, y, xerr=h, color=STY[k][1], marker=MK[k], ms=4, capsize=2, elinewidth=0.9, ls='none'); ax.plot(v, [y] * len(v), '|', color=STY[k][1], alpha=0.5, ms=5)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([STY[k][0] for k in keys], fontsize=6.5); ax.set_xlabel('median |diameter error| (%), composites with f ≥ 0.5'); ax.set_xlim(left=0)
    ax.set_title('(b) error by method (mean and 95% CI over subjects; ticks: subjects)', fontsize=7, loc='left')
    save(fig, 'fig8_ltb')

def fig9_scale():
    S = json.loads((REV / 'scale_test.json').read_text(encoding='utf8')); sc = [1.0, 0.8, 0.65, 0.5]
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.2), sharey=True)
    for ax, c, title in [(axs[0], 'state5', 'heavily occluded frames'), (axs[1], 'clean', 'clean frames')]:
        for k in ['tts', 'cond', 'synth', 'ellseg_zs']:
            ks = ['ellseg_zs'] if k == 'ellseg_zs' else [f'{k}_s{s}' for s in range(3)]
            st = [tci([np.mean([S['scales'][str(x)][kk][c][sub]['bias'] for kk in ks]) for sub in S['scales'][str(x)][ks[0]][c]]) for x in sc]
            ax.errorbar(sc, [s[0] for s in st], yerr=[s[1] for s in st], color=STY[k][1], ls=STY[k][2], marker=MK[k], ms=3.5, lw=1.5 if k == 'tts' else 1.0, capsize=2, elinewidth=0.8, label=STY[k][0])
        ax.axhline(0, color='k', lw=0.5); ax.axhspan(-5, 5, color='#dddddd', alpha=0.5, lw=0); ax.invert_xaxis(); ax.set_xlabel('image scale s (pupil radius × s)'); ax.set_title(title)
        ax.set_xticks(sc)
    axs[0].set_ylabel('signed diameter error (%)'); axs[1].legend(frameon=False, fontsize=6); save(fig, 'fig9_scale')

if __name__ == '__main__':
    for n in (sys.argv[1:] or ['fig5_riskcov_v2', 'fig6_blink_v2', 'fig7_dksize_v2']): globals()[n]()
