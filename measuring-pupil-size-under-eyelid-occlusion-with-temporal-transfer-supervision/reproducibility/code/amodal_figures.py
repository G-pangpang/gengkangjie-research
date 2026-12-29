"""Direction One: paper figures (reads saved results only, except tiny deterministic inference of EllSeg-all on the 6 frames of Fig. 1).
Usage: amodal_figures.py [names...]   (default: all) -> research/amodal_occlusion_20261104/paper/figs/<name>.{pdf,png}
  fig1_qualitative   one random state-5 TEST frame per TEST subject (seed 2026): reference / official label / CondSeg-style / EllSeg-all / TTS
  fig2_method        TTS illustration on a VAL blink sequence (clean frame t' -> occluded frame t)
  fig3_labelbias     per-subject official state-5 diameter bias + IoU(R(amodal) x opening, visible mask) on VAL
  fig4_deep          TEST diameter error vs distance to the nearest clean frame
  fig5_riskcov       TEST risk-coverage of the predicted uncertainty (uncertainty_test.json)
  fig6_blink         TEST blink-locked diameter error traces (blink/test_results.json)
  fig7_dksize        DK-Occ error and signed bias by subject pupil-radius quartile
"""
import sys, json, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ROOT = HERE.parent; OUT = ROOT / 'research/amodal_occlusion_20261104'; FIG = OUT / 'paper/figs'
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.patches import Ellipse
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans'})
STY = {'ref': ('reference', '#2ca02c', '-'), 'label': ('official label', '#7f7f7f', '--'), 'pure': ('PuRe', '#d62728', '-'), 'cond': ('CondSeg-style', '#9467bd', '-'),
       'synth': ('synthetic occl.', '#8c564b', '-'), 'ellseg_zeroshot': ('EllSeg-all', '#ff7f0e', '-'), 'ellseg_tts': ('EllSeg + TTS', '#17becf', '-'),
       'ellseg_clean': ('EllSeg fine-tuned', '#bcbd22', '-'), 'tts': ('TTS (ours)', '#1f77b4', '-'), 'tts_only': ('TTS w/o $L_{vis}$', '#1f77b4', ':')}

def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True); fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight'); fig.savefig(FIG / f'{name}.png', dpi=300, bbox_inches='tight'); plt.close(fig); print('saved', name)

def ell_from_param(p):
    cx, cy, rho, ex, ey = [float(v) for v in p]; eps = min(math.hypot(ex, ey), 0.9); ab = math.exp(2 * rho); a = math.sqrt(ab / (1 - eps)); return cx, cy, a, a * (1 - eps), math.atan2(ey, ex) / 2

def draw(ax, e, key, lw=1.2):
    cx, cy, a, b, t = e; lab, c, ls = STY[key]; ax.add_patch(Ellipse((cx, cy), 2 * a, 2 * b, angle=math.degrees(t), fill=False, ec=c, ls=ls, lw=lw))

def crop(ax, img, cx, cy, w=220, h=165):
    ax.imshow(img, cmap='gray', extent=[0, 640, 480, 0], vmin=0, vmax=255, interpolation='bilinear'); ax.set_xlim(cx - w / 2, cx + w / 2); ax.set_ylim(cy + h / 2, cy - h / 2); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_lw(0.4)

def legend_handles(keys):
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], color=STY[k][1], ls=STY[k][2], lw=1.5, label=STY[k][0]) for k in keys]

def seedmean(get, arm):
    return float(np.mean([get(f'{arm}_s{s}') for s in range(3)]))

# ----------------------------------------------------------------------------------------------------------------------------
def fig1_qualitative():
    import torch, amodal_train as M, amodal_train2 as M2
    ds = M.Frames('test', False); rng = np.random.default_rng(2026); T = {k: np.load(OUT / 'test' / f'{k}_s0_pred.npz') for k in ['tts', 'cond']}
    pos = {int(j): n for n, j in enumerate(T['tts']['idx'])}; picks = []
    for s in [3, 6, 9, 12, 16, 19]:
        cand = [j for j in np.where((ds.m['subject'] == s) & (ds.cat == 3) & ds.valid & np.isfinite(ds.m['amodal_target']).all(1))[0] if int(j) in pos]; picks.append(int(rng.choice(cand)))
    es = M2.EllSegNet().cuda(); Z = M2.predict2(es, ds, np.array(picks), 'ellseg')['pupil']; del es
    fig, axs = plt.subplots(1, 6, figsize=(7.2, 1.2))
    for k, (ax, j) in enumerate(zip(axs, picks)):
        tgt = ds.m['amodal_target'][j]; crop(ax, ds._img(j), tgt[0], tgt[1])
        draw(ax, tuple(M.fit5(ds.m['landmarks'][j][20:28])), 'label'); draw(ax, ell_from_param(T['cond']['pupil'][pos[j]]), 'cond'); draw(ax, ell_from_param(Z[k]), 'ellseg_zeroshot')
        draw(ax, ell_from_param(T['tts']['pupil'][pos[j]]), 'tts', 1.4); draw(ax, tuple(tgt), 'ref', 1.0); ax.set_title(f'subject {ds.m["subject"][j]}', pad=2)
    fig.legend(handles=legend_handles(['ref', 'label', 'cond', 'ellseg_zeroshot', 'tts']), loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.06))
    fig.subplots_adjust(wspace=0.04); save(fig, 'fig1_qualitative'); (FIG / 'fig1_frames.json').write_text(json.dumps(dict(seed=2026, rule='one random state-5 frame with reference per TEST subject', cache_index=picks)), encoding='utf8')

def fig2_method():
    import amodal_train as M
    BC = ROOT / 'data/cache/amodal_blink'; mz = np.load(BC / 'val_meta.npz'); m = {k: mz[k] for k in mz.files}; ims = np.load(BC / 'val_images.npy', mmap_mode='r')
    key = {(int(s), int(r)): i for i, (s, r) in enumerate(zip(m['subject'], m['row']))}; r_ = lambda l: math.sqrt(l[2] * l[3]); pick = None
    for i in np.where((m['state'] == 5) & np.isfinite(m['label'][:, 0]))[0]:
        for g in (-1, 1):
            j = key.get((int(m['subject'][i]), int(m['row'][i]) + g))
            if j is not None and m['clean'][j] and r_(m['label'][i]) / r_(m['label'][j]) < 0.7: pick = (i, j, g); break
        if pick: break
    i, j, g = pick; fig, axs = plt.subplots(1, 3, figsize=(5.4, 1.75)); cx, cy = m['label'][j][0], m['label'][j][1]
    crop(axs[0], np.array(ims[j]), cx, cy); draw(axs[0], tuple(m['label'][j]), 'ref', 1.4); axs[0].set_title(f"clean frame t' = t{g:+d}\nlabel = full pupil", pad=2)
    crop(axs[1], np.array(ims[i]), cx, cy); draw(axs[1], tuple(m['label'][i]), 'label', 1.4); axs[1].set_title('occluded frame t (state 5)\nofficial label = visible part', pad=2)
    crop(axs[2], np.array(ims[i]), cx, cy); draw(axs[2], tuple(m['label'][j]), 'ref', 1.4); axs[2].set_title("TTS target for t\n= ellipse of t'", pad=2)
    fig.subplots_adjust(wspace=0.05); save(fig, 'fig2_method'); (FIG / 'fig2_frames.json').write_text(json.dumps(dict(split='val', subject=int(m['subject'][i]), row_t=int(m['row'][i]), gap=int(g))), encoding='utf8')

def fig3_labelbias():
    import torch, amodal_train as M
    LB = json.loads((OUT / 'label_bias_by_subject.json').read_text(encoding='utf8')); subs = sorted(LB, key=int)
    va = M.Frames('val', False); idx = M.val_subset(va); gx = torch.arange(160) * 4 + 1.5; gy = torch.arange(120) * 4 + 1.5; iou = {}
    for c in [0, 3]:
        v = []
        for k in idx[va.cat[idx] == c]:
            b = va[int(k)]
            if not torch.isfinite(b['amod']).all() or b['has_mask'] < 1: continue
            am = M.render(b['amod'][None], gx.float(), gy.float(), 0.5)[0] * b['masks'][0]; vis = b['masks'][1]; inter = (am * vis).sum(); v.append(float(inter / (am.sum() + vis.sum() - inter).clamp_min(1e-6)))
        iou[c] = np.array(v)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.0), gridspec_kw=dict(width_ratios=[1.7, 1]))
    col = {'train': '#bbbbbb', 'val': '#888888', 'test': '#1f77b4'}; x = np.arange(len(subs)); y = [LB[s].get('state5', {}).get('diam_bias_med_pct', np.nan) for s in subs]
    axs[0].bar(x, y, color=[col[LB[s]['split']] for s in subs], width=0.75); axs[0].axhline(0, color='k', lw=0.5); axs[0].set_xticks(x); axs[0].set_xticklabels(subs)
    axs[0].set_xlabel('subject'); axs[0].set_ylabel('state-5 label diameter bias (%)'); axs[0].set_title('(a) official labels of ≥50%-occluded pupils vs. adjacent clean frame', loc='left')
    axs[0].set_ylim(-58, 6)
    for s in ['2', '9']: axs[0].annotate('≈ amodal', (subs.index(s), 1), ha='center', va='bottom', fontsize=6)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color=col[k], label=k.upper()) for k in col], frameon=False, loc='lower center', ncol=3)
    bins = np.linspace(0, 1, 26); axs[1].hist(iou[0], bins=bins, color='#7f7f7f', alpha=0.6, label=f'clean (median {np.median(iou[0]):.2f})', density=True)
    axs[1].hist(iou[3], bins=bins, color='#d62728', alpha=0.6, label=f'state 5 (median {np.median(iou[3]):.2f})', density=True)
    axs[1].set_xlabel('IoU(amodal ∩ opening, visible label)'); axs[1].set_ylabel('density'); axs[1].set_title('(b) visibility assumption of $L_{vis}$ (VAL)', loc='left'); axs[1].legend(frameon=False, loc='upper left')
    fig.tight_layout(); save(fig, 'fig3_labelbias')

def fig4_deep():
    D = json.loads((OUT / 'deep_eval_test.json').read_text(encoding='utf8')); C = json.loads((OUT / 'test/classical_results.json').read_text(encoding='utf8'))
    bins = ['state5_d1-2', 'state5_d3-6', 'state5_d7-15']; x = np.arange(3); get = lambda r: [r[b]['absdiam_med_macro'] for b in bins]
    rows = {'label': get(D['label_modal']), 'pure': get(C['runs']['pure']['deep']), 'cond': np.mean([get(D[f'cond_s{s}']) for s in range(3)], 0),
            'synth': np.mean([get(D[f'synth_s{s}']) for s in range(3)], 0), 'ellseg_zeroshot': get(D['ellseg_all_zeroshot']),
            'ellseg_tts': np.mean([get(D[f'ellseg_tts_s{s}']) for s in range(3)], 0), 'tts': np.mean([get(D[f'tts_s{s}']) for s in range(3)], 0),
            'tts_only': np.mean([get(D[f'tts_only_s{s}']) for s in range(3)], 0)}
    floor = [D['label_modal'][f'floor_clean_span{d}']['absdiam_med_macro'] for d in (2, 5, 10)]   # interpolation applied to clean LABELS (reference noise)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for k, v in rows.items(): ax.plot(x, v, marker='o', ms=3, color=STY[k][1], ls=STY[k][2], label=STY[k][0], lw=1.4 if k.startswith('tts') else 1.0)
    ax.plot(x, floor, color='k', ls=':', marker='x', ms=3, lw=0.8, label='noise floor'); ax.set_xticks(x); ax.set_xticklabels(['1–2\n(supervised)', '3–6', '7–15'])
    ax.set_xlabel('frames to nearest clean frame (state 5, TEST)'); ax.set_ylabel('median |diameter error| (%)'); ax.set_ylim(0, 45)
    ax.legend(frameon=False, fontsize=6.3, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.3)); save(fig, 'fig4_deep')

def fig5_riskcov():
    U = json.loads((OUT / 'uncertainty_test.json').read_text(encoding='utf8')); cov = np.array(U['coverage']) * 100; v = U['seed_mean']['tts']
    fig, axs = plt.subplots(1, 2, figsize=(5.2, 2.0))
    for ax, (k, o, r, yl) in zip(axs, [('C5_unc', 'C5_oracle', 'C5_random', 'center error ≤ 5 px (%)'), ('D_unc', 'D_oracle', 'D_random', 'median |diameter error| (%)')]):
        ax.plot(cov, v[k], color=STY['tts'][1], lw=1.5, label='TTS, ranked by predicted uncertainty'); ax.plot(cov, v[o], color='k', ls='--', lw=0.8, label='oracle (ranked by true error)')
        ax.axhline(v[r], color='#7f7f7f', ls=':', lw=0.8, label='random rejection'); ax.set_xlabel('coverage (% of occluded frames kept)'); ax.set_ylabel(yl); ax.invert_xaxis()
    fig.tight_layout(); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=6.5, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 0.0)); save(fig, 'fig5_riskcov')

def fig6_blink():
    B = json.loads((OUT / 'blink/test_results.json').read_text(encoding='utf8'))['traces']; ms = np.arange(1, 13) * 1000 / 60
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=True)
    for j, ph in enumerate(['closing', 'opening']):
        for k in ['label', 'pure', 'cond', 'ellseg_zeroshot', 'tts']:
            y = np.array(B[k][ph]); xx = -ms[::-1] if ph == 'closing' else ms; yy = y[::-1] if ph == 'closing' else y
            axs[j].plot(xx, yy, color=STY[k][1], ls=STY[k][2], lw=1.6 if k == 'tts' else 1.1, label=STY[k][0])
        axs[j].axhline(0, color='k', lw=0.5); axs[j].axhspan(-5, 5, color='#dddddd', alpha=0.5, lw=0)
        axs[j].set_xlabel('ms before the first closed-eye frame' if ph == 'closing' else 'ms after the last closed-eye frame'); axs[j].set_title('(a) eyelid closing' if ph == 'closing' else '(b) eyelid opening', loc='left')
    axs[0].set_ylabel('diameter error vs. reference (%)'); axs[1].legend(frameon=False, loc='lower right'); fig.tight_layout(); save(fig, 'fig6_blink')

def fig7_dksize():
    C = ROOT / 'data/cache/dkocc'; mz = np.load(C / 'meta.npz'); m = {k: mz[k] for k in mz.files}; s = 640 / m['hw'][:, 0]; rr = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * s
    R = json.loads((OUT / 'dkocc/dkocc_results.json').read_text(encoding='utf8')); K = json.loads((OUT / 'dkocc/classical_results.json').read_text(encoding='utf8'))
    P = json.loads((OUT / 'dkocc/posthoc.json').read_text(encoding='utf8')); p5 = P['pupil_size']['ire_train_clean_radius_px640']['p5']
    def per(name, q):
        if name == 'pure': return {t: v[q] for t, v in K['runs']['pure']['metrics']['occ']['subjects'].items()}
        if name == 'ellseg_zeroshot': return {t: v[q] for t, v in R['ellseg_all_zeroshot']['occ']['subjects'].items()}
        sub = set.intersection(*[set(R[f'{name}_s{i}']['occ']['subjects']) for i in range(3)]); return {t: float(np.mean([R[f'{name}_s{i}']['occ']['subjects'][t][q] for i in range(3)])) for t in sub}
    T = sorted(per('tts', 'absdiam')); rad = {t: float(np.median(rr[(m['subject'] == t) & (m['kind'] == 'clean')])) for t in T}
    qs = np.percentile([rad[t] for t in T], [25, 50, 75]); edges = [-np.inf, *qs, np.inf]; groups = [[t for t in T if edges[i] <= rad[t] < edges[i + 1]] for i in range(4)]
    labels = [f'Q{i + 1}\n{min(rad[t] for t in g):.0f}–{max(rad[t] for t in g):.0f} px' for i, g in enumerate(groups)]
    keys = ['pure', 'cond', 'ellseg_zeroshot', 'ellseg_tts', 'tts']; x = np.arange(4)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for ax, q, yl in [(axs[0], 'absdiam', 'median |diameter error| (%)'), (axs[1], 'bias', 'signed diameter error (%)')]:
        for k in keys:
            d = per(k, q); ax.plot(x, [np.mean([d[t] for t in g if t in d]) for g in groups], marker='o', ms=3, color=STY[k][1], ls=STY[k][2], lw=1.5 if k == 'tts' else 1.0, label=STY[k][0])
        ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_xlabel('subject pupil radius quartile (640×480-equivalent px)'); ax.set_ylabel(yl)
        ax.axvspan(-0.4, 0.4, color='#f3d6d6', alpha=0.6, lw=0)
    axs[1].axhline(0, color='k', lw=0.5); axs[0].text(0, axs[0].get_ylim()[1] * 0.97, f'below IRE training\nrange (p5 = {p5:.0f} px)', ha='center', va='top', fontsize=6.3)
    axs[0].set_title('(a) DK-Occ occluded frames, error', loc='left'); axs[1].set_title('(b) signed error (+ = over-estimate)', loc='left')
    fig.tight_layout(); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=6.5, ncol=5, loc='upper center', bbox_to_anchor=(0.5, 0.0)); save(fig, 'fig7_dksize')

if __name__ == '__main__':
    names = sys.argv[1:] or [n for n in list(globals()) if n.startswith('fig') and callable(globals()[n])]
    for n in names: globals()[n]()
