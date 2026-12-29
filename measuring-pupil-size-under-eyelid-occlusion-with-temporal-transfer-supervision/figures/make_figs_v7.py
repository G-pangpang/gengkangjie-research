"""Redrawn main-text figures of manuscript v7 -> figs/v7/figN.{png,pdf}. Saved results only: no inference and no new analysis.
Every plotted mean that the paper prints is checked against the printed value (chk). Usage: python make_figs_v7.py [1 2 ...]"""
import json, math, sys, csv
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from scipy import stats
D = Path(__file__).resolve().parent; R = D.parent; O = D / 'figs/v7'; O.mkdir(exist_ok=True)
P = R / 'pkg_docs/project/research/amodal_occlusion_20261104'; F = R / 'analysis_inputs/figures_v7'; REV = P / 'revision_20261107'
BC = R / 'rev6/project/data/cache/amodal_blink'; BP = R / 'analysis_inputs/project/research/amodal_occlusion_20261104/blink/test/preds'
J = lambda p: json.loads(Path(p).read_text(encoding='utf8'))
INK, SEC, GRID, AX = '#191919', '#5c5c5c', '#e7e7e7', '#b5b5b5'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': AX, 'axes.linewidth': .8, 'xtick.color': SEC, 'ytick.color': SEC, 'axes.labelcolor': SEC,
                     'text.color': INK, 'xtick.major.size': 0, 'ytick.major.size': 0, 'pdf.fonttype': 42, 'axes.titlelocation': 'left', 'axes.unicode_minus': True, 'mathtext.fontset': 'custom', 'mathtext.it': 'Arial:italic', 'mathtext.rm': 'Arial'})
# entity -> name, colour, line style, marker (same everywhere; identity never by colour alone)
S = {'ref': ('Reference', '#23b14d', '-', 'o'), 'label': ('Official label', '#5f5f5f', (0, (3, 1.6)), 'D'), 'pure': ('PuRe', '#8c1d1d', '-', 'X'), 'modal': ('Label-trained', '#8a8a8a', '-', 'p'),
     'cond': ('CondSeg-style', '#b04a9e', '-', 's'), 'synth': ('Synthetic occlusion', '#00a888', '-', '^'), 'paste': ('Real-lid paste', '#c79200', '-', '*'), 'ellseg_zs': ('EllSeg, released', '#f47230', '-', 'v'),
     'ellseg_tts': ('EllSeg + TTS', '#0e3d7e', '-', 'P'), 'tts': ('TTS', '#1f6fd6', '-', 'o'), 'prior_subject_median': ('Subject size prior', '#5f5f5f', '-', 'h'), 'perfect_modal': ('Perfect visible-region fit', '#5f5f5f', '-', 'D')}
nchk = 0


def chk(v, paper, nd=1, what=''):
    global nchk; nchk += 1
    assert abs(round(float(v), nd) - paper) < 10 ** -nd * .51, (what, float(v), paper)


def tci(v):
    v = np.asarray(v, float); n = len(v); return float(v.mean()), float(stats.t.ppf(.975, n - 1) * v.std(ddof=1) / math.sqrt(n))


def save(fig, n):
    for e, k in (('png', dict(dpi=400)), ('pdf', {})): fig.savefig(O / f'fig{n}.{e}', facecolor='white', **k)
    plt.close(fig); print('fig', n, 'saved; checks so far', nchk)


def tag(ax, s, title='', x=0, y=1.0, dy=5):
    ax.annotate(s, (x, y), xycoords='axes fraction', xytext=(0, dy), textcoords='offset points', fontsize=9, fontweight='bold', ha='left', va='bottom')
    if title: ax.annotate(title, (x, y), xycoords='axes fraction', xytext=(12, dy), textcoords='offset points', fontsize=8.5, ha='left', va='bottom')


def par(p):   # (cx, cy, rho, ex, ey) -> cx, cy, a, b, theta
    cx, cy, rho, ex, ey = [float(v) for v in p]; e = min(math.hypot(ex, ey), .9); a = math.sqrt(math.exp(2 * rho) / (1 - e)); return cx, cy, a, a * (1 - e), math.atan2(ey, ex) / 2


def fit5(q):
    (cx, cy), (w, h), an = cv2.fitEllipse(np.asarray(q, np.float32)); return cx, cy, w / 2, h / 2, math.radians(an)


def ell(ax, e, key, lw=1.6, fill=0, ls=None):
    c = S[key][1]; col = '#ffffff' if key == 'label' else c
    if fill: ax.add_patch(Ellipse(e[:2], 2 * e[2], 2 * e[3], angle=math.degrees(e[4]), fc=c, ec='none', alpha=fill))
    ax.add_patch(Ellipse(e[:2], 2 * e[2], 2 * e[3], angle=math.degrees(e[4]), fill=False, ec=col, lw=lw, ls=ls or S[key][2], path_effects=[pe.Stroke(linewidth=lw + 1.1, foreground='#222222' if key == 'label' else '#ffffff', alpha=.75), pe.Normal()]))


def img(ax, im, cx, cy, w=200, h=150):
    lo, hi = np.percentile(im, [.5, 99.7]); ax.imshow(np.clip((im.astype(float) - lo) / max(hi - lo, 1), 0, 1), cmap='gray', extent=[0, 640, 480, 0], interpolation='bicubic', vmin=0, vmax=1.08)
    ax.set_xlim(cx - w / 2, cx + w / 2); ax.set_ylim(cy + h / 2, cy - h / 2); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]


def imkey(keys, names=None):
    return [Line2D([0], [0], color='#ffffff' if k == 'label' else S[k][1], ls=S[k][2], lw=1.8, label=(names or {}).get(k, S[k][0]), path_effects=[pe.Stroke(linewidth=3, foreground='#222222'), pe.Normal()] if k == 'label' else None) for k in keys]


def grid(ax, axis='y'): ax.grid(axis=axis, color=GRID, lw=.7); ax.set_axisbelow(True)


def persub(k, c='state5', q='absdiam'):
    T = J(P / 'test/test_results.json')
    if k == 'pure': r = [J(P / 'test/classical_results.json')['runs']['pure']['metrics']]
    elif k == 'paste': return None
    else: r = [T[{'label': 'label_modal', 'ellseg_zs': 'ellseg_all_zeroshot'}[k]]] if k in ('label', 'ellseg_zs') else [T[f'{k}_s{s}'] for s in range(3)]
    sub = ['3', '6', '9', '12', '16', '19']; return np.array([np.mean([x[c]['subjects'][s][q] for x in r]) for s in sub])


# ---------------------------------------------------------------------------------------------------------------- 1 idea
def fig1():
    m = np.load(BC / 'val_meta.npz') if (BC / 'val_meta.npz').exists() else None; f = J(F / 'fig2_frames.json'); v = np.load(F / 'ire_val_meta.npz')
    ims = np.load(BC / 'val_images.npy', mmap_mode='r')
    if m is None:
        import zipfile, io
        z = zipfile.ZipFile(next(R.glob('Measuring*.zip'))); nm = [n for n in z.namelist() if n.endswith('project/data/cache/amodal_blink/val_meta.npz')][0]; m = np.load(io.BytesIO(z.read(nm)))
    at = lambda r: int(np.where((m['subject'] == f['subject']) & (m['row'] == r))[0][0]); i, j = at(f['row_t']), at(f['row_t'] + f['gap']); A, B = np.array(ims[j]), np.array(ims[i]); full, vis = m['label'][j], m['label'][i]
    assert m['clean'][j] and m['state'][i] == 5; cx, cy = full[0], full[1]
    fig = plt.figure(figsize=(6.3, 3.95)); w, h, y = .285, .341, .525; xs = [.012, .3575, .703]
    ax = [fig.add_axes([x, y, w, h]) for x in xs]
    for a, im in zip(ax, (A, B, B)): img(a, im, cx, cy)
    ell(ax[0], full, 'ref', 1.9); ell(ax[1], vis, 'label', 1.9); ell(ax[2], full, 'ref', 1.9, .22)
    for a, t1, t2 in zip(ax, ('Unoccluded frame t′', 'Occluded frame t, 17 ms later', 'Frame t with its TTS target'), ('its label is the full pupil', 'its label covers the visible part only', 'the full pupil, hidden part included')):
        a.text(.5, -.045, t1, transform=a.transAxes, ha='center', va='top', fontsize=8.5, fontweight='bold'); a.text(.5, -.15, t2, transform=a.transAxes, ha='center', va='top', fontsize=7.8, color=SEC)
    fig.add_artist(FancyArrowPatch((xs[0] + w * .5, y + h + .008), (xs[2] + w * .5, y + h + .008), connectionstyle='arc3,rad=-.13', arrowstyle='-|>', mutation_scale=13, lw=1.8, color=S['ref'][1], transform=fig.transFigure))
    fig.text(.5, .981, 'copy the ellipse of the neighbouring frame', ha='center', va='top', fontsize=8.5)
    fig.text(.012, .985, 'a', fontsize=9.5, fontweight='bold', va='top'); fig.text(.034, .985, 'Training', fontsize=8.5, va='top')
    # inference on a held-out test frame (subject 16 of Figure 3)
    I = np.load(F / 'fig1_images.npy')[4]; idx = J(F / 'fig1_frames.json')['cache_index'][4]; Z = np.load(F / 'test_tts_s0_pred.npz'); e = par(Z['pupil'][list(Z['idx']).index(idx)]); y2, h2 = .02, .30; w2 = h2 * 3.95 / 6.3 * 4 / 3
    fig.add_artist(Line2D([.012, .988], [.372, .372], color=GRID, lw=.9, transform=fig.transFigure)); fig.text(.012, .352, 'b', fontsize=9.5, fontweight='bold', va='top'); fig.text(.034, .352, 'Inference', fontsize=8.5, va='top')
    c = [fig.add_axes([x, y2, w2, h2]) for x in (.155, .703 + w - w2)]
    for a in c: img(a, I, e[0], e[1], 220, 165)
    ell(c[1], e, 'tts', 1.9, .2); mid = y2 + h2 / 2; l, r_ = .155 + w2, .703 + w - w2
    b0 = l + .055; bw = r_ - l - .11; fig.add_artist(FancyBboxPatch((b0, mid - .065), bw, .13, boxstyle='round,pad=0,rounding_size=.012', mutation_aspect=6.3 / 3.95, fc='#eaf2fc', ec=S['tts'][1], lw=1, transform=fig.transFigure))
    fig.text(b0 + bw / 2, mid + .022, 'Pupil network', ha='center', va='center', fontsize=8.5, fontweight='bold'); fig.text(b0 + bw / 2, mid - .026, 'one frame in, full ellipse out', ha='center', va='center', fontsize=7.6, color=SEC)
    for p, q in ((l + .008, b0 - .006), (b0 + bw + .006, r_ - .008)): fig.add_artist(FancyArrowPatch((p, mid), (q, mid), arrowstyle='-|>', mutation_scale=11, lw=1.4, color=SEC, transform=fig.transFigure))
    save(fig, 1)


# ---------------------------------------------------------------------------------------------------------------- 2 bias
def ious():
    m = np.load(F / 'ire_val_meta.npz'); m = {k: m[k] for k in m.files}; st, mg = m['state'], np.where(np.isfinite(m['margin']), m['margin'], -1e9)
    cat = np.select([(st >= 1) & (st <= 4), st == 5, mg >= 8, mg >= 4], [4, 3, 0, 1], 2); ok = (cat == 4) | np.isfinite(m['landmarks']).all((1, 2)); r = np.random.default_rng(123); keep = []
    for s in np.unique(m['subject']):   # same draw as amodal_train.val_subset
        for c in range(4):
            k = np.where((m['subject'] == s) & (cat == c) & ok & np.isfinite(m['amodal_target']).all(1))[0]; keep += list(r.choice(k, min(400, len(k)), replace=False))
        k = np.where((m['subject'] == s) & (cat == 4))[0]; r.choice(k, min(100, len(k)), replace=False)
    gx, gy = np.meshgrid(np.arange(160) * 4 + 1.5, np.arange(120) * 4 + 1.5); out = {0: [], 3: []}
    for i in keep:
        if cat[i] not in out: continue
        L = m['landmarks'][i].astype(float); big = np.zeros((2, 480, 640), np.uint8); cv2.fillPoly(big[0], [np.round(L[:12] * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3); e = fit5(L[20:28])
        cv2.ellipse(big[1], ((e[0], e[1]), (2 * e[2], 2 * e[3]), math.degrees(e[4])), 1, -1); big[1] &= big[0]; op, vis = [cv2.resize(b.astype(np.float32), (160, 120), interpolation=cv2.INTER_AREA) for b in big]
        cx, cy, a, b, t = [float(v) for v in m['amodal_target'][i]]
        if a < b: a, b, t = b, a, t + math.pi / 2
        u, v = (gx - cx) * math.cos(t) + (gy - cy) * math.sin(t), -(gx - cx) * math.sin(t) + (gy - cy) * math.cos(t); q = np.sqrt((u / a) ** 2 + (v / b) ** 2 + 1e-8)
        am = 1 / (1 + np.exp(-np.clip((1 - q) * math.sqrt(a * b) / .5, -60, 60))) * op; I = (am * vis).sum(); out[cat[i]].append(I / max((am + vis).sum() - I, 1e-6))
    return {k: np.array(v) for k, v in out.items()}


def fig2():
    LB = J(P / 'label_bias_by_subject.json'); sub = sorted(LB, key=lambda s: LB[s]['state5']['diam_bias_med_pct']); y = np.array([LB[s]['state5']['diam_bias_med_pct'] for s in sub]); te = np.array([LB[s]['split'] == 'test' for s in sub])
    assert len(sub) == 18 and (y < -30).sum() == 16; chk(-y[:16].max(), 32, 0); chk(-y[:16].min(), 46, 0); chk(y[te].mean(), -29.8, 1, 'bias'); v = ious(); chk(np.median(v[0]), .94, 2); chk(np.median(v[3]), .67, 2)
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.45), gridspec_kw=dict(width_ratios=[1.75, 1], left=.085, right=.99, bottom=.19, top=.87, wspace=.24)); a, b = ax; x = np.arange(18)
    a.bar(x, y, width=.66, color=np.where(te, S['label'][1], '#bdbdbd')); a.axhline(0, color=INK, lw=.8); a.set_xticks(x); a.set_xticklabels(sub); a.set_xlabel('Subject'); a.set_ylabel('Diameter bias of the label (%)'); a.set_ylim(-52, 6); a.set_yticks([0, -10, -20, -30, -40, -50]); a.spines['bottom'].set_visible(False); a.set_xlim(-.7, 17.7); grid(a)
    a.text(16.5, -3, 'near-\namodal', ha='center', va='top', fontsize=7.5, color=SEC); tag(a, 'a', 'Labels of heavily occluded pupils are too small')
    a.legend(handles=[Rectangle((0, 0), 1, 1, color=S['label'][1], label='test subjects'), Rectangle((0, 0), 1, 1, color='#bdbdbd', label='training and validation')], frameon=False, loc='lower right', bbox_to_anchor=(1.01, -.02), handlelength=1, handleheight=1)
    bins = np.linspace(0, 1, 26)
    for c, col in ((0, '#bdbdbd'), (3, S['cond'][1])): b.hist(v[c], bins, weights=np.full(len(v[c]), 100 / len(v[c])), color=col, rwidth=.9)
    b.set_xlabel('IoU with the annotated visible pupil'); b.set_ylabel('Frames (%)'); b.set_ylim(0, 100); b.set_xlim(0, 1.01); b.set_xticks([0, .2, .4, .6, .8, 1]); b.set_xticklabels(['0', '0.2', '0.4', '0.6', '0.8', '1']); grid(b); b.text(.88, 88, 'unoccluded\nmedian 0.94', ha='right', va='center', fontsize=7.5); b.text(.55, 20, 'heavily occluded\nmedian 0.67', ha='center', va='bottom', fontsize=7.5)
    tag(b, 'b', 'The visibility assumption fails'); save(fig, 2)


# ---------------------------------------------------------------------------------------------------------------- 3 main result
def fig3():
    fr = J(F / 'fig1_frames.json')['cache_index']; I = np.load(F / 'fig1_images.npy'); m = np.load(F / 'ire_test_meta.npz'); Z = {k: np.load(F / f'test_{k}_s0_pred.npz') for k in ('tts', 'cond')}; pos = {int(j): n for n, j in enumerate(Z['tts']['idx'])}
    fig = plt.figure(figsize=(6.3, 5.0)); w = .148; h = w * 6.3 / 5.0 * .78; x0 = .062
    for n, j in enumerate(fr):
        tgt = m['amodal_target'][j]
        for r, y in enumerate((.79, .79 - h - .012)):
            a = fig.add_axes([x0 + n * (w + .0085), y, w, h]); img(a, I[n], tgt[0], tgt[1], 190, 148.2); ell(a, tgt, 'ref', 1.2)
            if r == 0: ell(a, par(Z['cond']['pupil'][pos[j]]), 'cond', 1.4); ell(a, fit5(m['landmarks'][j][20:28]), 'label', 1.1); a.set_title(f"Subject {m['subject'][j]}", loc='center', pad=3, fontsize=8, color=SEC)
            else: ell(a, par(Z['tts']['pupil'][pos[j]]), 'tts', 1.6)
            if n == 0: a.text(-.09, .5, ('Modal', 'TTS')[r], rotation=90, transform=a.transAxes, ha='right', va='center', fontsize=8.5, fontweight='bold')
    fig.text(.012, .985, 'a', fontsize=9.5, fontweight='bold', va='top')
    fig.legend(handles=imkey(['ref', 'label', 'cond', 'tts'], {'ref': 'Reference (neighbouring frame)'}), loc='center', bbox_to_anchor=(.53, .79 - h - .045), ncol=4, frameon=False, handlelength=2.2, columnspacing=1.8)
    ax = fig.add_axes([.215, .085, .625, .43]); K = [('label', 29.9), ('pure', 32.8), ('modal', 30.0), ('cond', 25.1), None, ('synth', 9.5), ('ellseg_zs', 8.8), None, ('tts', 5.9), ('ellseg_tts', 5.7)]; yy = 0; pos_ = {}
    for k in K:
        if k is None: yy += .55; continue
        k, paper = k; v = persub(k); mu, ci = tci(v); chk(mu, paper, 1, k); c = S[k][1]; pos_[k] = yy; hi = k in ('tts', 'ellseg_tts')
        ax.barh(yy, mu, height=.62, color=c, alpha=.95 if hi else .28, lw=0); ax.plot(v, np.full(6, yy) + np.linspace(-.17, .17, 6), 'o', ms=3.6, mfc=c, mec='white', mew=.6, zorder=3)
        ax.text(max(v.max(), mu) + 1.1, yy, f'{paper:.1f}', va='center', fontsize=8.5, fontweight='bold' if hi else 'normal'); yy += 1
    ax.set_yticks(list(pos_.values())); ax.set_yticklabels([S[k][0] for k in pos_], color=INK, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 52); ax.set_xlabel('Median diameter error on heavily occluded frames (%)'); grid(ax, 'x'); ax.spines['left'].set_visible(False)
    for t in ax.get_yticklabels():
        if 'TTS' in t.get_text(): t.set_fontweight('bold')
    for a0, b0, t in (('label', 'cond', 'measure the\nvisible part'), ('synth', 'ellseg_zs', 'estimate the\nfull pupil'), ('tts', 'ellseg_tts', 'trained with\nTTS')):
        p, q = pos_[a0] - .36, pos_[b0] + .36; ax.plot([1.012, 1.012], [p, q], transform=ax.get_yaxis_transform(), color=AX, lw=1.2, clip_on=False); ax.text(1.03, (p + q) / 2, t, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=8, color=SEC)
    ax.annotate('b', (0, 1), xycoords=('figure fraction', 'axes fraction'), xytext=(5.5, 0), textcoords='offset points', fontsize=9.5, fontweight='bold', va='bottom'); save(fig, 3)


# ---------------------------------------------------------------------------------------------------------------- 4 deep occlusion
def fig4():
    A = J(REV / 'deep_rev.json'); B = ['d1-2', 'd3-6', 'd7-15']; paper = {'tts': (None, 8.4, 9.8), 'synth': (None, None, 15.4), 'ellseg_zs': (None, None, 17.9), 'cond': (None, None, 29.8)}
    fig, ax = plt.subplots(figsize=(4.7, 2.9), gridspec_kw=dict(left=.115, right=.735, bottom=.2, top=.97)); x = np.arange(3); ax.axvspan(-.42, .42, color='#eaf2fc', lw=0); ax.text(0, 51.5, 'training targets', ha='center', fontsize=7.5, color=SEC); ax.text(1.5, 51.5, 'no training targets', ha='center', fontsize=7.5, color=SEC)
    for k, o in (('label', -.16), ('cond', -.08), ('ellseg_zs', .08), ('synth', 0), ('tts', .16)):
        a = [A['arms'][k][b] for b in B]; mu = np.array([v['macro'] for v in a]); ci = np.array([v['ci_t'] for v in a]); hi = k == 'tts'
        for v, p in zip(mu, paper.get(k, ())): p is None or chk(v, p, 1, k)
        ax.errorbar(x + o, mu, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=S[k][1], ls=S[k][2], marker=S[k][3], ms=6 if hi else 5, mec='white', mew=.7, lw=2.4 if hi else 1.4, elinewidth=1.2 if hi else .8, zorder=5 if hi else 3)
        ax.annotate(S[k][0], (2 + o, mu[2]), xytext=(2.33, mu[2] + {'ellseg_zs': 1.2, 'synth': -1.2}.get(k, 0)), va='center', fontsize=8, fontweight='bold' if hi else 'normal', annotation_clip=False, arrowprops=dict(arrowstyle='-', color=GRID, lw=.8, shrinkA=1, shrinkB=5))
    n = [A['matched_near_blink'][b]['macro'] for b in B]; chk(n[0], .7); chk(n[2], 1.2); ax.fill_between([-.42, 2.28], 0, 1.2, color='#cfcfcf', lw=0); ax.text(2.33, .7, 'Reference noise', va='center', fontsize=7.5, color=SEC)
    ax.set_xticks(x); ax.set_xticklabels([f'{t}\nn = {A["counts"]["state5_" + b]:,}' for t, b in zip(('1–2', '3–6', '7–15'), B)]); ax.set_xlabel('Frames to the nearest unoccluded frame'); ax.set_ylabel('Median diameter error (%)'); ax.set_ylim(0, 55); ax.set_xlim(-.42, 2.28); grid(ax); save(fig, 4)


# ---------------------------------------------------------------------------------------------------------------- 5 pupil size
def fig5():
    z = np.load(R / 'analysis_inputs/project/data/cache/dkocc/meta.npz'); m = {k: z[k] for k in z.files}; RS = J(P / 'dkocc/dkocc_results.json'); U = sorted(set.intersection(*[set(RS[f'tts_s{s}']['occ']['subjects']) for s in range(3)])); assert len(U) == 95
    rad = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * 640 / m['hw'][:, 0]; occ, cl = m['kind'] == 'occ', m['kind'] == 'clean'; su = m['subject']; size = {u: float(np.median(rad[(su == u) & cl])) for u in U}; q = np.percentile(list(size.values()), [25, 50, 75]); g = {u: int(np.searchsorted(q, size[u])) for u in U}
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.65), gridspec_kw=dict(left=.082, right=.99, bottom=.2, top=.785, wspace=.22))
    for a in ax: a.axvspan(-.42, .42, color='#f3f0ea', lw=0); a.set_xlim(-.42, 3.42)
    for k, o in (('cond', -.13), ('synth', -.045), ('ellseg_zs', .045), ('tts', .13)):
        fs = ['ellseg_all_zeroshot'] if k == 'ellseg_zs' else [f'{k}_s{s}' for s in range(3)]; pr = [2 * np.exp(np.load(F / f'dk_{f}.npy')[:, 2].astype(float)) for f in fs]; rel, ab = {}, {}
        for u in U: mk = (su == u) & occ; d = 2 * rad[mk]; rel[u] = np.mean([np.median(p[mk] / d - 1) * 100 for p in pr]); ab[u] = np.mean([np.median(np.abs(p[mk] - d)) for p in pr])
        hi = k == 'tts'
        for a, D_ in zip(ax, (rel, ab)):
            s = [tci([D_[u] for u in U if g[u] == i]) for i in range(4)]; a.errorbar(np.arange(4) + o, [v[0] for v in s], yerr=[v[1] for v in s], color=S[k][1], ls=S[k][2], marker=S[k][3], ms=6 if hi else 5, mec='white', mew=.7, lw=2.4 if hi else 1.4, elinewidth=1.2 if hi else .8, zorder=5 if hi else 3, label=S[k][0])
            if hi and D_ is rel: chk(s[0][0], 21, 0, 'Q1')
    n = [sum(v == i for v in g.values()) for i in range(4)]; lab = [f"{min(size[u] for u in U if g[u] == i):.0f}–{max(size[u] for u in U if g[u] == i):.0f} px\nn = {n[i]}" for i in range(4)]
    for a in ax: a.set_xticks(range(4)); a.set_xticklabels(lab); grid(a); a.set_xlabel('Pupil radius of the unit (quartiles)')
    ax[0].axhline(0, color=INK, lw=.8); ax[0].set_ylabel('Signed diameter error (%)'); ax[1].set_ylabel('Median diameter error (px)'); ax[1].set_ylim(0, 30); ax[0].set_ylim(-30, 30); ax[0].text(.47, 25, 'smaller than the\ntraining pupils', fontsize=7.5, color=SEC, va='center', ha='left')
    tag(ax[0], 'a', 'Signed error'); tag(ax[1], 'b', 'Absolute error'); fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.53, 1.0), ncol=4, frameon=False, columnspacing=1.8); save(fig, 5)


# ---------------------------------------------------------------------------------------------------------------- 6 composites
def fig6():
    RR = J(F / 'ltb_test_results.json')['runs']; ims = np.load(F / 'ltb_test_images.npy', mmap_mode='r'); mz = np.load(F / 'ltb_test_meta.npz'); PZ = np.load(F / 'ltb_test_preds.npz'); r = np.random.default_rng(2026); hv = np.where(mz['f'] >= .5)[0]; assert len(hv) == 635 and len(mz['f']) == 1126
    pick = [int(r.choice(hv[mz['subject'][hv] == s])) for s in sorted(set(mz['subject'][hv]))[:3]]; fig = plt.figure(figsize=(6.3, 4.55)); w = .305; h = w * .75 * 6.3 / 4.55
    for j, i in enumerate(pick):
        a = fig.add_axes([.012 + j * (w + .0305), .665, w, h * .92]); e = mz['truth'][i]; img(a, np.array(ims[i]), e[0], e[1], 200, 138); ell(a, e, 'ref', 1.8)
        for k, n in (('cond_s0', 'cond'), ('synth_s0', 'synth'), ('tts_s0', 'tts')): ell(a, par(PZ[k][i]), n, 1.5, ls=(0, (1.2, 1.1)) if n == 'synth' else None)
        a.text(.03, .955, f"{mz['f'][i] * 100:.0f}% covered", transform=a.transAxes, va='top', fontsize=7.8, bbox=dict(fc='white', ec='none', alpha=.85, pad=1.6)); j or a.annotate('a', (0, 1), xycoords='axes fraction', xytext=(0, 3), textcoords='offset points', fontsize=9.5, fontweight='bold')
    hd = imkey(['ref', 'cond', 'synth', 'tts'], {'ref': 'Known full pupil'}); hd[2].set_linestyle((0, (1.2, 1.1)))
    fig.legend(handles=hd, loc='center', bbox_to_anchor=(.5, .628), ncol=4, frameon=False, handlelength=2.2)
    ax = fig.add_axes([.235, .1, .735, .455]); K = [('perfect_modal', None), ('cond', 27.0), ('prior_subject_median', None), ('tts', 6.8), ('ellseg_zs', 6.7), ('ellseg_tts', 6.0), ('paste', 5.0), ('synth', 4.7)]
    for y, (k, p) in enumerate(K):
        ks = [k] if k in RR else [f'{k}_s{s}' for s in range(3)]; sub = sorted(RR[ks[0]]['heavy'], key=int); v = np.array([np.mean([RR[x]['heavy'][s]['absdiam'] for x in ks]) for s in sub]); mu, ci = tci(v); p is None or chk(mu, p, 1, k); c = S[k][1]
        ax.plot([mu - ci, mu + ci], [y, y], color=c, lw=2, alpha=.45, solid_capstyle='round'); ax.plot(v, [y] * len(v), 'o', ms=3.4, color=c, alpha=.45, mec='none'); ax.plot(mu, y, S[k][3], ms=8 if k != 'paste' else 11, color=c, mec='white', mew=.8, zorder=4); ax.text(max(mu + ci, v.max()) + .8, y, f'{mu:.1f}', va='center', fontsize=8)
    ax.set_yticks(range(len(K))); ax.set_yticklabels([S[k][0] for k, _ in K], color=INK, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 44); ax.set_xlabel('Median diameter error on heavy composites (%)'); grid(ax, 'x'); ax.spines['left'].set_visible(False)
    ax.annotate('b', (0, 1), xycoords=('figure fraction', 'axes fraction'), xytext=(5.5, 0), textcoords='offset points', fontsize=9.5, fontweight='bold'); save(fig, 6)


# ---------------------------------------------------------------------------------------------------------------- 7 summary
def fig7():
    from matplotlib.colors import LinearSegmentedColormap
    L = list(csv.reader(open(D / 'figs/reference_matrix_data.csv', encoding='utf8')))[1:]; V = np.array([[float(x) for x in r[2:9]] for r in L]); order = [0, 1, 2, 3, 4, 6, 5]; V = V[:, order]
    cols = ['CondSeg-\nstyle', 'Synthetic\nocclusion', 'Synthetic,\ndeep', 'Real-lid\npaste', 'EllSeg,\nreleased', 'TTS', 'EllSeg\n+ TTS']
    rows = [('Heavy occlusion', 'neighbouring frame'), ('Deep occlusion, 7–15 frames', 'interpolated diameter'), ('Second device (DK-Occ)', 'neighbouring frame'), ('Third device, ≥ 50% covered', 'annotated by another group'), ('Third device, ≥ 80% covered', 'annotated by another group'), ('Lid-transplant composites', 'known full pupil')]; V = V[[0, 1, 3, 4, 5, 2]]
    best = V[:, 1:].min(1, keepdims=True); q = np.clip(V / best, 1, 3); cm = LinearSegmentedColormap.from_list('s', ['#e4effc', '#9dc8f7', '#519ced', '#2370cd', '#0e3d7e']); fig = plt.figure(figsize=(6.3, 3.25)); ax = fig.add_axes([.3, .03, .69, .76]); ax.set_xlim(-.5, 6.72); ax.set_ylim(6.0, -.5)
    X = [0, 1.15, 2.15, 3.15, 4.15, 5.3, 6.3]; ax.set_xlim(-.5, 6.8); Y = [0, 1, 2, 3, 4, 5.25]; ax.set_ylim(5.75, -.5); ax.axis('off')
    for i in range(6):
        jb = 1 + int(np.argmin(V[i, 1:]))
        for j in range(7):
            ax.add_patch(FancyBboxPatch((X[j] - .45, Y[i] - .42), .9, .84, boxstyle='round,pad=0,rounding_size=.07', fc=cm((q[i, j] - 1) / 2), ec=INK if j == jb else 'none', lw=1.7)); ax.text(X[j], Y[i], f'{V[i, j]:.1f}', ha='center', va='center', fontsize=9, fontweight='bold' if j == jb else 'normal', color='white' if q[i, j] > 1.85 else INK)
        ax.text(-.62, Y[i] - .13, rows[i][0], ha='right', va='center', fontsize=8.3); ax.text(-.62, Y[i] + .22, rows[i][1], ha='right', va='center', fontsize=7.2, color=SEC)
    for j, c in enumerate(cols): ax.text(X[j], -.56, c, ha='center', va='bottom', fontsize=8, fontweight='bold' if 'TTS' in c else 'normal')
    for a, b, t in ((0, 0, 'Visible part'), (1, 4, 'Other amodal methods'), (5, 6, 'Trained with TTS')): ax.plot([X[a] - .45, X[b] + .45], [-1.42] * 2, color=AX, lw=1, clip_on=False); ax.text((X[a] + X[b]) / 2, -1.5, t, ha='center', va='bottom', fontsize=7.8, color=SEC)
    ax.text(-.62, -1.5, 'Test and reference', ha='right', va='bottom', fontsize=7.8, color=SEC); save(fig, 7)


# ---------------------------------------------------------------------------------------------------------------- 8 blink
def fig8():
    m = np.load(BC / 'test_meta.npz'); m = {k: m[k] for k in m.files}; E = np.load(R / 'analysis_inputs/project/data/cache/amodal_blink/test_episodes.npy'); I = np.load(BC / 'test_images.npy', mmap_mode='r'); T = J(REV / 'blink_rev.json')['traces']
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(m['subject'], m['row']))}; X = {k: np.load(BP / f'{f}.npy') for k, f in (('pure', 'pure'), ('tts', 'tts_s0'))}; lr = np.sqrt(m['label'][:, 2] * m['label'][:, 3]); ref = np.where(m['episode'] >= 0, m['ref_r'], np.where(m['clean'], lr, np.nan))
    err = {k: (np.exp(v[:, 2]) / ref - 1) * 100 for k, v in X.items()}; err['label'] = (lr / ref - 1) * 100; best = None
    # example: among episodes with 3-6 closed frames and 12 usable frames on both sides, the one whose signed errors (label, PuRe, TTS; 3 frames on each side) are closest to the subject-averaged traces
    for ep in E:
        s, c0, c1 = int(ep[0]), int(ep[3]), int(ep[4])
        if not 3 <= c1 - c0 + 1 <= 6: continue
        a, b = [key.get((s, c0 - k)) for k in range(1, 13)], [key.get((s, c1 + k)) for k in range(1, 13)]
        if None in a or None in b or any(m['state'][i] not in (0, 5) or not np.isfinite(ref[i]) for i in a + b): continue
        dist = sum(abs(err[k][ii[n]] - T[k][ph]['mean'][n]) for k in ('label', 'pure', 'tts') for ph, ii in (('closing', a), ('opening', b)) for n in range(3))
        if best is None or dist < best[0]: best = (dist, s, c0, c1, a, b)
    _, s, c0, c1, a, b = best; nc = c1 - c0 + 1; print('example episode: subject', s, 'closed rows', c0, c1, 'distance', round(best[0], 1)); (O / 'fig8_example.json').write_text(json.dumps(dict(subject=s, first_closed=c0, last_closed=c1)), encoding='utf8')
    fig = plt.figure(figsize=(6.3, 6.5)); rows = [c0 - 3, c0 - 2, c0 - 1, c0 + nc // 2, c1 + 1, c1 + 2, c1 + 3]; w = .1275; h = w * .82 * 6.3 / 6.5; x0 = .072; gp = (.99 - x0 - 7 * w) / 6; lab = ['−50 ms', '−33 ms', '−17 ms', 'closed', '+17 ms', '+33 ms', '+50 ms']; cx, cy = m['label'][a[5]][:2]
    for n, r in enumerate(rows):
        i = key[(s, r)]; ax = fig.add_axes([x0 + n * (w + gp), .845, w, h]); img(ax, np.array(I[i]), cx, cy + 8, 190, 155.8); ax.set_title(lab[n], loc='center', fontsize=7.8, pad=3, color=SEC)
        if n != 3: ell(ax, par(X['pure'][i]), 'pure', 1.5); ell(ax, par(X['tts'][i]), 'tts', 1.7)
    fig.text(.008, .985, 'a', fontsize=9.5, fontweight='bold', va='top'); L = fig.add_axes([x0, .555, .99 - x0, .255]); t = lambda r: (r - c0) * 1000 / 60; rr = np.arange(c0 - 12, c1 + 13); ii = [key[(s, int(r))] for r in rr]; op = np.array([m['state'][i] in (0, 5) for i in ii]); tt = np.array([t(r) for r in rr]); dm = lambda r_: 2 * np.asarray(r_)
    rf = np.array([dm(ref[i]) for i in ii]); L.axvspan(t(c0) - 8.3, t(c1) + 8.3, color='#e9e9e9', lw=0); L.text((t(c0) + t(c1)) / 2, .06, 'eye closed', transform=L.get_xaxis_transform(), ha='center', fontsize=7.5, color=SEC); L.plot(tt, rf, color=S['ref'][1], lw=3.2, alpha=.45, label='Reference')
    for k in ('pure', 'tts'): y = np.where(op, [dm(np.exp(X[k][i, 2])) for i in ii], np.nan); L.plot(tt, y, color=S[k][1], lw=2.2 if k == 'tts' else 1.6, marker=S[k][3], ms=5 if k == 'tts' else 5.5, mec='white', mew=.6, label=S[k][0])
    lo, hi_ = np.nanmin([dm(np.exp(X['pure'][i, 2])) for i, o in zip(ii, op) if o]), np.nanmax(rf); sp = hi_ - lo; L.set_ylim(lo - .12 * sp, hi_ + .62 * sp); L.set_xlim(tt[0] - 5, tt[-1] + 5)
    for y, ms, k, tx in ((hi_ + .49 * sp, 100, None, '100 ms margin'), (hi_ + .25 * sp, 17, 'tts', '17 ms margin, enough for TTS')):
        for p0, sg in ((t(c0), -1), (t(c1), 1)): L.plot([p0 + sg * 8.3, p0 + sg * (ms + 8.3)], [y, y], color=S[k][1] if k else '#9a9a9a', lw=6, solid_capstyle='butt')
        L.text(t(c1) + ms + 14, y, tx, va='center', fontsize=7.8)
    L.set_ylabel('Pupil diameter (px)'); L.set_xlabel('Time from the first closed frame (ms)'); grid(L); L.legend(frameon=False, loc='lower left', ncol=1, bbox_to_anchor=(0, 0)); tag(L, 'b', x=0, y=1, dy=-2) if False else fig.text(.008, .815, 'b', fontsize=9.5, fontweight='bold', va='top')
    ms = np.arange(1, 13) * 1000 / 60; axs = [fig.add_axes([x0, .075, .275, .355]), fig.add_axes([x0 + .295, .075, .275, .355])]
    for ax, ph in zip(axs, ('closing', 'opening')):
        sg = -1 if ph == 'closing' else 1; ax.axhspan(-5, 5, color='#efefef', lw=0); ax.axhline(0, color=AX, lw=.8)
        for k in ('label', 'pure', 'cond', 'ellseg_zeroshot', 'tts'):
            q = T[k][ph]; n = k.replace('zeroshot', 'zs'); ax.fill_between(sg * ms, q['ci_lo'], q['ci_hi'], color=S[n][1], alpha=.13, lw=0); ax.plot(sg * ms, q['mean'], color=S[n][1], ls=S[n][2], lw=2.6 if k == 'tts' else 1.4, marker=S[n][3], markevery=[0], ms=5.5, mec='white', mew=.6, zorder=5 if k == 'tts' else 3, label=S[n][0])
            if ph == 'opening': k in ('pure', 'cond') and chk(-q['mean'][0], 36, 0, k); k == 'ellseg_zeroshot' and chk(-q['mean'][0], 15, 0); k == 'tts' and chk(-q['mean'][0], 6, 0)
        ax.set_ylim(-50, 10); grid(ax); ax.set_xticks([-200, -150, -100, -50] if sg < 0 else [50, 100, 150, 200]); ax.set_xlabel('ms before closure' if sg < 0 else 'ms after reopening')
    axs[0].set_ylabel('Signed diameter error (%)'); axs[1].set_yticklabels([]); axs[0].legend(frameon=False, loc='lower left', fontsize=7.4, handlelength=2.4, bbox_to_anchor=(-.01, -.01)); axs[0].annotate('All 1,430 blink episodes', (0, 1), xycoords='axes fraction', xytext=(0, 5), textcoords='offset points', fontsize=8.5); fig.text(.008, .455, 'c', fontsize=9.5, fontweight='bold', va='top')
    B = fig.add_axes([.775, .075, .205, .355]); K = [('label', 13.5, 'Labels\n100 ms'), ('pure', 9.3, 'PuRe\n100 ms'), ('tts', 9.0, 'TTS\n100 ms'), ('tts', 3.8, 'TTS\n17 ms')]; sup = (D / 'supplement_v5_6.md').read_text(encoding='utf8')
    for n in ('| 100 ms, state 5 missing | 13.5 |', '| **TTS** | 17 ms | 3.8 |', '| **TTS** | 100 ms | 9.0 |'): assert n in sup
    assert '| 100 ms | 9.3 |' in sup
    for n, (k, v, t_) in enumerate(K): B.bar(n, v, width=.64, color=S[k][1], alpha=1 if n == 3 else .4, lw=0); B.text(n, v + .3, f'{v:.1f}', ha='center', fontsize=8.5, fontweight='bold' if n == 3 else 'normal')
    B.set_xticks(range(4)); B.set_xticklabels([k[2] for k in K], fontsize=6.6); B.set_ylim(0, 16); B.set_yticks([]); B.spines['left'].set_visible(False); B.annotate('Samples removed (%)', (0, 1), xycoords='axes fraction', xytext=(-3, 5), textcoords='offset points', fontsize=8.5); fig.text(.735, .455, 'd', fontsize=9.5, fontweight='bold', va='top'); save(fig, 8)


for n in (sys.argv[1:] or '12345678'): globals()[f'fig{n}']()
