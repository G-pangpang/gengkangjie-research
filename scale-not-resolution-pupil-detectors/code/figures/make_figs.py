"""All six main-text figures in one style (2026-12-24). Reads frozen results only; no detector is run and no number changes.

  python -I make_figs.py [1 2 3 4 5 6]      -> out/figN_*.pdf + .png, out/plotted_values.json

Colour carries one meaning throughout: orange = scale lost / unchanged pipeline, blue = scale kept or restored.
Detectors (Figs. 3 and 6) use a separate set of three colours, and line style or marker repeats the distinction.
Pooled curve of Fig. 4b: recomputed from the frozen per-image results (cluster bootstrap, 5,000 replicates, seed 0).
"""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent; R = HERE.parent; OUT = HERE / 'out'; OUT.mkdir(exist_ok=True)
PK = R / 'pkg/project'; P1 = PK / 'research/v2_phase1_20261104'
J = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
ORANGE, BLUE, BLUE2 = '#e8590c', '#2370cd', '#84b9f3'
DET = {'3DeepVOG': ('#6a4ce2', '-', 'o'), 'RITnet': ('#00a383', '--', '^'), 'PuRe': ('#c97f00', ':', 's')}
INK, INK2, MUTED, GRID, AXIS = '#191919', '#555555', '#858585', '#ebebeb', '#b8b8b8'
WARM, COOL = '#fdf1ea', '#eef5fd'
W = 7.16; D_SRC = 43.9257; VALUES = {}
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7.5, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': AXIS, 'ytick.color': AXIS,
                     'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'axes.linewidth': .7, 'xtick.major.width': .7, 'ytick.major.width': .7,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.8, 'lines.markersize': 5, 'lines.solid_capstyle': 'round',
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True, 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic'})


def line(ax, x, y, col, mk='o', ls='-', **k):
    return ax.plot(x, y, ls=ls, color=col, marker=mk, mec='white', mew=.8, **k)[0]


def pct(ax, label=None):
    ax.set_ylim(-4, 105); ax.set_yticks([0, 25, 50, 75, 100]); ax.grid(axis='y', color=GRID, lw=.7)
    if label: ax.set_ylabel(label)


def logx(ax, ticks, lim):
    ax.set_xscale('log'); ax.minorticks_off(); ax.set_xticks(ticks); ax.set_xticklabels([f'{t:g}' for t in ticks]); ax.set_xlim(*lim)


def letter(fig, x, y, s, title=''):
    fig.text(x, y, s, fontsize=11, fontweight='bold', va='baseline'); fig.text(x + .024, y, title, fontsize=8.5, va='baseline')


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', facecolor='white'); fig.savefig(OUT / f'{name}.png', facecolor='white', dpi=200); plt.close(fig); print('wrote', name, flush=True)


# ---------------------------------------------------------------- example image (PupilEXT demonstration data, CC BY 4.0)
def example():
    """Same image as in the earlier versions: most typical pupil size among the images the legacy pipeline missed and v1.0 located."""
    import cv2, zipfile
    X = PK / 'research/v2_external_20261105/pupilext'; cache = HERE / 'example_pupilext.npz'
    items = J(X / 'annotation_set.json')['items']
    A = {r['item']: r for r in (json.loads(l) for l in (X / 'annotations/A_pass1.jsonl').read_text(encoding='utf8').splitlines() if l.strip())}
    Z = {c: dict(np.load(X / f'pred/original/{c}.npz')) for c in ('cam0', 'cam1')}; cand = []
    for it in items:
        r = A[it['item']]
        if r['state'] != 'visible': continue
        z = Z[it['cam']]; i = it['frame']; g = np.array(r['ellipse'][:2]); D = max(r['ellipse'][2:4])
        if np.linalg.norm(z['centre3'][i, 0] - g) > .1 * D and np.linalg.norm(z['centre'][i] - g) <= .1 * D: cand.append((D, it, r, i, z))
    med = float(np.median([c[0] for c in cand])); D, it, r, i, z = min(cand, key=lambda c: (abs(c[0] - med), c[1]['item']))
    if not cache.exists():
        zf = PK / 'data/PupilEXT' / {'cam0': 'Stereo_camera_recording_Part_2_CAM0.zip', 'cam1': 'Stereo_camera_recording_Part_3_CAM1.zip'}[it['cam']]
        with zipfile.ZipFile(zf) as q:
            n = sorted((n for n in q.namelist() if n.lower().endswith('.bmp')), key=lambda n: int(Path(n).stem))[i]
            np.savez_compressed(cache, im=cv2.imdecode(np.frombuffer(q.read(n), np.uint8), cv2.IMREAD_GRAYSCALE), item=it['item'])
    c = np.load(cache); assert str(c['item']) == str(it['item'])
    return c['im'], r, i, z, D


def views():
    sys.path.insert(0, str(PK / 'experiments/v2_geometry_consistency'))
    from mh_canon import crop_params, make_view
    return crop_params, make_view


def show(ax, img, edge=AXIS, lw=.8):
    h, w = img.shape[:2]; ax.imshow(img, cmap='gray', vmin=0, vmax=255, interpolation='nearest', aspect='auto'); ax.set_xlim(-.5, w - .5); ax.set_ylim(h - .5, -.5); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(edge); s.set_linewidth(lw)


# ---------------------------------------------------------------- Fig. 1
def fig1():
    import cv2
    sw = J(P1 / 'scale_sweep/sweep_results.json'); rt = J(P1 / 'scale_sweep/sweep_results_ritnet.json'); pr = J(P1 / 'pure_baseline/pure_results.json')['sweep']
    fig = plt.figure(figsize=(W, 5.0)); crop_params, make_view = views(); im, r, *_ = example(); D = max(r['ellipse'][2:4])
    s = 55 / D; ux, uy = crop_params(*im.shape, np.array(r['ellipse'][:2]) + [0, 12], s, 400, 300); nat = make_view(im, s, s, ux, uy, 400, 300)
    def fov(f):
        k = cv2.resize(nat, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); o = np.full_like(nat, int(np.median(nat))); h, w = k.shape; y, x = (300 - h) // 2, (400 - w) // 2; o[y:y + h, x:x + w] = k; return o
    def res(q): return cv2.resize(nat, None, fx=q, fy=q, interpolation=cv2.INTER_AREA)
    tiles = [(fov(.5), ORANGE, 'pupil 28 px'), (fov(.7), ORANGE, 'pupil 38 px'), (nat, INK2, 'pupil 55 px'), (res(.5), BLUE, 'pupil 28 px'), (res(.25), BLUE, 'pupil 14 px')]
    tw, th, gap = .168, .168 * .75 * W / 5.0, .022; x0 = .035; y0 = .735
    for k, (img, col, cap) in enumerate(tiles):
        a = fig.add_axes([x0 + k * (tw + gap), y0, tw, th]); show(a, img, col, 1.5); a.text(.5, -.05, cap, transform=a.transAxes, ha='center', va='top', fontsize=7.5, color=INK2)
    cx = lambda k: x0 + k * (tw + gap) + tw / 2; yt = y0 + th + .016
    letter(fig, .008, .965, 'a', 'Two ways to make the pupil smaller')
    fig.text((cx(0) + cx(1)) / 2, yt, 'Wider field of view: eye shrinks in the frame', ha='center', fontsize=8, fontweight='bold')
    fig.text(cx(2), yt, 'Native', ha='center', fontsize=8, fontweight='bold'); fig.text((cx(3) + cx(4)) / 2, yt, 'Lower resolution: same view, fewer pixels', ha='center', fontsize=8, fontweight='bold')
    gs = fig.add_gridspec(2, 3, left=.085, right=.985, bottom=.085, top=.60, wspace=.10, hspace=.22)
    for i, (ds, name) in enumerate([('openeds', 'OpenEDS'), ('excuse', 'ExCuSe')]):
        base = sw[f'original/{ds}']; conds = base['conds']; px = np.array(base['pupil_px']); fv = [k for k, c in enumerate(conds) if c.startswith('fov')]
        rs = sorted([k for k, c in enumerate(conds) if c.startswith('res')] + [conds.index('fov1.0')], key=lambda k: px[k]); n1 = px[conds.index('fov1.0')]
        for j, (det, y) in enumerate([('3DeepVOG', base['H1']['c5']), ('RITnet', rt[f'ritnet/{ds}']['H1']['c5']), ('PuRe', pr[ds]['pure_any']['c5'])]):
            ax = fig.add_subplot(gs[i, j]); y = np.array(y); VALUES[f'fig1/{ds}/{det}'] = dict(px=px.tolist(), c5=y.tolist(), conds=conds)
            ax.axvline(n1, color=AXIS, lw=.8, zorder=0); line(ax, px[rs], y[rs], BLUE, 's', '--'); line(ax, px[fv], y[fv], ORANGE, 'o')
            pct(ax, f'{name}\nlocated (%)' if j == 0 else None); logx(ax, [10, 20, 40, 80], (8, 125))
            if j: ax.tick_params(labelleft=False)
            if i == 0: ax.set_title(det, loc='center', fontweight='bold', pad=5); ax.tick_params(labelbottom=False)
            else: ax.set_xlabel('Pupil diameter in the image (px)')
            if i == 0 and j == 0:
                ax.text(n1 * 1.05, -1, 'native', fontsize=7, color=MUTED)
    letter(fig, .008, .645, 'b', 'Accuracy when the pupil shrinks in each way')
    fig.legend(handles=[Line2D([], [], color=ORANGE, marker='o', mec='white', label='Field of view changed'), Line2D([], [], color=BLUE, marker='s', mec='white', ls='--', label='Resolution lowered')],
               loc='lower right', bbox_to_anchor=(.99, .63), ncol=2, frameon=False, handlelength=2.6, borderpad=0)
    save(fig, 'fig1_scale_vs_resolution')


# ---------------------------------------------------------------- Fig. 2
def fig2():
    H = 4.75; fig = plt.figure(figsize=(W, H)); crop_params, make_view = views(); im, r, i, z, Dn = example(); h, w = im.shape; import cv2
    letter(fig, .008, .963, 'a', 'Procedure for a new camera')
    cards = [(.008, .285, '1', 'Calibrate the detector', 'once per detector'), (.318, .285, '2', 'Diagnose the camera', 'no labels'), (.628, .364, '3', 'Correct a mismatched camera', 'no training')]
    y0, hh = .515, .415; bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1); bg.set_ylim(0, 1); bg.axis('off'); bg.set_zorder(-1)
    for x, ww, n, t, sub in cards:
        bg.add_patch(FancyBboxPatch((x, y0), ww, hh, boxstyle='round,pad=0,rounding_size=.012', fc='#f8f8f8', ec='#dedede', lw=.8, mutation_aspect=W / H))
        bg.text(x + .013, y0 + hh - .047, n, fontsize=12, fontweight='bold', color=BLUE); bg.text(x + .035, y0 + hh - .045, t, fontsize=8.5, fontweight='bold'); bg.text(x + ww - .012, y0 + hh - .045 if n == '3' else y0 + hh - .08, sub, fontsize=7, color=MUTED, ha='right')
    for x in (.3055, .6155): bg.annotate('', xy=(x + .0105, y0 + hh / 2), xytext=(x - .0105, y0 + hh / 2), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.2, mutation_scale=9, shrinkA=0, shrinkB=0))
    # card 1: measured band of 3DeepVOG
    b = J(R / 'elevation_20261207/A_band_law/band_law.json')['results']['openeds|3DeepVOG']; a = fig.add_axes([.055, .705, .222, .125]); a.patch.set_alpha(0)
    x = np.array(b['fov_footprint_median']) / D_SRC; a.axvspan(.5, 1.1, color='#dcebfb', lw=0); a.plot(x, b['fov_rate'], color=BLUE, marker='o', ms=3.5, mec='white', mew=.6, lw=1.6); a.set_ylim(-5, 108); a.set_yticks([0, 100]); logx(a, [.2, .5, 1], (.15, 1.1))
    a.tick_params(labelsize=7); bg.text(.022, y0 + hh - .08, '% located', fontsize=7, color=INK2); a.text(.74, 25, 'band', fontsize=7.5, ha='center', color=INK2); a.set_xlabel('apparent scale $s$', fontsize=7, labelpad=2)
    bg.text(.022, .583, 'Source scale $d_{\\mathrm{src}}$: median pupil size the\ndetector predicts on its own data, or read\nfrom the parameters of a rule-based one', fontsize=7, va='center', linespacing=1.35, color=INK2)
    # card 2: scale ruler
    a = fig.add_axes([.333, .725, .255, .05]); a.set_xscale('log'); a.set_xlim(.06, 1.8); a.set_ylim(0, 1); a.set_yticks([]); a.minorticks_off()
    for lo, hi, c in ((.06, .5, '#f7c4a6'), (.5, .6, '#e6e6e6'), (.6, 1.8, '#b9d7f7')): a.axvspan(lo, hi, color=c, lw=0)
    a.set_xticks([.1, .2, .5, 1]); a.set_xticklabels(['0.1', '0.2', '0.5', '1']); a.tick_params(labelsize=7); a.spines['left'].set_visible(False)
    a.text(.17, .47, 'correct', ha='center', va='center', fontsize=8); a.text(1.04, .47, 'keep', ha='center', va='center', fontsize=8); a.text(.548, 1.18, 'optional', ha='center', va='bottom', fontsize=7, color=INK2)
    bg.text(.333, .835, 'Scale ratio  $s = D\\,s_1/d_{\\mathrm{src}}$', fontsize=7.5, va='center')
    bg.text(.333, .583, 'Before recording: from focal length,\ndistance and pupil size\nAfter recording: from about 20 frames', fontsize=7, va='center', linespacing=1.35, color=INK2)
    # card 3: coarse pass, views, arbitration (real views of the example image around the coarse estimate)
    c0 = z['centre_h1'][i]; s1 = min(320 / w, 240 / h); ty, tw = .71, .066; th = tw * .75 * W / H
    vs = []
    for m in (.6, 1.7, 2.9, 4.9): u = crop_params(h, w, c0, m * s1, 320, 240, clamp=m > 1); vs.append(make_view(im, m * s1, m * s1, *u, 320, 240) if m > 1 else None)
    pad = np.full((240, 320), int(np.median(im)), np.uint8); q = cv2.resize(im, None, fx=.6 * s1, fy=.6 * s1, interpolation=cv2.INTER_AREA); yy, xx = (240 - q.shape[0]) // 2, (320 - q.shape[1]) // 2; pad[yy:yy + q.shape[0], xx:xx + q.shape[1]] = q; vs[0] = pad
    a = fig.add_axes([.641, ty + .01, .080, .080 * .75 * W / H]); show(a, cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA))
    pos = [(.755, ty + .064), (.828, ty + .064), (.755, ty - .022), (.828, ty - .022)]
    for (px_, py_), v, m in zip(pos, vs, ('0.6', '1.7', '2.9', '4.9')):
        a = fig.add_axes([px_, py_, tw, th]); show(a, v); a.text(.05, .07, f'×{m}', transform=a.transAxes, fontsize=6.5, color='white', fontweight='bold', bbox=dict(fc='#000000', alpha=.45, lw=0, pad=.8))
    ym = ty + .055
    for x_a, x_b in ((.725, .751), (.898, .920)): bg.annotate('', xy=(x_b, ym), xytext=(x_a, ym), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1, mutation_scale=8, shrinkA=0, shrinkB=0))
    bg.text(.9540, ym, 'keep the\nmost\nconfident', ha='center', va='center', fontsize=7, fontweight='bold', color=BLUE, linespacing=1.25)
    for x, t in ((.641, 'Coarse pass on\nthe whole image'), (.755, 'Views around the coarse estimate:\nsize-guided (MH-Canon), ladder\n(shown) or tracker (video)')): bg.text(x, .655, t, fontsize=7, va='top', color=INK2, linespacing=1.35)
    bg.text(.641, .537, 'Passes per image: 3–8; video tracker: 1.2–1.8 per frame', fontsize=7, color=INK2)
    # examples
    k = int(z['pick'][i]); s = float(z['scale_b'][i] if k == 2 else z['scale_a'][i]); c = z['centre3'][i, 0] if k == 2 else z['centre_h1'][i]; ux, uy = crop_params(h, w, c, s, 320, 240)
    view = make_view(im, s, s, ux, uy, 320, 240); leg = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA); sl = 320 / w; g = np.array(r['ellipse'][:2]); yb, wb = .025, .30; hb = wb * .75 * W / H
    assert round(Dn) == 63 and round(max(z['axes3'][i, 0])) == 193 and round(max(z['axes3'][i, k])) == 67 and round(float(np.linalg.norm(z['centre3'][i, k] - g)), 1) == 1.2
    hb = .40; wb = hb * H / W * 4 / 3
    for x0, img, sc, ox, oy, cen, axs, col, lt, title in ((.008, leg, sl, 0, 0, z['centre3'][i, 0], z['axes3'][i, 0], ORANGE, 'b', 'Unchanged input: estimate too large'),
                                                          (.372, view, s, ux, uy, z['centre3'][i, k], z['axes3'][i, k], BLUE, 'c', 'Re-rendered: estimate on the pupil')):
        a = fig.add_axes([x0, yb, wb, hb]); show(a, img, col, 1.6); v = lambda p: sc * (np.asarray(p) + .5 - np.array([ox, oy])) - .5
        cv_, gv = v(cen), v(g); a.add_patch(Ellipse(cv_, sc * axs[0], sc * axs[1], fill=False, ec=col, lw=1.8)); a.plot(*gv, marker='+', ms=8, mew=1.3, color='white'); letter(fig, x0, yb + hb + .017, lt, title)
        q = a.inset_axes([.655, .03, .325, .325 / .75 * .75]); half = 17 if lt == 'b' else 26; show(q, img, 'white', 1.2); q.add_patch(Ellipse(cv_, sc * axs[0], sc * axs[1], fill=False, ec=col, lw=1.8)); q.plot(*gv, marker='+', ms=9, mew=1.4, color='white')
        q.set_xlim(gv[0] - half, gv[0] + half); q.set_ylim(gv[1] + half * .75, gv[1] - half * .75)
    x = .742; bg.text(x, .425, 'Remote camera, 256 images', fontsize=8.5, fontweight='bold'); bg.text(x, .385, 'pupils located by 3DeepVOG', fontsize=7.5, color=INK2)
    for yy, num, lab, col in ((.265, '0.8%', 'unchanged', ORANGE), (.140, '98.8%', 're-rendered (MH-Canon v1.0)', BLUE)):
        bg.add_patch(Rectangle((x, yy - .032), .006, .098, fc=col, lw=0)); bg.text(x + .018, yy + .006, num, fontsize=19, fontweight='bold', va='bottom'); bg.text(x + .018, yy - .008, lab, fontsize=7.5, color=INK2, va='top')
    bg.text(x, .062, 'Same images, same weights.\nWhite cross: annotated centre.', fontsize=7, color=INK2, va='center', linespacing=1.35)
    save(fig, 'fig2_method')


# ---------------------------------------------------------------- Fig. 3
def fig3():
    rcj = J(R / 'posthoc_v5_20261211/out/real_curve_v5.json')['detectors']; bl = J(R / 'elevation_20261207/A_band_law/band_law.json')['results']['openeds|3DeepVOG']; win = J(R / 'posthoc_v5_20261211/out/figure_data_v5_evye.json')['fig7_v5_windows']
    fig = plt.figure(figsize=(W, 4.7)); L = fig.add_gridspec(2, 1, left=.075, right=.545, top=.935, bottom=.09, hspace=.50, height_ratios=[1.2, 1]); Rr = fig.add_gridspec(3, 1, left=.665, right=.985, top=.905, bottom=.09, hspace=.34)
    mid = lambda s: np.sqrt(max(float(s.split('-')[0]), 4.5) * min(float(s.split('-')[1]), 80))
    a = fig.add_subplot(L[0]); a.plot(bl['fov_footprint_median'], bl['fov_rate'], color='#b5b5b5', lw=3.5, zorder=1); a.text(13.2, 74, 'development sweep\n(3DeepVOG)', fontsize=7.5, color=INK2, ha='right', va='bottom')
    for n, det in enumerate(DET):
        col, ls, mk = DET[det]; B = rcj[det]['bins']; x = np.array([mid(q['px']) for q in B]) * (1 + .018 * (n - 1)); y = np.array([q['observed'] for q in B]); lo = np.array([q['ci95'][0] for q in B]); hi = np.array([q['ci95'][1] for q in B])
        VALUES[f'fig3a/{det}'] = B; a.vlines(x, lo, hi, color=col, lw=1.1, alpha=.55, zorder=2); line(a, x, y, col, mk, ls, label=det, zorder=3)
    pct(a, 'Pupils located (%)'); logx(a, [5, 10, 20, 40, 80], (4.6, 80)); a.set_xlabel('Pupil footprint (px)', labelpad=2); a.legend(loc='lower right', frameon=False, handlelength=2.8, borderpad=.1)
    c = fig.add_subplot(L[1]); c.axhspan(-10, 10, color='#ececec', lw=0); c.axhline(0, color=AXIS, lw=.8); col = DET['3DeepVOG'][0]; cams = {'pupilext': ('Remote', 'PupilEXT', 's', ':'), 'mrnirp': ('In-car', 'MR-NIRP', 'o', '-'), 'imvia': ('Face', 'IMVIA-NIR', '^', '--')}
    for cam, (nm, _, mk, ls) in cams.items():
        q = win['3DeepVOG'][cam]; T = np.array(q['T']); y = np.array([np.nan if v is None else v for v in q['diam_ratio_median']], float); m = np.isfinite(y) & (T >= 10); VALUES[f'fig3c/{cam}'] = dict(T=T[m].tolist(), err=((y[m] - 1) * 100).round(1).tolist())
        line(c, T[m], (y[m] - 1) * 100, col, mk, ls, label=f'{nm} ({cams[cam][1]})')
    logx(c, [10, 13, 16, 20, 30, 44], (9.3, 47)); c.set_ylim(-25, 220); c.set_yticks([0, 50, 100, 150, 200]); c.grid(axis='y', color=GRID, lw=.7); c.set_ylabel('Diameter error (%)'); c.set_xlabel('Pupil footprint (px)', labelpad=2); c.legend(loc='upper right', frameon=False, handlelength=2.8, borderpad=.1); c.text(9.5, -19, '±10%', fontsize=7, color=MUTED)
    for k, (cam, (nm, full, *_)) in enumerate(cams.items()):
        b = fig.add_subplot(Rr[k]); b.axvspan(13, 20, color='#f1f1f1', lw=0)
        for det in DET:
            col, ls, mk = DET[det]; q = win[det][cam]; T = np.array(q['T']); y = np.array([np.nan if v is None else v for v in q['M1']], float); m = np.isfinite(y); VALUES[f'fig3b/{cam}/{det}'] = dict(T=T[m].tolist(), M1=y[m].tolist()); line(b, T[m], y[m], col, mk, ls, ms=4.2, lw=1.5)
        pct(b); b.set_yticks([0, 50, 100]); logx(b, [6, 10, 13, 20, 30, 44], (5.6, 47)); b.set_title(f'{nm} camera ({full})', fontsize=7.5, loc='left', pad=3, fontweight='bold')
        if k == 1: b.set_ylabel('Pupils located (%)')
        if k < 2: b.tick_params(labelbottom=False)
        else: b.set_xlabel('Pupil footprint (px)', labelpad=2)
    letter(fig, .008, .962, 'a', 'Unchanged pipelines on six public cameras'); letter(fig, .008, .425, 'c', 'Error of the measured diameter (3DeepVOG)'); letter(fig, .600, .962, 'b', 'Field of view varied within real images')
    save(fig, 'fig3_footprint')


# ---------------------------------------------------------------- Fig. 5
def fig5():
    v = J(PK / 'research/v11_dev_20261111/results_v11b.json')['sweep']; fig = plt.figure(figsize=(W, 2.45)); gs = fig.add_gridspec(1, 4, left=.068, right=.99, bottom=.285, top=.865, wspace=.10)
    for k, (bb, ds, t) in enumerate([('original', 'openeds', '3DeepVOG, OpenEDS'), ('original', 'excuse', '3DeepVOG, ExCuSe'), ('ritnet', 'openeds', 'RITnet, OpenEDS'), ('ritnet', 'excuse', 'RITnet, ExCuSe')]):
        e = v[bb][ds]; fo = [i for i, c in enumerate(e['conds']) if c.startswith('fov')]; f = np.array([float(e['conds'][i][3:]) for i in fo]); y = {m: np.array(e[m]['c5'])[fo] for m in ('H1', 'v10', 'v11')}; VALUES[f'fig5/{bb}/{ds}'] = dict(f=f.tolist(), **{m: q.tolist() for m, q in y.items()})
        a = fig.add_subplot(gs[k]); a.fill_between(f, y['H1'], y['v11'], where=y['v11'] >= y['H1'], interpolate=True, color='#dcebfb', lw=0); a.axvline(1, color=AXIS, lw=.8, zorder=0)
        line(a, f, y['H1'], ORANGE, '^', '--', label='Single pass (letterbox)'); line(a, f, y['v10'], BLUE2, 's', label='MH-Canon v1.0'); line(a, f, y['v11'], BLUE, 'o', label='MH-Canon v1.1')
        pct(a, 'Located within 5 px (%)' if k == 0 else None); logx(a, [.35, .5, .7, 1, 1.4, 2], (.32, 2.2)); a.set_xlabel('Field-of-view factor $f$', labelpad=2)
        a.set_xticklabels(['.35', '.5', '.7', '1', '1.4', '2'])
        if k: a.tick_params(labelleft=False)
        a.set_title(t, loc='left', x=.10, pad=5, fontsize=8.5); a.text(0, 1.045, 'abcd'[k], transform=a.transAxes, fontsize=11, fontweight='bold')
        if k == 0: H = a.get_legend_handles_labels()
    fig.legend(*H, loc='lower center', ncol=3, frameon=False, handlelength=2.8, columnspacing=2.5, bbox_to_anchor=(.53, -.01)); save(fig, 'fig5_sweep_recovery')


# ---------------------------------------------------------------- Fig. 4 (main result)
def pooled():
    E = [0, .3, .45, .6, .8, 1.25, 1.6, 9]; S, H, V, C = [], [], [], []
    for d in ('pupilext', 'aria', 'spectrosense', 'apure'):
        z = np.load(R / f'elevation_20261207/A1_real_curve/pooled_{d}.npz'); v = z['vis'].astype(bool); S += list(z['footprint'][v] / D_SRC); H += list(z['ok__H0'][v]); V += list(z['ok__v10'][v]); C += [f'{d}/{x}' for x in z['cluster'][v]]
    S, H, V, C = map(np.array, (S, H, V, C)); rng = np.random.default_rng(0); out = []
    for lo, hi in zip(E, E[1:]):
        m = (S >= lo) & (S < hi); u, inv = np.unique(C[m], return_inverse=True); n = np.bincount(inv); w = rng.multinomial(len(u), np.ones(len(u)) / len(u), 5000); q = dict(lo=lo, hi=hi, n=int(m.sum()), x=float(np.median(S[m])))
        for k, y in (('legacy', H[m]), ('corrected', V[m])): p = (w @ np.bincount(inv, y.astype(float))) / (w @ n) * 100; q[k] = float(y.mean() * 100); q[k + '_ci'] = np.percentile(p, [2.5, 97.5]).tolist()
        out.append(q)
    assert [q['n'] for q in out] == [230, 21, 114, 195, 382, 160, 63]; return out


def fig4():
    fd = J(R / 'posthoc_v5_20261211/out/figure_data_v5_evye.json')['fig5_v5']; rows = fd['panel_a_rows']; bl = J(R / 'elevation_20261207/A_band_law/band_law.json')['results']['openeds|3DeepVOG']; VALUES['fig4a'] = rows
    fig = plt.figure(figsize=(W, 5.7)); a = fig.add_axes([.07, .505, .915, .395]); lim = (.062, 2.35)
    a.axvspan(lim[0], .5, color=WARM, lw=0); a.axvspan(.5, .6, color='#f4f4f4', lw=0); a.axvspan(.6, lim[1], color=COOL, lw=0)
    pct(a, 'Pupils located (%)'); a.grid(axis='y', color='white', lw=1.1); logx(a, [.1, .2, .5, 1, 2], lim); a.set_ylim(-5, 113); a.set_xlabel('Median apparent scale $s$ of the camera (1 = scale of the training images)', labelpad=2)
    a.plot(np.array(bl['fov_footprint_median']) / D_SRC, bl['fov_rate'], color='#a9a9a9', lw=3, zorder=1); a.text(.355, 41, 'development sweep,\nunchanged detector', fontsize=7.5, color=INK2, va='center')
    a.text(.066, 107, 'below the band: correct', fontsize=8, va='center', color=INK2); a.text(2.27, 107, 'inside the band: keep', fontsize=8, va='center', ha='right', color=INK2)
    lab = {'IMVIA': ('Face camera', '8 people', '88.5%'), 'MR-NIRP': ('In-car camera', '15 people', '70.8%'), 'PupilEXT': ('Remote camera', '1 person', '98.8%'), 'EV-Eye': ('Near-eye camera', '46 people', '72.4%')}
    a.text(1.10, 95, 'Glasses and headsets', fontsize=8, fontweight='bold', va='center'); a.text(1.10, 90.5, 'Aria glasses (two tests)\nSpectroSense (83 people)\nAPURE (16 people)', fontsize=8, color=INK2, va='top', linespacing=1.3)
    for q in rows:
        s, y0, y1 = q['s'], q['legacy'], q['corrected']
        if 5 < y1 - y0 < 20: a.plot([s, s], [y0, y1], color=BLUE, lw=2.2, zorder=2)
        if y1 - y0 > 20: a.annotate('', xy=(s, y1 - 2.2), xytext=(s, y0 + 2), arrowprops=dict(arrowstyle='-|>', color=BLUE, lw=2.2, mutation_scale=12, shrinkA=0, shrinkB=0), zorder=2)
        a.plot(s, y0, '^', color=ORANGE, ms=8, mec='white', mew=1, zorder=3); a.plot(s, y1, 'o', color=BLUE, ms=8.5, mec='white', mew=1, zorder=4)
        for key, (nm, n, num) in lab.items():
            if q['label'].startswith(key): o = -11 if key == 'EV-Eye' else 0; a.text(s * 1.07, y1 + o, nm, fontsize=8, fontweight='bold', va='bottom'); a.text(s * 1.07, y1 - 1 + o, f'{num}, {n}', fontsize=8, color=INK2, va='top')
    t = a.secondary_xaxis('top', functions=(lambda x: x * D_SRC, lambda x: x / D_SRC)); t.set_xticks([3, 5, 10, 20, 40, 80]); t.set_xticklabels(['3', '5', '10', '20', '40', '80']); t.minorticks_off(); t.set_xlabel('Pupil footprint (px)', labelpad=3, fontsize=8); t.spines['top'].set_visible(False)
    a.legend(handles=[Line2D([], [], ls='', marker='^', color=ORANGE, ms=8, mec='white', label='Unchanged pipeline'), Line2D([], [], ls='', marker='o', color=BLUE, ms=8.5, mec='white', label='Corrected, same weights')], loc='lower right', frameon=False, bbox_to_anchor=(1, .03), handletextpad=.3)
    # b
    b = fig.add_axes([.07, .085, .40, .295]); P = pooled(); VALUES['fig4b'] = P; x = np.array([q['x'] for q in P]); b.axvspan(.15, .5, color=WARM, lw=0); b.axvspan(.5, .6, color='#f4f4f4', lw=0); b.axvspan(.6, 2.6, color=COOL, lw=0)
    for k, c, mk, ls in (('legacy', ORANGE, '^', '--'), ('corrected', BLUE, 'o', '-')): ci = np.array([q[k + '_ci'] for q in P]); b.fill_between(x, ci[:, 0], ci[:, 1], color=c, alpha=.16, lw=0); line(b, x, [q[k] for q in P], c, mk, ls)
    pct(b, 'Pupils located (%)'); b.grid(axis='y', color='white', lw=1.1); b.set_ylim(-5, 118); logx(b, [.2, .3, .5, 1, 2], (.18, 2.3)); b.set_xlabel('Apparent scale $s$ of the image', labelpad=2)
    for q, xx in zip(P, x): b.text(xx, 111, q['n'], ha='center', va='center', fontsize=6.8, color=INK2)
    b.text(.43, 45, 'unchanged', fontsize=7.5); b.text(.30, 101, 'corrected', fontsize=7.5)
    # c
    c = fig.add_axes([.565, .085, .42, .295]); k = 0; ticks = []
    for d, nm in (('imvia', 'Face camera'), ('mrnirp', 'In-car camera')):
        per = fd['panel_b'][d]; o = sorted(per, key=lambda u: -per[u]['corrected']); k0 = k; assert all(per[u]['legacy'] == 0 for u in o)
        for u in o: q = per[u]; c.plot([k, k], [0, q['corrected']], color=BLUE2, lw=2.2, zorder=1); c.plot(k, 0, '^', color=ORANGE, ms=5, mec='white', mew=.6, zorder=2, clip_on=False); c.plot(k, q['corrected'], 'o', color=BLUE if q['n_frames'] >= 5 else 'white', ms=6, mec='white' if q['n_frames'] >= 5 else BLUE, mew=.8 if q['n_frames'] >= 5 else 1.3, zorder=3); k += 1
        ticks.append(((k0 + k - 1) / 2, f'{nm}\n({len(o)} people)')); k += 1.2
    VALUES['fig4c'] = fd['panel_b']; pct(c, 'Pupils located (%)'); c.set_xlim(-.8, k - 1.4); c.set_xticks([t[0] for t in ticks]); c.set_xticklabels([t[1] for t in ticks], fontsize=8, color=INK); c.tick_params(axis='x', length=0)
    letter(fig, .008, .972, 'a', 'Eight tests on seven unseen cameras: correction recovers pupils lost to scale'); letter(fig, .008, .410, 'b', '1,165 images of four devices, by scale'); letter(fig, .505, .410, 'c', 'Each person on the two face-view cameras'); save(fig, 'fig4_main_result')


# ---------------------------------------------------------------- Fig. 6
def fig6():
    par = {'3DeepVOG': (320, 43.93), 'RITnet': (640, 56.2), 'PuRe': (320, 47.3)}; fig = plt.figure(figsize=(W, 2.75)); a = fig.add_axes([.07, .155, .49, .72]); b = fig.add_axes([.66, .155, .325, .72]); F = np.geomspace(14, 300, 200)
    a.axhspan(.05, .5, color=WARM, lw=0); a.axhspan(.5, .6, color='#f4f4f4', lw=0); a.axhspan(.6, 4, color=COOL, lw=0); a.set_yscale('log')
    for det, (V, d) in par.items():
        col, ls, _ = DET[det]; a.plot(F, V * 4 / (F * d), color=col, ls=ls, lw=2, label=det); Dm = np.linspace(2, 8, 30); y = V * Dm / (.5 * d); b.plot(Dm, y, color=col, ls=ls, lw=2, label=det)
        VALUES[f'fig6/{det}'] = dict(F_max_4mm=V * 4 / (.5 * d))
    logx(a, [15, 20, 30, 50, 100, 200], (14, 300)); a.set_ylim(.07, 4); a.set_yticks([.1, .2, .5, 1, 2]); a.set_yticklabels(['0.1', '0.2', '0.5', '1', '2']); a.minorticks_off(); a.set_xlabel('Field of view at the eye (mm)', labelpad=2); a.set_ylabel('Apparent scale $s$')
    for x, t in ((21, 'Pupil Core\neye camera'), (90, 'camera framing\nhalf the face')): a.axvline(x, color=INK2, lw=.9, ls=(0, (6, 4)), zorder=1); a.text(x * 1.04, .078, t, fontsize=7.5, va='bottom', color=INK2)
    a.text(14.6, .43, 'correct', fontsize=8, va='top', color=INK2); a.text(14.6, .64, 'keep', fontsize=8, va='bottom', color=INK2); a.legend(loc='upper right', frameon=False, handlelength=2.8, borderpad=.3)
    b.set_xlim(2, 8); b.set_ylim(0, 200); b.set_yticks([0, 50, 100, 150, 200]); b.grid(axis='y', color=GRID, lw=.7); b.set_xlabel('Pupil diameter (mm)', labelpad=2); b.set_ylabel('Largest field of view (mm)'); b.legend(loc='upper left', frameon=False, handlelength=2.8, borderpad=.1)
    letter(fig, .008, .932, 'a', 'Scale of a 4-mm pupil'); letter(fig, .590, .932, 'b', 'Limit without correction ($s$ = 0.5)'); save(fig, 'fig6_design')


if __name__ == '__main__':
    for w_ in sys.argv[1:] or list('123456'): globals()[f'fig{w_}']()
    p = OUT / 'plotted_values.json'; old = J(p) if p.exists() else {}; old.update(VALUES); p.write_text(json.dumps(old, indent=1, ensure_ascii=False), encoding='utf8')
