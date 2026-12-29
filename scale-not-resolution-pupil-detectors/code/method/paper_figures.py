"""Figures for the monocular paper draft (reads frozen result JSONs only; writes PNG + PDF to paper/draft_v1/fig).

  python paper_figures.py
Fig. 1  controlled sweep: field-of-view axis vs resolution axis (Phase 1, development data)
Fig. 3  recovery in the sweep: single pass vs MH-Canon v1.0 / v1.1 (development data)
Fig. 4  external sets: per-device accuracy and POST HOC pooled accuracy vs scale ratio
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / 'research'; OUT = ROOT / 'paper' / 'draft_v1' / 'fig'; OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / 'paper' / 'draft_v1' / 'data'

# validated reference palette, slots 1-3 (all-pairs pass in light mode); shapes/line styles carry identity as well
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'

plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.linewidth': 0.8, 'lines.linewidth': 1.6, 'lines.markersize': 4.5, 'savefig.dpi': 300,
                     'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})


def J(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def style(ax, ylabel=True):
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(-3, 103)
    if ylabel: ax.set_ylabel('Correct within 5 px (%)')


def panel(ax, letter): ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', color=INK, va='bottom')


def fig1():
    sw = J(R / 'v2_phase1_20261104/scale_sweep/sweep_results.json'); rt = J(R / 'v2_phase1_20261104/scale_sweep/sweep_results_ritnet.json')
    pr = J(R / 'v2_phase1_20261104/pure_baseline/pure_results.json')['sweep']
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.7), constrained_layout=True)
    for ax, ds, name, lt in [(axs[0], 'openeds', 'OpenEDS (VR headset)', 'a'), (axs[1], 'excuse', 'ExCuSe (head-mounted)', 'b')]:
        base = sw[f'original/{ds}']; conds = base['conds']; px = np.array(base['pupil_px'])
        fov = [i for i, c in enumerate(conds) if c.startswith('fov')]; res = [i for i, c in enumerate(conds) if c.startswith('res')] + [conds.index('fov1.0')]
        res = sorted(res, key=lambda i: px[i])
        series = [('3DeepVOG', np.array(base['H1']['c5']), BLUE, 'o'), ('RITnet', np.array(rt[f'ritnet/{ds}']['H1']['c5']), ORANGE, '^'),
                  ('PuRe', np.array(pr[ds]['pure_any']['c5']), AQUA, 's')]
        for lab, y, col, mk in series:
            ax.plot(px[fov], y[fov], '-', color=col, marker=mk, label=f'{lab}, field of view changed')
            ax.plot(px[res], y[res], '--', color=col, marker=mk, mfc='white', label=f'{lab}, resolution changed')
        ax.set_xscale('log'); ax.set_xticks([10, 20, 40, 80]); ax.set_xticklabels(['10', '20', '40', '80']); ax.minorticks_off()
        ax.set_xlabel('Pupil diameter in the image (px)'); ax.set_title(name, color=INK, loc='left'); style(ax, ylabel=(lt == 'a')); panel(ax, lt)
        i1 = conds.index('fov1.0'); ax.axvline(px[i1], color=MUTED, lw=0.6, ls=':'); ax.text(px[i1] * 1.03, 3, 'native', color=MUTED, fontsize=6.5)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside right center', frameon=False, handlelength=2.6)
    save(fig, 'fig1_scale_vs_resolution')


def fig3():
    v = J(R / 'v11_dev_20261111/results_v11b.json')['sweep']
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.35), constrained_layout=True, sharey=True)
    cases = [('original', 'openeds', '3DeepVOG · OpenEDS', 'a'), ('original', 'excuse', '3DeepVOG · ExCuSe', 'b'),
             ('ritnet', 'openeds', 'RITnet · OpenEDS', 'c'), ('ritnet', 'excuse', 'RITnet · ExCuSe', 'd')]
    for ax, (bb, ds, title, lt) in zip(axs, cases):
        e = v[bb][ds]; conds = e['conds']; fov = [i for i, c in enumerate(conds) if c.startswith('fov')]; f = np.array([float(conds[i][3:]) for i in fov])
        for key, lab, col, mk, ls in [('H1', 'Single pass (letterbox)', ORANGE, '^', '--'), ('v10', 'MH-Canon v1.0', AQUA, 's', '-'), ('v11', 'MH-Canon v1.1', BLUE, 'o', '-')]:
            ax.plot(f, np.array(e[key]['c5'])[fov], ls, color=col, marker=mk, label=lab)
        ax.set_xscale('log'); ax.set_xticks([0.35, 0.5, 0.7, 1, 1.4, 2]); ax.set_xticklabels(['0.35', '0.5', '0.7', '1', '1.4', '2']); ax.minorticks_off()
        ax.axvline(1, color=MUTED, lw=0.6, ls=':'); ax.set_title(title, loc='left', color=INK); style(ax, ylabel=(lt == 'a')); panel(ax, lt)
        ax.set_xlabel('Field-of-view factor f')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=3, frameon=False)
    save(fig, 'fig3_sweep_recovery')


def fig4():
    pool = J(DATA / 'pooled_scale.json'); per = pool['per_dataset']
    apure_res = J(ROOT.parent / '方向A_瞳孔尺度偏差' / 'research' / 'apure_protocol' / 'results_A.json')   # frozen APURE scoring (PuRe raw coordinates)
    per['apure']['M1'].setdefault('pure', round(apure_res['M1']['pure:any:raw'] * 100, 2))
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.9), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]
    order = [('pupilext', 'PupilEXT\n(remote, 1 person)'), ('aria', 'Aria glasses\n(25 recordings)'), ('spectrosense', 'SpectroSense\n(head-mounted, 83 people)'), ('apure', 'APURE\n(Pupil Core, 16 people)')]
    y = np.arange(len(order))[::-1]; dy = 0.17
    for yy, (ds, lab) in zip(y, order):
        m = per[ds]['M1']; h0, mh = m['H0'], m['v10']
        ax.plot([h0, mh], [yy + dy, yy - dy], color=AXIS, lw=1.2, zorder=1)
        ax.scatter([h0], [yy + dy], color=ORANGE, marker='^', s=32, zorder=3, edgecolor='white', lw=0.6, label='Legacy pipeline' if ds == 'pupilext' else None)
        ax.scatter([mh], [yy - dy], color=BLUE, marker='o', s=32, zorder=3, edgecolor='white', lw=0.6, label='MH-Canon v1.0' if ds == 'pupilext' else None)
        if 'pure' in m: ax.scatter([m['pure']], [yy], color=AQUA, marker='s', s=24, zorder=2, edgecolor='white', lw=0.6, label='PuRe' if ds == 'pupilext' else None)
    ylabs = [f"{o[1]}\nmedian s = {per[o[0]]['s_p5_p50_p95'][1]:.2f}" for o in order]
    ax.set_yticks(y); ax.set_yticklabels(ylabs, fontsize=6.8); ax.set_xlim(-3, 103); ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel('Correct (centre error ≤ 0.1 × pupil diameter, %)'); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title('Four unseen devices, 3DeepVOG', loc='left', color=INK); panel(ax, 'a')
    ax.legend(loc='lower left', frameon=False, bbox_to_anchor=(0.0, 0.0))
    ax = axs[1]; bins = pool['bins']
    xs = np.array([np.sqrt(max(b['lo'], 0.2) * min(b['hi'], 2.4)) for b in bins])
    for key, lab, col, mk, off in [('H0', 'Legacy pipeline', ORANGE, '^', 0.985), ('v10', 'MH-Canon v1.0', BLUE, 'o', 1.015)]:
        yv = np.array([b[key] for b in bins]); lo = np.array([b[f'{key}_ci95'][0] for b in bins]); hi = np.array([b[f'{key}_ci95'][1] for b in bins])
        ax.errorbar(xs * off, yv, yerr=[yv - lo, hi - yv], color=col, marker=mk, ls='-', capsize=2, lw=1.4, elinewidth=0.9, label=lab)
    for xx, b in zip(xs, bins): ax.text(xx, 109, f"{b['n']}", ha='center', va='center', fontsize=6, color=MUTED)
    ax.text(0.152, 109, 'n', ha='left', va='center', fontsize=6, color=MUTED, style='italic')
    ax.axvspan(0.15, 0.6, color='#f0efec', zorder=0); ax.text(0.16, 40, 'scale\nmismatch\n(s < 0.6)', fontsize=6.5, color=INK2, va='center')
    ax.set_xscale('log'); ax.set_xlim(0.15, 2.8); ax.set_xticks([0.2, 0.3, 0.45, 0.6, 0.8, 1.25, 1.6]); ax.set_xticklabels(['0.2', '0.3', '0.45', '0.6', '0.8', '1.25', '1.6']); ax.minorticks_off()
    ax.set_ylim(-3, 113); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_ylabel('Correct (%)'); ax.set_xlabel('Apparent pupil scale s (1 = training scale)')
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(loc='lower right', frameon=False)
    ax.set_title('All annotated images pooled by scale (post hoc)', loc='left', color=INK); panel(ax, 'b')
    save(fig, 'fig4_external_dose_response')


def fig2():
    """Method schematic (a) and a PupilEXT example (b, c): legacy input vs canonical view (original 3DeepVOG weights,
    frozen v1.0 predictions; the example image is the first annotated visible item where the legacy pipeline fails)."""
    import sys, cv2
    from matplotlib.patches import FancyBboxPatch, Ellipse
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pupilext_data as X
    from mh_canon import crop_params, make_view
    fig = plt.figure(figsize=(7.16, 4.3), constrained_layout=False)
    ax = fig.add_axes([0.0, 0.50, 1.0, 0.50]); ax.set_xlim(0, 100); ax.set_ylim(2, 50); ax.axis('off')
    FILL, EDGE = '#f0efec', AXIS

    def box(x, y, w, h, text, edge=EDGE, lw=0.8, fs=6.8, bold_first=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=FILL, ec=edge, lw=lw))
        lines = text.split('\n')
        ax.text(x + w / 2, y + h / 2, '\n'.join(lines), ha='center', va='center', fontsize=fs, color=INK, linespacing=1.25)

    def arrow(x0, y0, x1, y1, ls='-'):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.8, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))

    y = 27; h = 13
    box(1, y, 11, h, 'Eye image\n(any size)')
    box(16, y + 7.5, 15, 6, 'H0  legacy pass')
    box(16, y - 0.5, 15, 6, 'H1  letterbox pass')
    box(35, y, 13, h, 'Coarse estimate\ncentre ĉ, diameter d̂')
    box(52, y + 7.5, 17, 6, 'm = 1:  s = d_src / d̂')
    box(52, y - 0.5, 17, 6, 'm = 3:  iris hypothesis', edge=BLUE, lw=1.2)
    box(73, y, 12, h, 'Re-render view\nat scale s;\none fixed-point\nstep')
    box(89, y, 10, h, 'Pick the most\nconfident\ncandidate')
    arrow(12.6, y + h / 2, 15.4, y + 10.5); arrow(12.6, y + h / 2, 15.4, y + 2.5)
    arrow(31.6, y + 10.5, 34.4, y + h / 2 + 1); arrow(31.6, y + 2.5, 34.4, y + h / 2 - 1)
    arrow(48.6, y + h / 2 + 1, 51.4, y + 10.5); arrow(48.6, y + h / 2 - 1, 51.4, y + 2.5)
    arrow(69.6, y + 10.5, 72.4, y + h / 2 + 1); arrow(69.6, y + 2.5, 72.4, y + h / 2 - 1); arrow(85.6, y + h / 2, 88.4, y + h / 2)
    box(30, 7, 32, 9, 'No coarse detection: search at 2× and 4×\naround the image centre and the darkest point\n(accepted only in the high-recall mode)', fs=6.1)
    arrow(41.5, y - 0.6, 41.5, 16.6, ls='--')
    box(67, 7, 32, 9, 'Video: one pass per frame at the canonical\nscale around the previous estimate; full\nprocedure on rejection and every 30th frame', fs=6.1)
    ax.text(1, 47.5, 'a', fontsize=10, fontweight='bold', color=INK)
    ax.text(5, 47.5, 'MH-Canon v1.1 (training-free; detection flag taken from H0 or H1)', fontsize=8.5, color=INK, va='baseline')
    ax.text(52, 22.6, 'd_src = 43.9 px: median pupil diameter the detector predicts on its training data', fontsize=6, color=INK2)
    # example
    aset = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8')); items = aset['items']
    A = {r['item']: r for r in (json.loads(l) for l in (X.OUTX / 'annotations' / 'A_pass1.jsonl').read_text(encoding='utf8').splitlines() if l.strip())}
    Z = {c: dict(np.load(X.OUTX / 'pred' / 'original' / f'{c}.npz')) for c in X.CAMS}
    cands = []
    for it in items:
        r = A[it['item']]
        if r['state'] != 'visible': continue
        z = Z[it['cam']]; i = it['frame']; g = np.array(r['ellipse'][:2]); D = max(r['ellipse'][2:4])
        e0 = np.linalg.norm(z['centre3'][i, 0] - g); emh = np.linalg.norm(z['centre'][i] - g)
        if e0 > .1 * D and emh <= .1 * D: cands.append((D, it, r, i, z))
    Dmed = float(np.median([c[0] for c in cands]))
    _, it, r, i, z = min(cands, key=lambda c: (abs(c[0] - Dmed), c[1]['item']))     # most typical pupil size among legacy failures
    im = X.image(it['cam'], it['frame']); im = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); H, W = im.shape
    k = int(z['pick'][i]); s = float(z['scale_b'][i] if k == 2 else z['scale_a'][i]); c = z['centre3'][i, 0] if k == 2 else z['centre_h1'][i]
    ux, uy = crop_params(H, W, c, s, 320, 240); view = make_view(im, s, s, ux, uy, 320, 240); legacy = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
    sl = 320 / W; g = np.array(r['ellipse'][:2])
    Dn = max(r['ellipse'][2:4])
    panels = [(fig.add_axes([0.02, 0.03, 0.30, 0.40]), legacy, sl, 0, 0, z['centre3'][i, 0], z['axes3'][i, 0], ORANGE, 'b', f'Legacy input: pupil spans {Dn * sl:.0f} px;\nthe estimate covers pupil, reflection and iris'),
              (fig.add_axes([0.35, 0.03, 0.30, 0.40]), view, s, ux, uy, z['centre3'][i, k], z['axes3'][i, k], BLUE, 'c', f'MH-Canon v1.0 view (×{s / sl:.1f} relative to b):\nthe estimate lies on the pupil')]
    for axp, img, sc, u0x, u0y, cen, axs, col, lt, title in panels:
        axp.imshow(img, cmap='gray', vmin=0, vmax=255); axp.set_xticks([]); axp.set_yticks([])
        for sp in axp.spines.values(): sp.set_visible(True); sp.set_color(AXIS)
        v = lambda p: sc * (np.asarray(p) + .5 - np.array([u0x, u0y])) - .5
        cv_ = v(cen); axp.add_patch(Ellipse(cv_, sc * axs[0], sc * axs[1], fill=False, ec=col, lw=1.4))
        axp.plot(*cv_, marker='o', ms=3, color=col); gv = v(g); axp.plot(*gv, marker='+', ms=7, mew=1.2, color='white')
        axp.set_xlim(-.5, 319.5); axp.set_ylim(239.5, -.5)
        axp.text(-0.02, 1.13, lt, transform=axp.transAxes, fontsize=10, fontweight='bold', color=INK, va='top')
        axp.text(0.06, 1.13, title, transform=axp.transAxes, fontsize=6.8, color=INK, va='top')
    axt = fig.add_axes([0.68, 0.03, 0.31, 0.40]); axt.axis('off')
    axt.text(0, 0.95, 'PupilEXT, remote camera (2048 × 1536)', fontsize=7, color=INK, va='top', fontweight='bold')
    axt.text(0, 0.80, f'Annotated pupil: {Dn:.0f} px (white + = centre)\n'
                      f'Legacy estimate: {max(z["axes3"][i, 0]):.0f} px, centre error {np.linalg.norm(z["centre3"][i, 0] - g):.0f} px\n'
                      f'MH-Canon estimate: {max(z["axes3"][i, k]):.0f} px, centre error {np.linalg.norm(z["centre3"][i, k] - g):.1f} px\n\n'
                      'Over 256 visible images:\nlegacy 0.8% correct, MH-Canon 98.8%', fontsize=6.6, color=INK2, va='top', linespacing=1.35)
    save(fig, 'fig2_method')
    print('fig2 example item', it, 'pick', k, 'scale', s)


def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(OUT / f'{name}.{ext}', facecolor='white')
    plt.close(fig); print('wrote', name)


if __name__ == '__main__':
    import sys as _s
    which = _s.argv[1:] or ['1', '2', '3', '4']
    for w in which: dict(zip('1234', [fig1, fig2, fig3, fig4]))[w]()
