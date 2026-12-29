"""Fig. 2 of draft v2: (a) the procedure for a new camera (calibrate - diagnose - correct), (b, c) the PupilEXT example of draft v1
(same frozen v1.0 predictions, same example selection rule). Writes PNG + PDF to paper/draft_v2/fig and copies the PDF to latex/figs.
  python paper_figures_v2.py
"""
import json, shutil, sys
from pathlib import Path
import numpy as np
import paper_figures as PF
from paper_figures import plt, BLUE, ORANGE, AQUA, INK, INK2, MUTED, AXIS

OUT = PF.ROOT / 'paper' / 'draft_v2' / 'fig'; OUT.mkdir(parents=True, exist_ok=True)


def fig2():
    import cv2
    from matplotlib.patches import FancyBboxPatch, Ellipse
    import pupilext_data as X
    from mh_canon import crop_params, make_view
    fig = plt.figure(figsize=(7.16, 4.2), constrained_layout=False)
    ax = fig.add_axes([0.0, 0.47, 1.0, 0.53]); ax.set_xlim(0, 100); ax.set_ylim(0, 54); ax.axis('off')
    FILL = '#f0efec'

    def box(x, y, w, h, text, edge=AXIS, lw=0.8, fs=6.6, fc=FILL):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=fc, ec=edge, lw=lw))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK, linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8))

    def head(x, n, text, col):
        ax.text(x, 43.2, n, fontsize=9, fontweight='bold', color=col, va='baseline'); ax.text(x + 2.4, 43.2, text, fontsize=7.6, fontweight='bold', color=INK, va='baseline')

    ax.text(1, 50.5, 'a', fontsize=10, fontweight='bold', color=INK); ax.text(5, 50.5, 'Procedure for a new camera', fontsize=8.5, color=INK, va='baseline')
    head(1, '1', 'Calibrate the detector (once)', AQUA); head(29, '2', 'Diagnose the camera', ORANGE); head(57, '3', 'Correct a mismatched camera', BLUE)
    yb, hb = 20, 20
    box(1, yb, 24, hb, 'Operating scale band,\ncentred on the source scale $d_{\\mathrm{src}}$\n\nLearned detector: median pupil size\nit predicts on its own data\nRule-based detector: read from\nits size parameters', edge=AQUA, lw=1.1)
    box(29, yb, 24, hb, 'Scale ratio  $s = D\\,s_1/d_{\\mathrm{src}}$\n\nBefore recording: from focal length,\ndistance and pupil size\nAfter recording: from about\n20 unlabelled frames', edge=ORANGE, lw=1.1)
    box(57, yb + 5, 11, 10, 'Coarse pass\n(legacy, H0;\nletterbox, H1)', edge=BLUE, lw=1.1)
    box(71.5, yb, 15, hb, 'Views around the\ncoarse estimate\n\nsize-guided (MH-Canon)\nexhaustive ladder\ntracker (video)', edge=BLUE, lw=1.1)
    box(90, yb + 5, 9, 10, 'Keep the\nmost confident\ncandidate', edge=BLUE, lw=1.1)
    arrow(25.6, yb + hb / 2, 28.4, yb + hb / 2); arrow(53.6, yb + hb / 2, 56.4, yb + hb / 2); arrow(68.6, yb + hb / 2, 70.9, yb + hb / 2); arrow(87.1, yb + hb / 2, 89.4, yb + hb / 2)
    ax.text(41, 16.6, 's near 1: keep the legacy pipeline      s below about 0.6: correct', fontsize=6.2, color=INK2, ha='center')
    box(1, 3, 52, 9, 'No labels from the new camera · no training · detector weights unchanged\nTested with three detectors (3DeepVOG, RITnet, PuRe) and on four unseen devices', fs=6.3, fc='white')
    box(57, 3, 42, 9, 'Network passes per image: fixed re-crop 3 · MH-Canon 3–8 · ladder 6\nVideo tracker: 1.2–1.8 per frame (90–98 frames/s on a desktop GPU)', fs=6.3, fc='white')
    # example (identical selection and rendering to draft v1)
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
    _, it, r, i, z = min(cands, key=lambda c: (abs(c[0] - Dmed), c[1]['item']))
    im = X.image(it['cam'], it['frame']); im = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); H, W = im.shape
    k = int(z['pick'][i]); s = float(z['scale_b'][i] if k == 2 else z['scale_a'][i]); c = z['centre3'][i, 0] if k == 2 else z['centre_h1'][i]
    ux, uy = crop_params(H, W, c, s, 320, 240); view = make_view(im, s, s, ux, uy, 320, 240); legacy = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
    sl = 320 / W; g = np.array(r['ellipse'][:2]); Dn = max(r['ellipse'][2:4])
    panels = [(fig.add_axes([0.02, 0.03, 0.30, 0.375]), legacy, sl, 0, 0, z['centre3'][i, 0], z['axes3'][i, 0], ORANGE, 'b', f'Legacy input: pupil spans {Dn * sl:.0f} px;\nthe estimate covers pupil, reflection and iris'),
              (fig.add_axes([0.35, 0.03, 0.30, 0.375]), view, s, ux, uy, z['centre3'][i, k], z['axes3'][i, k], BLUE, 'c', f'Canonical view (×{s / sl:.1f} relative to b):\nthe estimate lies on the pupil')]
    for axp, img, sc, u0x, u0y, cen, axs, col, lt, title in panels:
        axp.imshow(img, cmap='gray', vmin=0, vmax=255); axp.set_xticks([]); axp.set_yticks([])
        for sp in axp.spines.values(): sp.set_visible(True); sp.set_color(AXIS)
        v = lambda p: sc * (np.asarray(p) + .5 - np.array([u0x, u0y])) - .5
        cv_ = v(cen); axp.add_patch(Ellipse(cv_, sc * axs[0], sc * axs[1], fill=False, ec=col, lw=1.4))
        axp.plot(*cv_, marker='o', ms=3, color=col); gv = v(g); axp.plot(*gv, marker='+', ms=7, mew=1.2, color='white')
        axp.set_xlim(-.5, 319.5); axp.set_ylim(239.5, -.5)
        axp.text(-0.02, 1.13, lt, transform=axp.transAxes, fontsize=10, fontweight='bold', color=INK, va='top')
        axp.text(0.06, 1.13, title, transform=axp.transAxes, fontsize=6.8, color=INK, va='top')
    axt = fig.add_axes([0.68, 0.03, 0.31, 0.375]); axt.axis('off')
    axt.text(0, 0.95, 'PupilEXT, remote camera (2048 × 1536)', fontsize=7, color=INK, va='top', fontweight='bold')
    axt.text(0, 0.80, f'Annotated pupil: {Dn:.0f} px (white + = centre)\n'
                      f'Legacy estimate: {max(z["axes3"][i, 0]):.0f} px, centre error {np.linalg.norm(z["centre3"][i, 0] - g):.0f} px\n'
                      f'MH-Canon v1.0 estimate: {max(z["axes3"][i, k]):.0f} px, centre error {np.linalg.norm(z["centre3"][i, k] - g):.1f} px\n\n'
                      'Over 256 visible images:\nlegacy 0.8% correct, MH-Canon 98.8%', fontsize=6.6, color=INK2, va='top', linespacing=1.35)
    for ext in ('png', 'pdf'): fig.savefig(OUT / f'fig2_method.{ext}', facecolor='white')
    plt.close(fig); shutil.copyfile(OUT / 'fig2_method.pdf', PF.ROOT / 'paper' / 'draft_v2' / 'latex' / 'figs' / 'fig2_method.pdf')
    print('wrote fig2 v2; example item', it['item'], 'pick', k, 'scale', round(s, 4))


if __name__ == '__main__':
    fig2()
