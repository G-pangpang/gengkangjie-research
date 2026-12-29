"""Step 5 (POST HOC figures for v5; frozen data only).

fig5_v5  (a) legacy vs corrected 3DeepVOG M1 on the public external tests, ordered by median s; corrected = MH-Canon v1.0, except
         IMVIA and MR-NIRP: eye locator + exhaustive ladder (base:P:ms_seed), open circle = MH-Canon v1.0 without locator
         (base:whole:v10). Aria second test: stratum-weighted over all images (as in v4). (b) per-participant M1, MR-NIRP and IMVIA.
         Style of v4 Fig 5 (pkg/project/experiments/v2_geometry_consistency/paper_fig_newtests.py, Arial palette).
fig6_v5  v4 Fig 6 (paper_fig_design.py) without panel (a) (own cameras); old (b), (c) unchanged, relabelled (a), (b).
fig7_v5  (a) real_curve_v5.json + development-sweep curve; (b) field of view varied within real images: PupilEXT (frozen A4) and
         MR-NIRP, IMVIA (W) for 3DeepVOG, RITnet, PuRe; (c) median diameter ratio of 3DeepVOG in the same windows.
         Style of v4 Fig 7 (work_tools/fig7_footprint.py, serif 8 pt).

  C:\\scale_rt\\python\\python.exe -I s5_figs.py [--evye-results results.json --evye-s 0.5 [--evye-label "EV-Eye ..."]]
The EV-Eye options add one row to fig5_v5(a) after that test's single scoring (reads D.methods[m]['all'] for base:whole:H0 and
base:whole:v10). Not used in this run.
"""
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ARIAL = {'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
         'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': '#0b0b0b', 'xtick.color': '#52514e', 'ytick.color': '#52514e', 'axes.linewidth': 0.8,
         'lines.linewidth': 1.6, 'lines.markersize': 4.5, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False}
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'; INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'; PURPLE = '#8a5cc2'
round2 = lambda x: float(np.floor(x * 100 + 0.5 + 1e-9) / 100)    # v4 label rounding


def panel(ax, letter): ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', color=INK, va='bottom')


# ------------------------------------------------------------------------------------------------ Fig 5
def fig5_data(evye=None):
    rows = []; chk = {}
    first = {'pupilext': ('PupilEXT remote camera\n(1 person)', 0.8, 98.8), 'aria': ('Aria glasses, first test\n(25 recordings)', 90.9, 93.6),
             'spectrosense': ('SpectroSense\n(83 people)', 97.5, 98.2), 'apure': ('APURE\n(16 people)', 100.0, 100.0)}
    for d, (lab, h0_v4, v10_v4) in first.items():
        z = C.load_npz(C.A1 / f'pooled_{d}.npz'); v = z['vis'].astype(bool)
        s = float(np.median(z['footprint'][v])) / C.D_SRC; h0 = float(z['ok__H0'][v].mean()) * 100; v10 = float(z['ok__v10'][v].mean()) * 100
        assert round(h0, 1) == h0_v4 and round(v10, 1) == v10_v4, (d, h0, v10)          # v4 text, Table tab:acc
        rows.append(dict(label=lab, s=s, legacy=h0, corrected=v10, open=None)); chk[d] = dict(s=round(s, 3), legacy=round(h0, 2), corrected=round(v10, 2))
    a2 = C.load_json(C.ARIA2_B)
    rows.append(dict(label='Aria glasses, second test\n(25 new recordings)', s=a2['meta']['s_median_visible'], legacy=a2['results']['original:H0']['M1_all_weighted'],
                     corrected=a2['results']['original:v10']['M1_all_weighted'], open=None))
    chk['aria2'] = dict(s=round(rows[-1]['s'], 3), legacy=rows[-1]['legacy'], corrected=rows[-1]['corrected'], note='stratum-weighted over all images (v4 convention)')
    pub = {}
    for d, lab in (('mrnirp', 'MR-NIRP Car, in-car camera\n(15 people)'), ('imvia', 'IMVIA-NIR, face camera\n(8 people)')):
        t = C.public_test(d); inc = t['inc']; pub[d] = t
        r = dict(label=lab, s=float(np.median(t['fp'][inc])) / C.D_SRC, legacy=float(t['ok']['base:whole:H0'][inc].mean()) * 100,
                 corrected=float(t['ok']['base:P:ms_seed'][inc].mean()) * 100, open=float(t['ok']['base:whole:v10'][inc].mean()) * 100)
        rows.append(r); chk[d] = dict(s=round(r['s'], 3), legacy=round(r['legacy'], 2), corrected=round(r['corrected'], 2), mh_canon_without_locator=round(r['open'], 2))
    if evye is not None: rows.append(evye); chk['evye'] = dict(evye)
    rows.sort(key=lambda r: r['s'])
    return rows, pub, chk


def fig5(evye=None):
    plt.rcdefaults(); plt.rcParams.update(ARIAL)
    rows, pub, chk = fig5_data(evye)
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 3.4), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]; y = np.arange(len(rows))[::-1]; open_done = False
    for yy, r in zip(y, rows):
        ax.plot([r['legacy'], r['corrected']], [yy, yy], color=AXIS, lw=1.4, zorder=1)
        ax.scatter([r['legacy']], [yy], color=ORANGE, marker='^', s=34, zorder=3, edgecolor='white', lw=0.6, label='Legacy pipeline' if yy == y[0] else None)
        ax.scatter([r['corrected']], [yy], color=BLUE, marker='o', s=34, zorder=3, edgecolor='white', lw=0.6, label='Corrected' if yy == y[0] else None)
        if r['open'] is not None:
            ax.scatter([r['open']], [yy], color=MUTED, marker='o', s=22, zorder=2, facecolor='white', lw=1.0, label=None if open_done else 'MH-Canon v1.0 without eye locator'); open_done = True
    ax.set_yticks(y); ax.set_yticklabels([f"{r['label']}\nmedian s = {round2(r['s']):.2f}" for r in rows], fontsize=6.0)
    ax.set_xlim(-3, 103); ax.set_ylim(-0.6, len(rows) - 0.4); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel('Correct (centre error ≤ 0.1 × pupil diameter, %)'); ax.set_title(f'{len(rows)} public external tests ordered by apparent scale, 3DeepVOG', loc='left', color=INK, fontsize=8)
    ax.legend(loc='center left', frameon=False, fontsize=6.0, bbox_to_anchor=(0.0, 0.36)); panel(ax, 'a')
    ax = axs[1]; per = {}
    for d, col, x0, title in [('mrnirp', BLUE, 0, 'MR-NIRP Car (15 people)\nlegacy → eye locator + ladder'), ('imvia', PURPLE, 2.2, 'IMVIA-NIR (8 people)\nlegacy → eye locator + ladder')]:
        t = pub[d]; inc = t['inc']; subj = t['subj']; a, b, n = {}, {}, {}
        for u in t['subjects']:
            m = inc & (subj == u); n[u] = int(m.sum())
            a[u] = float(t['ok']['base:whole:H0'][m].mean()) * 100 if m.any() else np.nan; b[u] = float(t['ok']['base:P:ms_seed'][m].mean()) * 100 if m.any() else np.nan
        frozen = t['results']['D']['methods']
        for u in t['subjects']:   # cross-check with the frozen per-subject numbers
            assert abs(round(b[u], 2) - frozen['base:P:ms_seed']['per_subject'][u]) < 1e-9 and abs(round(a[u], 2) - frozen['base:whole:H0']['per_subject'][u]) < 1e-9, (d, u)
        per[d] = {u: dict(n_frames=n[u], legacy=round(a[u], 2), corrected=round(b[u], 2)) for u in t['subjects']}
        order = sorted(t['subjects'], key=lambda u: -b[u]); lab = {u: (u.replace('Subject', 'S') if d == 'mrnirp' else f'I{u}') + (f' (n={n[u]})' if n[u] < 5 else '') for u in order}
        groups = []                                   # participants within 3 points share one label
        for u in order:
            if groups and groups[-1][0] - b[u] <= 3: groups[-1][1].append(u)
            else: groups.append([b[u], [u]])
        ys = [g[0] for g in groups]; gap = 4.6
        for i in range(1, len(ys)): ys[i] = min(ys[i], ys[i - 1] - gap)
        for u in order: ax.plot([x0, x0 + 1], [a[u], b[u]], color=col, marker='o', ms=3.2, lw=1.0, alpha=0.85)
        for (yv, us), yt in zip(groups, ys):
            ax.plot([x0 + 1.0, x0 + 1.05], [yv, yt], color=col, lw=0.4, alpha=0.6)
            ax.text(x0 + 1.07, yt, ', '.join(lab[u] for u in us), fontsize=5.2, color=col, va='center')
        ax.text(x0 + 0.5, -14, title, ha='center', va='top', fontsize=6.3, color=col)
    ax.set_xticks([0, 1, 2.2, 3.2]); ax.set_xticklabels(['Legacy', 'Corrected', 'Legacy', 'Corrected'], fontsize=6.5); ax.set_xlim(-0.25, 4.0); ax.set_ylim(-3, 103)
    ax.set_ylabel('Correct (%)'); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title('Per participant, two public low-end cameras', loc='left', color=INK, fontsize=8); panel(ax, 'b')
    C.save_fig(fig, 'fig5_v5' + ('_evye' if evye else ''), bbox_inches='tight'); plt.close(fig)
    return dict(panel_a_rows=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in rows], panel_a_checks=chk, panel_b=per)


# ------------------------------------------------------------------------------------------------ Fig 6
DET = [('3DeepVOG', 320, 43.93, BLUE, '-'), ('RITnet', 640, 56.2, ORANGE, '--'), ('PuRe', 320, 47.3, AQUA, ':')]


def fig6():
    plt.rcdefaults(); plt.rcParams.update(ARIAL)
    s_of = lambda V, d, Dmm, F: V * Dmm / (F * d)
    F = np.geomspace(15, 300, 300); fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6), constrained_layout=True)
    ax = axs[0]
    for name, V, d, col, ls in DET: ax.plot(F, s_of(V, d, 4.0, F), ls, color=col, label=name)
    ax.axhspan(0.01, 0.5, color='#f3e3dc', zorder=0); ax.axhspan(0.5, 0.6, color='#f6efe2', zorder=0)
    ax.text(17, 0.13, 'correction\nneeded (s < 0.5)', fontsize=6.5, color=INK2); ax.text(17, 0.535, 'optional (0.5–0.6)', fontsize=6.5, color=INK2)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(15, 300); ax.set_ylim(0.05, 4)
    ax.set_xticks([20, 30, 50, 100, 200]); ax.set_xticklabels(['20', '30', '50', '100', '200']); ax.set_yticks([0.1, 0.2, 0.5, 1, 2]); ax.set_yticklabels(['0.1', '0.2', '0.5', '1', '2']); ax.minorticks_off()
    ax.set_xlabel('Field of view at the eye along the limiting side, F (mm)'); ax.set_ylabel('Apparent scale s'); ax.grid(color=GRID, lw=0.6)
    ax.set_title('Apparent scale of a 4-mm pupil', loc='left', color=INK); ax.legend(frameon=False, loc='upper right'); panel(ax, 'a')
    ax = axs[1]; Dm = np.linspace(2, 8, 50)
    for name, V, d, col, ls in DET: ax.plot(Dm, V * Dm / (0.5 * d), ls, color=col, label=name)
    ax.set_xlabel('Pupil diameter D (mm)'); ax.set_ylabel('Largest field of view F for s ≥ 0.5 (mm)'); ax.set_xlim(2, 8); ax.set_ylim(0, 260)
    ax.grid(color=GRID, lw=0.6); ax.set_title('Design limit without correction', loc='left', color=INK); ax.legend(frameon=False, loc='upper left'); panel(ax, 'b')
    C.save_fig(fig, 'fig6_v5', bbox_inches='tight'); plt.close(fig)
    return {name: dict(F_max_s05_mm_for_3_4_5mm=[round(V * x / (0.5 * d), 1) for x in (3, 4, 5)]) for name, V, d, *_ in DET}


# ------------------------------------------------------------------------------------------------ Fig 7
def windows():
    """Per camera and detector: M1 and median diameter ratio per target footprint, recomputed from the window npz files with
    the w_eval.py rules (>= 10 valid windows) and checked against results_W.json / results_A4.json."""
    W = C.load_json(C.WDIR / 'results_W.json'); A4j = C.load_json(C.A4 / 'results_A4.json'); out = {}
    for det, stem, wkey in (('3DeepVOG', 'original', '3dv'), ('RITnet', 'ritnet', 'ritnet'), ('PuRe', 'pure', 'pure')):
        out[det] = {}
        for cam in ('pupilext', 'mrnirp', 'imvia'):
            z = C.load_npz(C.A4 / f'pupilext_{stem}.npz') if cam == 'pupilext' else C.load_npz(C.WDIR / 'out' / f'{cam}_{stem}.npz')
            v, ok, ra, T = z['valid'], z['ok'], z['ratio'], z['T']
            M1 = [round(float(ok[:, i][v[:, i]].mean() * 100), 1) if v[:, i].sum() >= 10 else None for i in range(len(T))]
            DR = [round(float(np.nanmedian(ra[:, i][v[:, i]])), 3) if v[:, i].sum() >= 10 and np.isfinite(ra[:, i][v[:, i]]).any() else None for i in range(len(T))]
            assert M1 == W['models'][wkey][cam]['M1'] and DR == W['models'][wkey][cam]['diam_ratio_median'], (det, cam)
            if cam == 'pupilext': assert M1 == A4j['results'][stem]['pupilext']['M1'], det
            out[det][cam] = dict(T=[int(t) for t in T], valid=v.sum(0).tolist(), pupils=int(v.shape[0]), M1=M1, diam_ratio_median=DR)
    return out


def fig7(rc_path):
    plt.rcdefaults()
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    rcj = C.load_json(rc_path); rc = rcj['detectors']; bl = C.load_json(C.BAND)['results']; win = windows()
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.35))
    COL = {'3DeepVOG': '#1f4e79', 'RITnet': '#c0504d', 'PuRe': '#4f8f3a'}
    CAM = {'pupilext': (':', 's', 'PupilEXT'), 'mrnirp': ('-', 'o', 'MR-NIRP'), 'imvia': ('--', '^', 'IMVIA')}
    mid = lambda s: np.sqrt(max(float(s.split('-')[0]), 4.5) * min(float(s.split('-')[1]), 80))
    a = ax[0]
    b = bl['openeds|3DeepVOG']; a.plot(b['fov_footprint_median'], b['fov_rate'], '--', color='0.5', lw=1, label='development sweep')
    for det in ['3DeepVOG', 'RITnet', 'PuRe']:
        bins = rc[det]['bins']; x = [mid(r['px']) for r in bins]; y = [r['observed'] for r in bins]
        lo = [r['observed'] - r['ci95'][0] for r in bins]; hi = [r['ci95'][1] - r['observed'] for r in bins]
        a.errorbar(x, y, yerr=[lo, hi], fmt='o-', ms=3, lw=1, capsize=1.5, color=COL[det], label=det)
    tot = rcj['totals']['3DeepVOG']; words = {5: 'Five', 6: 'Six', 7: 'Seven', 8: 'Eight'}
    a.set_title(f"(a) {words.get(tot['n_devices'], tot['n_devices'])} public cameras, {tot['n']:,} images", fontsize=8); a.set_ylabel('Pupils located (%)')
    a = ax[1]
    for det in ['3DeepVOG', 'RITnet', 'PuRe']:
        for cam, (ls, mk, _) in CAM.items():
            w = win[det][cam]; T = np.array(w['T']); y = np.array([np.nan if v is None else v for v in w['M1']], float); m = np.isfinite(y)
            a.plot(T[m], y[m], ls, marker=mk, ms=2.6, lw=0.9, color=COL[det], mfc='white' if cam == 'imvia' else COL[det])
    a.set_title('(b) Field of view varied, real context', fontsize=8)
    a = ax[2]
    for cam, (ls, mk, _) in CAM.items():
        w = win['3DeepVOG'][cam]; T = np.array(w['T']); y = np.array([np.nan if v is None else v for v in w['diam_ratio_median']], float); m = np.isfinite(y) & (T >= 10)
        a.plot(T[m], (y[m] - 1) * 100, ls, marker=mk, ms=2.6, lw=0.9, color=COL['3DeepVOG'], mfc='white' if cam == 'imvia' else COL['3DeepVOG'])
    a.axhline(0, color='0.6', lw=.6); a.axhspan(-10, 10, color='0.9', zorder=0); a.set_ylim(-25, 220)
    a.set_title('(c) Diameter bias, 3DeepVOG', fontsize=8); a.set_ylabel('Median diameter error (%)')
    for i, a in enumerate(ax):
        a.set_xscale('log'); a.set_xticks([6, 10, 20, 50]); a.set_xticklabels(['6', '10', '20', '50']); a.minorticks_off()
        a.set_xlim(4.5 if i == 0 else 5.5 if i == 1 else 8, 80 if i == 0 else 50); a.set_xlabel('Pupil footprint (px)')
        a.axvline(13, color='0.75', lw=.6, zorder=0); a.axvline(20, color='0.75', lw=.6, zorder=0)
        if i < 2: a.set_ylim(-3, 103)
        if i == 0: a.legend(fontsize=5.5, frameon=False, loc='upper left', handlelength=2.2)
        else:
            h = [Line2D([], [], color='0.3', ls=ls, marker=mk, ms=2.6, lw=0.9, mfc='white' if c == 'imvia' else '0.3', label=lab) for c, (ls, mk, lab) in CAM.items()]
            a.legend(handles=h, fontsize=5.2, frameon=False, loc='center left' if i == 1 else 'upper right', bbox_to_anchor=(-0.02, 0.6) if i == 1 else None, handlelength=1.8, handletextpad=0.4)
    fig.tight_layout(pad=.4, w_pad=.8); C.save_fig(fig, 'fig7_v5'); plt.close(fig)
    return win


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--evye-results'); ap.add_argument('--evye-s', type=float); ap.add_argument('--evye-label', default='EV-Eye, DAVIS346 near-eye\n(48 people)')
    ap.add_argument('--real-curve', default=str(C.OUT / 'real_curve_v5.json')); a = ap.parse_args()
    evye = None
    if a.evye_results:
        assert a.evye_s is not None, '--evye-s required'
        r = C.load_json(a.evye_results)['D']['methods']
        evye = dict(label=a.evye_label, s=a.evye_s, legacy=float(r['base:whole:H0']['all']), corrected=float(r['base:whole:v10']['all']), open=None)
    info = dict(note='POST HOC figures from frozen data', fig5_v5=fig5(evye), fig6_v5=fig6(), fig7_v5_windows=fig7(Path(a.real_curve)), evye_included=evye is not None)
    C.save_json(C.OUT / ('figure_data_v5' + ('_evye' if evye else '') + '.json'), info)
    C.finish('s5' + ('_evye' if evye else ''), __file__)


if __name__ == '__main__':
    main()
