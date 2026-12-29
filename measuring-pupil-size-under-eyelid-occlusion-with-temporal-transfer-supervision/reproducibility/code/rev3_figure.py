"""R3-H: summary figure of diameter error under every reference (unit-level values from revision3_20261108/synth_deep.json,
which copies the published per-unit values of each evaluation and adds synth_deep). Writes paper/figs/fig10_summary.{png,pdf}."""
import sys, json, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
from scipy import stats
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R3 = M.OUT / 'revision3_20261108'; FIG = M.OUT / 'paper' / 'figs'
PANELS = [('ire_heavy', 'IREye4Task, heavily occluded\nneighbouring-frame reference', 'subjects'),
          ('deep_d7-15', 'IREye4Task, 7–15 frames into occlusion\ninterpolated reference', 'subjects'),
          ('ltb_heavy', 'Lid-transplant composites, heavy\nfull-pupil label of t′', 'subjects'),
          ('dk_occ', 'DK-Occ (Dikablis), occluded\nneighbouring-frame reference', 'units'),
          ('se_heavy_absdiam', 'SE-Occ (DAVIS346), occlusion ≥ 0.5\nhuman full-ellipse annotation', 'users'),
          ('se_heavy80_absdiam', 'SE-Occ (DAVIS346), occlusion ≥ 0.8\nhuman full-ellipse annotation', 'users')]
METHODS = [('cond', 'CondSeg-style', '#9467bd', 'o'), ('synth', 'Synthetic occlusion', '#2ca02c', 's'), ('synth_deep', 'Synthetic occlusion, deep ᵃ', '#2ca02c', 'D'),
           ('ellseg_zs', 'EllSeg, released weights', '#ff7f0e', '^'), ('ellseg_tts', 'EllSeg fine-tuned + TTS', '#8c564b', 'v'), ('tts', 'TTS (U-Net)', '#1f77b4', 'o')]

def main():
    U = json.loads((R3 / 'synth_deep.json').read_text(encoding='utf8'))['units']
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharey=True); summary = {}
    for ax, (key, title, unit) in zip(axes.flat, PANELS):
        ys = np.arange(len(METHODS))[::-1]; xmax = 0
        for y, (m, lab, col, mk) in zip(ys, METHODS):
            v = U.get(f'{key}|{m}')
            if not v: continue
            x = np.array(list(v.values()), float); n = len(x); mu = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
            ax.errorbar(mu, y, xerr=h, fmt=mk, color=col, mfc=('white' if m == 'synth_deep' else col), ms=6, lw=1.6, capsize=0)
            ax.text(mu + h + 0.4, y, f'{mu:.1f}', va='center', fontsize=7.5, color='#333333'); xmax = max(xmax, mu + h); summary.setdefault(key, {})[m] = dict(mean=float(mu), ci=[float(mu - h), float(mu + h)], n=n)
        n_units = max(d['n'] for d in summary[key].values())
        ax.set_title(f'{title}\n({n_units} {unit})', fontsize=8.5); ax.set_xlim(0, max(xmax * 1.25, 10)); ax.grid(axis='x', color='#e5e5e5', lw=0.6); ax.set_axisbelow(True)
        for s in ['top', 'right']: ax.spines[s].set_visible(False)
    for ax in axes[:, 0]: ax.set_yticks(np.arange(len(METHODS))[::-1]); ax.set_yticklabels([m[1] for m in METHODS], fontsize=8.5)
    for ax in axes[1]: ax.set_xlabel('median diameter error (%)', fontsize=8.5)
    fig.text(0.01, 0.005, 'Mean over units with 95% t-interval. ᵃ One seed (third revision, post hoc); other trained arms: mean of three seeds.', fontsize=7.5, color='#555555')
    fig.tight_layout(rect=(0, 0.02, 1, 1)); FIG.mkdir(exist_ok=True)
    for ext in ['png', 'pdf']: fig.savefig(FIG / f'fig10_summary.{ext}', dpi=220)
    (R3 / 'summary_figure.json').write_text(json.dumps(summary, indent=1), encoding='utf8'); print(json.dumps({k: {m: round(v['mean'], 1) for m, v in d.items()} for k, d in summary.items()}, indent=0))

if __name__ == '__main__':
    main()
