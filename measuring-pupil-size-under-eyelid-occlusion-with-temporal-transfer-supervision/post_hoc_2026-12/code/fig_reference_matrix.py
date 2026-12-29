"""Reference x method matrix (replacement candidate for Fig. 8). Values copied from draft_v4 Tables 2, 3, 4, 6, 7 and Supplementary Table S16.
Median |diameter error| (%), unit macro. No computation beyond plotting. Usage: python fig_reference_matrix.py <out dir>"""
import sys, os, csv
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
methods = ['CondSeg-\nstyle','Synthetic\nocclusion', 'Synthetic,\ndeep †', 'Real-lid\npaste', 'EllSeg,\nreleased', 'EllSeg\n+ TTS', 'TTS']
family = ['visibility', 'synthesis', 'synthesis', 'synthesis', 'other', 'TTS', 'TTS']
rows = [  # (label, assumption, values, source)
    ('IREye4Task · heavy occlusion\nvs nearest clean frame', 'time: shares the TTS target', [25.1, 9.5, 10.5, 10.5, 8.8, 5.7, 5.9], 'Table 2; S16'),
    ('IREye4Task · 7–15 frames deep\nvs interpolated diameter', 'time, beyond any TTS target', [29.8, 15.4, 14.8, 17.6, 17.9, 11.3, 9.8], 'Table 4'),
    ('IREye4Task · lid-transplant composites\nvs full-pupil label', 'construction: shares synthesis', [27.0, 4.7, 6.9, 5.0, 6.7, 6.0, 6.8], 'Table 3; S16'),
    ('DK-Occ (2nd device) · occluded\nvs nearest clean frame', 'time; EllSeg data may include device', [20.5, 15.7, 15.6, 17.0, 12.7, 13.1, 14.8], 'Table 6; S16'),
    ('SE-Occ (3rd device) · occlusion ≥ 0.5\nvs another group\'s full ellipses', 'human annotation (partly time)', [16.7, 11.6, 10.9, 12.3, 12.2, 10.5, 10.2], 'Table 7; S16'),
    ('SE-Occ (3rd device) · occlusion ≥ 0.8\nvs another group\'s full ellipses', 'human annotation (partly time)', [24.1, 17.3, 14.9, 15.0, 18.5, 12.4, 11.6], 'Table 7; S16'),
]
V = np.array([r[2] for r in rows])
with open(os.path.join(out, 'reference_matrix_data.csv'), 'w', newline='', encoding='utf8') as f:
    w = csv.writer(f); w.writerow(['reference', 'assumption'] + [m.replace('\n', ' ') for m in methods] + ['source'])
    for r in rows: w.writerow([r[0].replace('\n', ' '), r[1]] + r[2] + [r[3]])
# colour: error relative to the best amodal method in the row (ratio), single blue hue light -> dark
amod = slice(1, None)
best = V[:, amod].min(1, keepdims=True); ratio = V / best
cmap = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
fig, ax = plt.subplots(figsize=(10.2, 4.6))
im = ax.imshow(np.clip(ratio, 1, 3), cmap=cmap, vmin=1, vmax=3, aspect='auto')
for i in range(V.shape[0]):
    j_best = 1 + int(np.argmin(V[i, amod]))
    for j in range(V.shape[1]):
        dark = np.clip(ratio[i, j], 1, 3) > 2.0
        ax.text(j, i, f'{V[i, j]:.1f}', ha='center', va='center', fontsize=10, color='#ffffff' if dark else '#191919', fontweight='bold' if j == j_best else 'normal')
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec='#ffffff', lw=2))
    ax.add_patch(plt.Rectangle((j_best - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec='#191919', lw=2.2))
ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, fontsize=9, color='#191919')
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color='#191919')
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
ax.axvline(0.5, color='#666666', lw=1.0)
ax2 = ax.secondary_yaxis('right'); ax2.set_yticks(range(len(rows))); ax2.set_yticklabels([r[1] for r in rows], fontsize=8, color='#666666'); ax2.tick_params(length=0); ax2.spines['right'].set_visible(False)
ax.xaxis.tick_top()
cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.05, pad=0.04, aspect=40)
cb.set_label('error relative to the best amodal method in the row (×; capped at 3)', fontsize=8, color='#666666'); cb.ax.tick_params(labelsize=8, colors='#666666'); cb.outline.set_visible(False)
ax.set_title('Median diameter error (%) by reference. Boxed: most accurate amodal method in each row.', fontsize=9.5, color='#191919', loc='left', pad=34)
fig.tight_layout()
for ext in ('png', 'pdf'): fig.savefig(os.path.join(out, f'fig8_reference_matrix.{ext}'), dpi=220, facecolor='#ffffff')
print('rows', len(rows), 'best per row:', [methods[1 + int(np.argmin(r[amod]))].replace('\n', ' ') for r in V])
