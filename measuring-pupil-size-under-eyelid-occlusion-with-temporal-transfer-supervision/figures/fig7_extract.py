"""Inputs for the redrawn figures (manuscript v7), read from the archived project zip (read only) -> analysis_inputs/figures_v7/.
Six test frames of Figure 3 are streamed out of the compressed image cache; nothing else of that cache is written."""
import json, sys, zipfile
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent.parent; O = R / 'analysis_inputs/figures_v7'; O.mkdir(exist_ok=True)
z = zipfile.ZipFile(next(R.glob('Measuring*.zip'))); A = 'project/research/amodal_occlusion_20261104/'; names = {n[n.index('project/'):]: n for n in z.namelist() if 'project/' in n and '/release/' not in n}
W = {f'{A}revision_20261107/ltb/{n}': f'ltb_{n}' for n in ('test_images.npy', 'test_meta.npz', 'test_preds.npz', 'test_results.json')}
W |= {f'{A}dkocc/preds/{n}.npy': f'dk_{n}.npy' for n in ['ellseg_all_zeroshot'] + [f'{a}_s{s}' for a in ('tts', 'cond', 'synth') for s in range(3)]}
W |= {f'{A}test/{a}_s0_pred.npz': f'test_{a}_s0_pred.npz' for a in ('tts', 'cond')} | {f'{A}paper/figs/fig{i}_frames.json': f'fig{i}_frames.json' for i in (1, 2)}
W |= {f'project/data/cache/amodal_ire/{s}_meta.npz': f'ire_{s}_meta.npz' for s in ('test', 'val')}
for a, b in W.items():
    if not (O / b).exists(): (O / b).write_bytes(z.read(names[a]))
idx = json.loads((O / 'fig1_frames.json').read_text(encoding='utf8'))['cache_index']
if not (O / 'fig1_images.npy').exists():
    with z.open(names['project/data/cache/amodal_ire/test_images.npy']) as f:
        v = np.lib.format.read_magic(f); sh, fo, dt = np.lib.format.read_array_header_1_0(f); print(sh, fo, dt); n = int(np.prod(sh[1:])) * dt.itemsize; got = {}; k = 0
        while k <= max(idx):
            if k in idx: got[k] = np.frombuffer(f.read(n), dt).reshape(sh[1:]); k += 1
            else:
                t = min([i for i in idx if i > k]); left = (t - k) * n
                while left: left -= len(f.read(min(left, 1 << 24)))
                k = t
    np.save(O / 'fig1_images.npy', np.stack([got[i] for i in idx]))
print(sorted((p.name, p.stat().st_size) for p in O.iterdir()))
m = np.load(O / 'ire_test_meta.npz'); print({k: (m[k].shape, str(m[k].dtype)) for k in m.files}); print(idx, m['subject'][idx], (O / 'fig2_frames.json').read_text())
