"""Compare the repeat runs with each other, with the frozen run (2026-11-11) and with the comparison run (2026-11-24); then M1 on APURE."""
import sys, json
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding='utf8')
H = Path(__file__).resolve().parent; PK = H.parent / 'pkg'; AP = PK / 'direction_a/research'
items = json.loads((AP / 'apure_protocol/annotation_set.json').read_text(encoding='utf8'))['items']
R = {}
for f in sorted((H / 'ritnet_repro').glob('*.npz')): z = np.load(f); R[f.stem] = {k: z[k] for k in z.files}
fr = {'H0': [], 'v10': [], 'v11': []}
for it in items:
    n = it['video'].replace('/', '__').replace(' ', '_') + '.npz'
    a, b = np.load(AP / 'apure_run/v10_ritnet' / n), np.load(AP / 'apure_run/v11_ritnet' / n); i, j = (int(np.flatnonzero(q['idx'] == it['frame'])[0]) for q in (a, b))
    fr['H0'].append(a['centre3'][i, 0]); fr['v10'].append(a['centre'][i]); fr['v11'].append(b['centre'][j])
R['frozen_1111'] = {k: np.array(v) for k, v in fr.items()}
q = np.load(PK / 'project/research/posthoc_scale_baselines_20261124/ritnet/external/apure.npz'); R['compare_1124'] = {k: q[f'{k}__centre'] for k in ('H0', 'v10', 'v11')}
names = list(R)
print('pairs: images with identical / >0.01 px / >1 px different centre (H0, v10, v11); identical raw H0 logits')
for x in range(len(names)):
    for y in range(x + 1, len(names)):
        a, b = R[names[x]], R[names[y]]; s = []
        for k in ('H0', 'v10', 'v11'):
            d = np.linalg.norm(a[k] - b[k], axis=1); same = (np.nan_to_num(a[k], nan=-9) == np.nan_to_num(b[k], nan=-9)).all(1); s.append(f'{same.sum()}/{(d > .01).sum()}/{(d > 1).sum()}')
        print(f'{names[x]:13s} {names[y]:13s}', *s, '| logits', int((a['h'] == b['h']).sum()) if 'h' in a and 'h' in b else '-')
ann = {}
for l in (AP / 'apure_protocol/annotations/A_pass1.jsonl').read_text(encoding='utf8').splitlines():
    if l.strip(): r = json.loads(l); ann[r['item']] = r
sel = [i for i, it in enumerate(items) if ann[it['item']]['state'] == 'visible']; E = np.array([ann[items[i]['item']]['ellipse'][:4] for i in sel], float)
print('M1 (centre within 10% of the annotated major axis), visible n =', len(sel), '; the found flags are not applied, NaN centre = miss')
for n in names: print(f'{n:13s}', *[f"{k} {int((np.nan_to_num(np.linalg.norm(R[n][k][sel] - E[:, :2], axis=1), nan=1e9) <= .1 * E[:, 2:].max(1)).sum())}/{len(sel)}" for k in ('H0', 'v10', 'v11')])
