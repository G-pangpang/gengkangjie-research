"""Post hoc (2026-12-03), labels only: signed diameter bias of TEyeD-Dikablis pupil labels on occluded frames,
relative to the TEyeD label of the nearest clean frame (the DK-Occ reference), on exactly the DK-Occ frames (data/cache/dkocc/meta.npz).
Diameter = 2*sqrt(ab) (meta stores semi-axes in ref/label[2:4]). Unit = recording group + subject index (as in the paper).
Noise floor: the same comparison between two clean frames 1-2 frames apart in the same recordings (selection npz + pupil_eli.txt).
No images, no models. Usage: python teyed_label_bias.py <analysis_inputs root> <out json>
"""
import sys, json, glob, os, time
import numpy as np
B, OUTP = sys.argv[1], sys.argv[2]
D = np.load(B + r'\project\data\cache\dkocc\meta.npz'); D = {k: D[k] for k in D.files}
occ_rows = D['kind'] == 'occ'
r_lab = np.sqrt(D['label'][:, 2] * D['label'][:, 3]); r_ref = np.sqrt(D['ref'][:, 2] * D['ref'][:, 3])
bias = (r_lab / r_ref - 1) * 100
units = sorted(set(D['subject'][occ_rows]))
units = [u for u in units if (occ_rows & (D['subject'] == u)).sum() >= 10]
grp = lambda u: u.split('_')[0].replace('Dikablis', '').replace('dikablis', '')
bins = [(0.25, 0.5), (0.5, 0.75), (0.75, 1.01), (0.5, 1.01)]

def unit_stats(mask):
    out = {}
    for u in units:
        k = mask & (D['subject'] == u) & np.isfinite(bias)
        if k.sum() >= 10: out[u] = dict(n=int(k.sum()), signed=float(np.median(bias[k])), abs=float(np.median(np.abs(bias[k]))))
    return out

def summarise(us):
    s = np.array([v['signed'] for v in us.values()]); a = np.array([v['abs'] for v in us.values()])
    if not len(s): return None
    rng = np.random.default_rng(2026); bs = [np.mean(rng.choice(s, len(s))) for _ in range(5000)]
    return dict(units=len(s), frames=int(sum(v['n'] for v in us.values())), signed_macro=float(s.mean()), signed_ci95_unit_bootstrap=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                abs_macro=float(a.mean()), units_below_minus5=int((s < -5).sum()), units_above_plus5=int((s > 5).sum()), units_within5=int((np.abs(s) <= 5).sum()),
                signed_unit_range=[float(s.min()), float(s.max())], signed_unit_quartiles=[float(np.percentile(s, q)) for q in (25, 50, 75)])

res = dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), status='post hoc, labels only (no images, no models)',
           definition='signed = median over frames of sqrt(ab)_label(occluded frame) / sqrt(ab)_label(nearest clean frame within +-2) - 1, per unit; macro over units')
res['all_occluded'] = summarise(unit_stats(occ_rows))
res['by_occlusion'] = {f'{lo}-{hi}': summarise(unit_stats(occ_rows & (D['occ'] >= lo) & (D['occ'] < hi))) for lo, hi in bins}
res['by_group'] = {g: summarise({u: v for u, v in unit_stats(occ_rows).items() if grp(u) == g}) for g in sorted({grp(u) for u in units})}
res['by_group_heavy'] = {g: summarise({u: v for u, v in unit_stats(occ_rows & (D['occ'] >= 0.5)).items() if grp(u) == g}) for g in sorted({grp(u) for u in units})}
res['per_unit'] = unit_stats(occ_rows)

# noise floor from full annotations: clean frame i vs clean frame i+g (g = 1, 2), same recordings
SEL = B + r'\project\research\amodal_occlusion_20261104\dkocc'; ANN = B + r'\project\data\cache\teyed_peek\Dikablis\ANNOTATIONS'
recs = sorted(set(D['rec'])); floor = {1: {}, 2: {}}
for rec in recs:
    pe = os.path.join(ANN, rec + '.mp4pupil_eli.txt'); sp = os.path.join(SEL, rec + '.npz')
    if not (os.path.exists(pe) and os.path.exists(sp)): continue
    rows = []
    for ln in open(pe, encoding='utf8', errors='replace').read().splitlines()[1:]:
        v = [x for x in ln.strip().split(';') if x != '']
        if v: rows.append([float(x) for x in v])
    E = np.array([r[1:6] for r in rows]); clean = np.load(sp)['clean']; n = min(len(E), len(clean)); r = np.sqrt(E[:n, 3] * E[:n, 4]); c = clean[:n]
    u = D['subject'][D['rec'] == rec][0]
    for g in (1, 2):
        k = c[:-g] & c[g:]
        if k.sum(): floor[g].setdefault(u, []).append((r[g:][k] / r[:-g][k] - 1) * 100)
res['noise_floor_clean_pairs'] = {}
for g in (1, 2):
    per = {u: np.concatenate(v) for u, v in floor[g].items() if u in units}
    s = np.array([np.median(v) for v in per.values()]); a = np.array([np.median(np.abs(v)) for v in per.values()])
    res['noise_floor_clean_pairs'][f'gap{g}'] = dict(units=len(per), pairs=int(sum(len(v) for v in per.values())), signed_macro=float(s.mean()), abs_macro=float(a.mean()))
json.dump(res, open(OUTP, 'w', encoding='utf8'), indent=1)
for k in ['all_occluded']: print(k, json.dumps(res[k]))
for k, v in res['by_occlusion'].items(): print('occ', k, json.dumps(v))
for k, v in res['by_group'].items(): print('group', k, json.dumps(v))
for k, v in res['by_group_heavy'].items(): print('group heavy', k, json.dumps(v))
print('noise floor', json.dumps(res['noise_floor_clean_pairs']))
