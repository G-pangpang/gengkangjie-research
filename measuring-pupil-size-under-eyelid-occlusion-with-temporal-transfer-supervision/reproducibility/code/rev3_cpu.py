"""Third revision, CPU-only analyses on saved labels and predictions (revision3_plan.md R3-D, R3-E, R3-F). No model is run.
  audit     R3-F: SE-Occ identical-axes counts (any vs nearest open frame), SE sample flow, S8 frames outside task blocks
  iou       R3-D: per-frame IoU of predicted vs annotated SE-Occ ellipses at native resolution (4x supersampled), by occlusion
  friedman  R3-E: exact permutation Friedman test for the task-type rejection shares (subjects with all four types)
Writes revision3_20261108/{audit.json, se_iou.json, friedman_exact.json}."""
import sys, json, math, itertools, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M

R3 = M.OUT / 'revision3_20261108'; SE = M.ROOT / 'data/cache/swifteye'; PR = M.OUT / 'swifteye/preds'

def se_meta():
    z = np.load(SE / 'meta.npz'); return {k: z[k] for k in z.files}

def audit():
    m = se_meta(); occ = m['occ']; ref = m['ref'].astype(float); seq = m['seq']; fr = m['frame']; out = {}
    heavy = np.where(occ >= 0.5)[0]; any_id = 0; near_id = 0; has_open = 0; near_tie = 0; any_or_near = 0
    for i in heavy:
        o = np.where((seq == seq[i]) & (occ < 0.25))[0]
        if len(o) == 0: continue
        has_open += 1
        same = np.abs(ref[o, 2] - ref[i, 2]) + np.abs(ref[o, 3] - ref[i, 3]) < 1e-3
        any_id += bool(same.any())
        dist = np.abs(fr[o] - fr[i]); nearest = o[dist == dist.min()]
        sn = np.abs(ref[nearest, 2] - ref[i, 2]) + np.abs(ref[nearest, 3] - ref[i, 3]) < 1e-3
        near_id += bool(sn[0]); near_tie += bool(sn.any())
    out['se_identical_axes'] = dict(heavy_frames=int(len(heavy)), heavy_with_open_frame_in_sequence=has_open,
        identical_to_any_open_frame=any_id, identical_to_nearest_open_frame_first=near_id, identical_to_a_nearest_open_frame_ties_either=near_tie,
        note='any = definition registered in swifteye_hypotheses.json and used for the sensitivity subset; nearest = provenance audit')
    out['se_flow'] = dict(sequences=int(len(np.unique(seq))), images=int(len(np.unique(seq)) * 5), annotated=int(len(occ)), users=int(len(np.unique(m['user']))),
        heavy=int((occ >= 0.5).sum()), heavy80=int((occ >= 0.8).sum()), partial=int(((occ >= 0.25) & (occ < 0.5)).sum()), open=int((occ < 0.25).sum()),
        paper_described=2400)
    T = json.loads((M.OUT / 'revision2_20261108/task_rejection.json').read_text(encoding='utf8'))
    fr_ = T['frames']; types = ['cog', 'per', 'phy', 'com']
    out['s8_frames'] = dict(in_task_types=int(sum(v for k, v in fr_.items() if k.split('_')[1] in types)), outside_task_blocks=int(sum(v for k, v in fr_.items() if k.split('_')[1] == 'other')),
        total=int(sum(fr_.values())), other_share_by_subject={s: v.get('other') for s, v in T['per_subject'].items()})
    o = [v.get('other') for v in T['per_subject'].values() if v.get('other') is not None]; out['s8_frames']['other_share_mean'] = float(np.mean(o))
    (R3 / 'audit.json').write_text(json.dumps(out, indent=1), encoding='utf8'); print(json.dumps(out, indent=1))

def to_abt(P, s):
    cx, cy, r = P[:, 0] / s, P[:, 1] / s, np.exp(P[:, 2].astype(float)) / s; eps = np.clip(np.hypot(P[:, 3], P[:, 4]), 0, 0.99)
    a = r / np.sqrt(1 - eps); b = r * np.sqrt(1 - eps); th = 0.5 * np.arctan2(P[:, 4], P[:, 3]); return cx, cy, a, b, th

def inside(X, Y, cx, cy, a, b, th):
    c, s = math.cos(th), math.sin(th); dx, dy = X - cx, Y - cy; u = dx * c + dy * s; v = -dx * s + dy * c
    return (u / max(a, 1e-6)) ** 2 + (v / max(b, 1e-6)) ** 2 <= 1

def iou_one(e1, e2, step=0.25):
    if not all(np.isfinite(e1)) or e1[2] <= 0.3 or e1[0] < -100: return 0.0
    R = max(e1[2], e2[2]) + 1
    x0 = min(e1[0], e2[0]) - R; x1 = max(e1[0], e2[0]) + R; y0 = min(e1[1], e2[1]) - R; y1 = max(e1[1], e2[1]) + R
    if (x1 - x0) * (y1 - y0) > 4e5: return 0.0
    X, Y = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
    A = inside(X, Y, *e1); B = inside(X, Y, *e2); u = (A | B).sum(); return float((A & B).sum() / u) if u else 0.0

def iou():
    m = se_meta(); s = 640 / m['hw'][:, 0]; ref = m['ref'].astype(float); occ = m['occ']; user = m['user']
    refe = [(ref[i, 0], ref[i, 1], ref[i, 2], ref[i, 3], math.radians(ref[i, 4])) for i in range(len(occ))]
    runs = sorted(p.stem for p in PR.glob('*.npy') if not p.stem.endswith('_ok'))
    bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    per = {}
    for nm in runs:
        P = np.load(PR / f'{nm}.npy').astype(float); cx, cy, a, b, th = to_abt(P, s)
        if (PR / f'{nm}_ok.npy').exists(): ok = np.load(PR / f'{nm}_ok.npy')
        else: ok = np.isfinite(P).all(1) & (P[:, 0] > -500)
        v = np.array([iou_one((cx[i], cy[i], a[i], b[i], th[i]), refe[i]) if ok[i] else 0.0 for i in range(len(occ))]); per[nm] = v; print(nm, round(float(v[occ > 0.8].mean()), 3), flush=True)
    arms = sorted(set(k.rsplit('_s', 1)[0] if k[-3:-1] == '_s' else k for k in per))
    out = dict(n_frames={f'gt{0.8}': int((occ > 0.8).sum()), 'ge0.8': int((occ >= 0.8).sum())}, published=dict(source='Swift-Eye (Zhang et al. 2024), Section 4.4, occlusion > 80%',
               swift_eye=0.702, ellseg_retrained_by_swifteye_authors=0.58, f1_swift_eye=0.817, f1_ellseg=0.726), arms={})
    for a in arms:
        ks = [k for k in per if k == a or (k.rsplit('_s', 1)[0] == a and k[-3:-1] == '_s')]; V = np.mean([per[k] for k in ks], 0)
        dice = np.mean([2 * per[k] / (1 + per[k]) for k in ks], 0)
        u80 = [V[(occ > 0.8) & (user == u)].mean() for u in np.unique(user) if ((occ > 0.8) & (user == u)).sum() >= 3]
        out['arms'][a] = dict(seeds=len(ks), iou_gt80_frame_mean=float(V[occ > 0.8].mean()), dice_gt80_frame_mean=float(dice[occ > 0.8].mean()), iou_gt80_user_macro=float(np.mean(u80)),
                              n_users_gt80=len(u80), iou_heavy_frame_mean=float(V[occ >= 0.5].mean()), iou_open_frame_mean=float(V[occ < 0.25].mean()),
                              by_bin={f'{lo:.1f}-{min(hi, 1):.1f}': (float(V[(occ >= lo) & (occ < hi)].mean()) if ((occ >= lo) & (occ < hi)).any() else None) for lo, hi in bins},
                              per_seed_gt80=[float(per[k][occ > 0.8].mean()) for k in ks])
    out['bin_counts'] = {f'{lo:.1f}-{min(hi, 1):.1f}': int(((occ >= lo) & (occ < hi)).sum()) for lo, hi in bins}
    (R3 / 'se_iou.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    for a, v in sorted(out['arms'].items(), key=lambda kv: -kv[1]['iou_gt80_frame_mean']): print(f"{a:16s} IoU>0.8 {v['iou_gt80_frame_mean']:.3f} (Dice {v['dice_gt80_frame_mean']:.3f}; user macro {v['iou_gt80_user_macro']:.3f}) heavy {v['iou_heavy_frame_mean']:.3f} open {v['iou_open_frame_mean']:.3f} seeds {[round(x, 3) for x in v['per_seed_gt80']]}")

def friedman():
    T = json.loads((M.OUT / 'revision2_20261108/task_rejection.json').read_text(encoding='utf8')); types = ['cog', 'per', 'phy', 'com']
    S = np.array([[T['per_subject'][s][t] for t in types] for s in T['per_subject'] if all(T['per_subject'][s].get(t) is not None for t in types)], float)
    n, k = S.shape; ranks = np.argsort(np.argsort(S, 1), 1) + 1
    def Q(R): return 12 / (n * k * (k + 1)) * (R ** 2).sum() - 3 * n * (k + 1)
    q_obs = Q(ranks.sum(0)); perms = np.array(list(itertools.permutations(range(1, k + 1))))
    dist = {tuple([0] * k): 1}
    for _ in range(n):
        nd = {}
        for v, c in dist.items():
            for p in perms:
                key = tuple(np.array(v) + p); nd[key] = nd.get(key, 0) + c
        dist = nd
    tot = sum(dist.values()); p_exact = sum(c for v, c in dist.items() if Q(np.array(v)) >= q_obs - 1e-9) / tot
    from scipy import stats
    out = dict(n_subjects=n, k=k, chi2=float(q_obs), p_asymptotic=float(stats.chi2.sf(q_obs, k - 1)), p_exact_permutation=float(p_exact), permutations=int(tot), shares=S.tolist())
    (R3 / 'friedman_exact.json').write_text(json.dumps(out, indent=1), encoding='utf8'); print(out)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['audit', 'iou', 'friedman']); a = ap.parse_args(); {'audit': audit, 'iou': iou, 'friedman': friedman}[a.stage]()
