"""SE-Occ: one-shot evaluation of the frozen models on the Swift-Eye test data (third device), per swifteye/swifteye_hypotheses.json.
  run     needs the hypotheses file; refuses to overwrite swifteye/se_results.json. Frozen runs (final_freeze.json) + real-lid paste arm +
          released EllSeg weights + classical detectors (IREye4Task-validation input scale). Saves per-frame predictions (640x480 frame).
  decide  E0-E9 exactly as registered, user-level statistics and the registered sensitivity subsets -> swifteye/se_report.json.
Model input: cached 320x240 frames (full DAVIS346 frame, INTER_AREA). Centre errors and offsets in px at 640x480 scale."""
import sys, json, time, math, hashlib, argparse
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M

C = M.ROOT / 'data/cache/swifteye'; OUT = M.OUT / 'swifteye'; PRED = OUT / 'preds'; HYP = OUT / 'swifteye_hypotheses.json'; RES = OUT / 'se_results.json'
CATS = ['heavy', 'partial', 'open', 'heavy_adjusted', 'heavy80']; MIN = dict(heavy=5, partial=5, open=10, heavy_adjusted=5, heavy80=5)

def meta():
    z = np.load(C / 'meta.npz'); m = {k: z[k] for k in z.files}; o = m['occ']
    m['mask'] = dict(heavy=o >= 0.5, partial=(o >= 0.25) & (o < 0.5), open=o < 0.25, heavy_adjusted=(o >= 0.5) & ~m['copied'], heavy80=o >= 0.8); return m

def score(P, m):
    s = 640 / m['hw'][:, 0]; cxy = P[:, :2] / s[:, None]; r = np.exp(P[:, 2].astype(np.float64)) / s
    ref = m['ref'].astype(np.float64); de = r / np.sqrt(ref[:, 2] * ref[:, 3]) - 1; ce = np.linalg.norm(cxy - ref[:, :2], axis=1) * s; dy = (cxy[:, 1] - ref[:, 1]) * s
    out = {}
    for cat in CATS:
        mk = m['mask'][cat]; per = {}
        for u in np.unique(m['user'][mk]):
            k = mk & (m['user'] == u)
            if k.sum() < MIN[cat]: continue
            per[str(int(u))] = dict(n=int(k.sum()), absdiam=float(np.median(np.abs(de[k])) * 100), bias=float(np.median(de[k]) * 100), C5=float(np.mean(ce[k] <= 5) * 100),
                                    C10=float(np.mean(ce[k] <= 10) * 100), dy=float(np.median(dy[k])))
        if per: out[cat] = dict(users=per, macro={q: float(np.mean([v[q] for v in per.values()])) for q in ['absdiam', 'bias', 'C5', 'C10', 'dy']}, n=int(mk.sum()))
    return out

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run():
    import torch, amodal_train2 as M2, amodal_classical as K
    from multiprocessing import get_context
    assert HYP.exists(); assert not RES.exists(), 'SE-Occ already evaluated once'
    F = json.loads((M.OUT / 'final_freeze.json').read_text(encoding='utf8')); m = meta(); PRED.mkdir(parents=True, exist_ok=True); part = OUT / 'partial'; part.mkdir(exist_ok=True)
    class DS(torch.utils.data.Dataset):
        def __init__(self): self.ims = np.load(C / 'images.npy', mmap_mode='r')
        def __len__(self): return len(self.ims)
        def __getitem__(self, i): return dict(x=torch.from_numpy(((np.array(self.ims[i]).astype(np.float32) / 255 - 0.45) / 0.25)[None]))
    ds = DS(); idx = np.arange(len(ds))
    res = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), n=len(ds), hypotheses_sha256=sha(HYP), cache_manifest=json.loads((C / 'manifest.json').read_text(encoding='utf8')), runs={}, detection={})
    def cached(name, fn):
        p = part / f'{name}.json'
        if p.exists(): return json.loads(p.read_text(encoding='utf8'))
        P = fn(); np.save(PRED / f'{name}.npy', P.astype(np.float32)); r = score(P, m); p.write_text(json.dumps(r), encoding='utf8'); return r
    def zs():
        es = M2.EllSegNet().cuda(); P = M2.predict2(es, ds, idx, 'ellseg')['pupil']; del es; torch.cuda.empty_cache(); return P
    res['runs']['ellseg_zs'] = cached('ellseg_zs', zs)
    for name in list(F['runs']) + ['paste_s0', 'paste_s1', 'paste_s2']:
        def one(name=name):
            arm = json.loads((M.OUT / 'runs' / name / 'complete.json').read_text(encoding='utf8'))['arm']; kind = 'ellseg' if arm.startswith('ellseg') else 'unet'
            net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / name / 'best.pt', weights_only=True))
            P = M2.predict2(net, ds, idx, kind)['pupil']; del net; torch.cuda.empty_cache(); return P
        res['runs'][name] = cached(name, one); print(name, {k: round(v['macro']['absdiam'], 1) for k, v in res['runs'][name].items()}, flush=True)
    V = json.loads((M.OUT / 'classical_val.json').read_text(encoding='utf8'))
    with get_context('spawn').Pool(16) as pool:
        for det in K.DETS:
            def cl(det=det):
                R = K.detect(C / 'images.npy', idx, V['scale_choice'][det], det, pool); P, ok = K.to_params(R); np.save(PRED / f'{det}_ok.npy', ok); return P
            res['runs'][det] = cached(det, cl); ok = np.load(PRED / f'{det}_ok.npy')
            res['detection'][det] = {c: float(ok[m['mask'][c]].mean() * 100) for c in ['heavy', 'partial', 'open']}; print(det, res['detection'][det], flush=True)
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); RES.write_text(json.dumps(res, indent=1), encoding='utf8'); print('written', RES)

def decide():
    from scipy import stats
    import rev_common as RC
    R = json.loads(RES.read_text(encoding='utf8'))['runs']; m = meta()
    def arm(a, cat='heavy', q='absdiam'):
        ks = [a] if a in R else [f'{a}_s{s}' for s in range(3)]
        if not all(cat in R[k] for k in ks): return {}, None, []
        us = set.intersection(*[set(R[k][cat]['users']) for k in ks]); per = {u: float(np.mean([R[k][cat]['users'][u][q] for k in ks])) for u in us}
        return per, float(np.mean(list(per.values()))) if per else None, [R[k][cat]['macro'][q] for k in ks] if len(ks) == 3 else []
    def lower(a, b, cat='heavy', seeds=True):
        A, ma, pa = arm(a, cat); B, mb, pb = arm(b, cat); us = sorted(set(A) & set(B), key=int)
        if not us: return dict(n=0)
        d = [A[u] - B[u] for u in us]; inf = RC.paired_inference(d, 'less'); need = math.ceil(2 * len(us) / 3)
        sl = sum(x < y for x, y in zip(pa, pb)) if (seeds and pa and pb) else None
        ok = float(np.mean([A[u] for u in us])) < float(np.mean([B[u] for u in us])) and inf['n_favour'] >= need and (sl is None or sl >= 2)
        return dict(pass_=bool(ok), a=float(np.mean([A[u] for u in us])), b=float(np.mean([B[u] for u in us])), users_lower=f"{inf['n_favour']}/{len(us)}", need=need, seeds_lower=sl,
                    mean_diff=inf['mean'], ci_t=inf['ci_t'], wilcoxon_p=inf['wilcoxon_p'], per_seed_diff=[x - y for x, y in zip(pa, pb)] if (pa and pb) else None)
    H = {}
    _, e0, _ = arm('modal', 'open'); H['E0_domain_check'] = dict(pass_=bool(e0 is not None and e0 <= 15), label_trained_open_absdiam=e0)
    H['E1_tts_vs_cond'] = lower('tts', 'cond'); H['E2_tts_vs_modal'] = lower('tts', 'modal'); H['E3_tts_vs_pure'] = lower('tts', 'pure', seeds=False)
    H['E5_tts_vs_synth'] = lower('tts', 'synth'); H['E6_tts_vs_ellseg_zs'] = lower('tts', 'ellseg_zs', seeds=False)
    hk = ['E1_tts_vs_cond', 'E2_tts_vs_modal', 'E3_tts_vs_pure', 'E5_tts_vs_synth', 'E6_tts_vs_ellseg_zs']
    for k, h in zip(hk, RC.holm([H[k]['wilcoxon_p'] for k in hk])): H[k]['wilcoxon_p_holm'] = h
    b4 = {a: arm(a, 'heavy', 'bias')[1] for a in ['cond', 'modal', 'pure']}; H['E4_modal_bias'] = dict(pass_=bool(all(v is not None and v <= -10 for v in b4.values())), bias=b4)
    s = 640 / m['hw'][:, 0]; rad = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * s
    urad = {str(int(u)): float(np.median(rad[m['mask']['open'] & (m['user'] == u)])) for u in np.unique(m['user']) if (m['mask']['open'] & (m['user'] == u)).sum() >= 10}
    tb, _, _ = arm('tts', 'heavy', 'bias'); us = sorted(set(urad) & set(tb), key=int); rho = stats.spearmanr([urad[u] for u in us], [tb[u] for u in us])
    H['E7_small_pupils'] = dict(pass_=bool(rho.correlation < 0 and rho.pvalue < 0.05), spearman=float(rho.correlation), p=float(rho.pvalue), n_users=len(us),
                                radius_quartiles=np.percentile([urad[u] for u in us], [25, 50, 75]).tolist())
    dy = {a: arm(a, 'heavy', 'dy')[1] for a in ['tts', 'synth', 'paste', 'ellseg_tts', 'ellseg_zs', 'cond', 'tts_synth', 'tts_only']}
    amod = ['tts', 'synth', 'paste', 'ellseg_tts', 'ellseg_zs']; patA = min(amod, key=lambda a: abs(dy[a])) == 'tts'; patB = dy['tts'] - dy['synth'] >= 3
    H['E8_centre_descriptive'] = dict(dy=dy, pattern='A' if patA and not patB else ('B' if patB and not patA else ('both' if patA and patB else 'neither')))
    c5t = arm('tts', 'open', 'C5')[1]; c5m = arm('modal', 'open', 'C5')[1]; H['E9_clean_nonregression'] = dict(pass_=bool(c5t >= c5m - 1), tts=c5t, modal=c5m)
    sens = {cat: {k: lower(a, b, cat, seeds=sd) for k, (a, b, sd) in {'E1': ('tts', 'cond', True), 'E2': ('tts', 'modal', True), 'E3': ('tts', 'pure', False), 'E5': ('tts', 'synth', True),
                                                                        'E6': ('tts', 'ellseg_zs', False)}.items()} for cat in ['heavy_adjusted', 'heavy80', 'partial']}
    arms = ['modal', 'cond', 'cond_clean', 'synth', 'paste', 'ellseg_zs', 'ellseg_clean', 'ellseg_tts', 'tts_only', 'tts_couple', 'tts_synth', 'tts', 'pure', 'else', 'excuse', 'pupillabs2d']
    table = {a: {f'{cat}_{q}': arm(a, cat, q)[1] for cat in CATS for q in ['absdiam', 'bias', 'C5', 'C10', 'dy']} for a in arms}
    tb_q = {}
    for a in ['tts', 'cond', 'synth', 'ellseg_zs', 'ellseg_tts']:   # signed error by user-radius quartile (descriptive, for E7)
        bb, _, _ = arm(a, 'heavy', 'bias'); q = np.percentile([urad[u] for u in us], [25, 50, 75])
        tb_q[a] = {f'Q{k + 1}': float(np.mean([bb[u] for u in us if u in bb and np.searchsorted(q, urad[u]) == k])) for k in range(4)}
    rep = dict(hypotheses=H, sensitivity=sens, table=table, signed_error_by_radius_quartile=tb_q, detection=json.loads(RES.read_text(encoding='utf8'))['detection'],
               n_users={cat: len(arm('tts', cat)[0]) for cat in CATS}, n_frames={cat: int(m['mask'][cat].sum()) for cat in CATS})
    (OUT / 'se_report.json').write_text(json.dumps(rep, indent=1, default=float), encoding='utf8')
    print(json.dumps({k: {q: v for q, v in h.items() if q in ('pass_', 'a', 'b', 'users_lower', 'seeds_lower', 'mean_diff', 'ci_t', 'wilcoxon_p_holm', 'bias', 'spearman', 'p', 'pattern', 'dy', 'tts', 'modal', 'label_trained_open_absdiam')} for k, h in H.items()}, indent=0, default=float))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['run', 'decide']); a = ap.parse_args(); {'run': run, 'decide': decide}[a.mode]()
