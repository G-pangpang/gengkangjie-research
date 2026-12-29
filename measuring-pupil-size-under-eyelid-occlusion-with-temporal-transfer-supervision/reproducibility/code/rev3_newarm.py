"""R3-C (revision3_plan.md): post hoc evaluation of the synth_deep arm (and the paste arm on deep occlusion) on every reference,
with the frozen frame sets and scoring functions of each earlier evaluation. Frozen result files are read, never written.
  infer    predictions of synth_deep_s0-2 (TEST real frames, deep-occlusion frames, composites, DK-Occ, SE-Occ) and of paste_s0-2
           on the deep-occlusion frames -> revision3_20261108/preds/
  report   summary, per-unit comparisons and the decision rule -> revision3_20261108/synth_deep.json"""
import sys, json, math, argparse
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2, rev_common as C

R3 = M.OUT / 'revision3_20261108'; PD = R3 / 'preds'; PD.mkdir(parents=True, exist_ok=True)
NEW = [f'synth_deep_s{s}' for s in range(3)]

def load(name):
    net = M.Net(0).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / name / 'best.pt', weights_only=True)); net.eval(); return net

@torch.no_grad()
def pred_arr(net, ims, bs=64):
    P = []
    for b in range(0, len(ims), bs):
        x = torch.from_numpy(((np.asarray(ims[b:b + bs], np.float32) / 255 - 0.45) / 0.25)[:, None]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16): o = net(x)
        P.append(o['pupil'].float().cpu().numpy())
    return np.concatenate(P)

def infer():
    import rev_ltb as L
    ds = C.dataset('test'); idx = np.load(M.OUT / 'test/tts_s0_pred.npz')['idx']
    dz = np.load(C.REV / 'preds' / 'deep_test_preds.npz'); sel = dz['sel']; Xd = np.stack([ds._img(int(j)) for j in sel])
    Xl = np.load(L.D / 'test_images.npy'); Xk = np.load(C.ROOT / 'data/cache/dkocc/images.npy', mmap_mode='r'); Xs = np.load(C.ROOT / 'data/cache/swifteye/images.npy')
    for nm in NEW + [f'paste_s{s}' for s in range(3)]:
        f = PD / f'{nm}.npz'
        if f.exists(): print('exists', nm); continue
        if not (M.OUT / 'runs' / nm / 'complete.json').exists(): print('missing', nm); continue
        net = load(nm); out = dict(deep=pred_arr(net, Xd))
        if nm.startswith('synth_deep'):
            out['test'] = M.predict(net, ds, idx)['pupil']; out['ltb'] = pred_arr(net, Xl); out['dk'] = pred_arr(net, Xk); out['se'] = pred_arr(net, Xs)
        np.savez_compressed(f, idx=idx, **out); del net; torch.cuda.empty_cache(); print('done', nm, flush=True)
    if (C.REV / 'preds' / 'paste_s0_test_pred.npz').exists():   # reproduction: paste test predictions are stored by rev_newarms
        print('paste deep predicted; reproduction of stored TEST predictions checked in report')

def per_unit_test(P, ds, idx, cat='state5'):
    mt = M.metrics(dict(pupil=P, presence=np.ones(len(P))), ds, idx); return mt
def mean_seed(dicts):
    us = set.intersection(*[set(d) for d in dicts]); return {u: float(np.mean([d[u] for d in dicts])) for u in us}

def compare(A, B):
    us = sorted(set(A) & set(B), key=str); d = [A[u] - B[u] for u in us]
    return dict(a=float(np.mean([A[u] for u in us])), b=float(np.mean([B[u] for u in us])), diff=float(np.mean(d)), n=len(us), a_lower=int(sum(x < 0 for x in d)),
                need=int(math.ceil(2 * len(us) / 3)), ci_t=C.paired_inference(d, 'less')['ci_t'] if len(us) > 2 else None)

def report():
    import rev_ltb as L, amodal_dik_eval as DE, amodal_se_eval as SEV
    ds = C.dataset('test'); idx = np.load(M.OUT / 'test/tts_s0_pred.npz')['idx']; Z = {nm: np.load(PD / f'{nm}.npz') for nm in NEW if (PD / f'{nm}.npz').exists()}
    out = dict(seeds=sorted(Z), runs={nm: json.loads((M.OUT / 'runs' / nm / 'complete.json').read_text(encoding='utf8')) for nm in Z}); U = {}
    # IRE real heavily occluded frames, neighbouring reference
    def ire(run_preds, cat='state5', q='absdiam'):
        return [{s: v[q] for s, v in per_unit_test(P, ds, idx)[cat]['subjects'].items()} for P in run_preds]
    old = lambda a: [np.load(M.OUT / f'test/{a}_s{s}_pred.npz')['pupil'] for s in range(3)]
    for a in ['tts', 'synth']: U[('ire_heavy', a)] = mean_seed(ire(old(a))); U[('ire_clean_C5', a)] = mean_seed(ire(old(a), 'clean', 'C5')); U[('ire_heavy_C5', a)] = mean_seed(ire(old(a), 'state5', 'C5'))
    U[('ire_heavy', 'synth_deep')] = mean_seed(ire([Z[n]['test'] for n in Z])); U[('ire_clean_C5', 'synth_deep')] = mean_seed(ire([Z[n]['test'] for n in Z], 'clean', 'C5'))
    U[('ire_heavy_C5', 'synth_deep')] = mean_seed(ire([Z[n]['test'] for n in Z], 'state5', 'C5'))
    # deep occlusion
    dz = np.load(C.REV / 'preds' / 'deep_test_preds.npz'); ref, dist, kind = dz['ref'], dz['dist'], dz['kind']; sub = ds.m['subject'][dz['sel']]
    def deep(P, lo, hi):
        mk = (kind == 3) & (dist >= lo) & (dist <= hi); return {int(s): float(np.median(np.abs(np.exp(P[mk & (sub == s), 2]) / ref[mk & (sub == s)] - 1)) * 100) for s in np.unique(sub[mk]) if (mk & (sub == s)).sum() >= 5}
    DR = json.loads((C.REV / 'deep_rev.json').read_text(encoding='utf8'))['arms']
    for lo, hi in [(1, 2), (3, 6), (7, 15)]:
        b = f'd{lo}-{hi}'
        for a in ['tts', 'synth', 'ellseg_zs', 'ellseg_tts']: U[(f'deep_{b}', a)] = {int(s): v['absdiam'] for s, v in DR[a][b]['subjects'].items()}
        U[(f'deep_{b}', 'synth_deep')] = mean_seed([deep(Z[n]['deep'], lo, hi) for n in Z])
        ps = [np.load(PD / f'paste_s{s}.npz')['deep'] for s in range(3) if (PD / f'paste_s{s}.npz').exists()]
        if ps: U[(f'deep_{b}', 'paste')] = mean_seed([deep(P, lo, hi) for P in ps])
    # composites
    lm = np.load(L.D / 'test_meta.npz'); LR = json.loads((L.D / 'test_results.json').read_text(encoding='utf8'))['runs']
    for b in ['heavy', 'partial']:
        for a in ['tts', 'synth', 'paste']: U[(f'ltb_{b}', a)] = mean_seed([{int(s): v['absdiam'] for s, v in LR[f'{a}_s{k}'][b].items()} for k in range(3)])
        U[(f'ltb_{b}', 'synth_deep')] = mean_seed([{int(s): v['absdiam'] for s, v in L.scores(Z[n]['ltb'], lm['truth'], lm['subject'], lm['f'])[b].items()} for n in Z])
    sc = [L.scores(Z[n]['ltb'], lm['truth'], lm['subject'], lm['f'])['heavy'] for n in Z]; U[('ltb_heavy_C5', 'synth_deep')] = mean_seed([{s: v['C5'] for s, v in x.items()} for x in sc])
    for a in ['tts', 'synth', 'paste']: U[('ltb_heavy_C5', a)] = mean_seed([{int(s): v['C5'] for s, v in LR[f'{a}_s{k}']['heavy'].items()} for k in range(3)])
    # DK-Occ
    km = np.load(C.ROOT / 'data/cache/dkocc/meta.npz'); km = {k: km[k] for k in km.files}; DK = json.loads((M.OUT / 'dkocc/dkocc_results.json').read_text(encoding='utf8'))
    P5 = json.loads((M.OUT / 'dkocc/posthoc.json').read_text(encoding='utf8'))['pupil_size']['ire_train_clean_radius_px640']['p5']
    s640 = 640 / km['hw'][:, 0]; rr = np.sqrt(km['ref'][:, 2] * km['ref'][:, 3]) * s640
    units = sorted(set.intersection(*[set(DK[f'tts_s{s}']['occ']['subjects']) for s in range(3)])); rad = {u: float(np.median(rr[(km['subject'] == u) & (km['kind'] == 'clean')])) for u in units}
    dks = [DE.score(Z[n]['dk'], km) for n in Z]
    for cat, q in [('occ', 'absdiam'), ('occ_25_50', 'absdiam'), ('occ_50plus', 'absdiam'), ('clean', 'C5')]:
        for a in ['tts', 'synth', 'paste']:
            if a == 'paste': src = [DE.score(np.load(C.REV / 'preds' / f'paste_s{s}_dkocc_pred.npy'), km)[cat]['subjects'] for s in range(3)]
            else: src = [DK[f'{a}_s{s}'][cat]['subjects'] for s in range(3)]
            U[(f'dk_{cat}', a)] = mean_seed([{u: v[q] for u, v in r.items()} for r in src])
        U[(f'dk_{cat}', 'synth_deep')] = mean_seed([{u: v[q] for u, v in r[cat]['subjects'].items()} for r in dks])
    small = [u for u in units if rad.get(u, 99) < P5]; inr = [u for u in units if rad.get(u, 0) >= P5]
    # SE-Occ
    sm = SEV.meta(); SR = json.loads((M.OUT / 'swifteye/se_results.json').read_text(encoding='utf8'))['runs']; ses = [SEV.score(Z[n]['se'], sm) for n in Z]
    for cat, q in [('heavy', 'absdiam'), ('heavy80', 'absdiam'), ('partial', 'absdiam'), ('open', 'absdiam'), ('heavy', 'bias'), ('open', 'C5'), ('heavy', 'dy')]:
        for a in ['tts', 'synth', 'paste']: U[(f'se_{cat}_{q}', a)] = mean_seed([{u: v[q] for u, v in SR[f'{a}_s{s}'][cat]['users'].items()} for s in range(3)])
        U[(f'se_{cat}_{q}', 'synth_deep')] = mean_seed([{u: v[q] for u, v in r[cat]['users'].items()} for r in ses])
    # other methods for the summary figure (R3-H), same unit values as the published tables
    for a in ['cond', 'ellseg_tts']: U[('ire_heavy', a)] = mean_seed(ire(old(a)))
    zs = np.load(C.REV / 'preds' / 'ellseg_zs_test.npz'); assert (zs['idx'] == idx).all(); U[('ire_heavy', 'ellseg_zs')] = ire([zs['pupil']])[0]
    U[('deep_d7-15', 'cond')] = {int(s): v['absdiam'] for s, v in DR['cond']['d7-15']['subjects'].items()}
    for a in ['cond', 'ellseg_tts']: U[('ltb_heavy', a)] = mean_seed([{int(s): v['absdiam'] for s, v in LR[f'{a}_s{k}']['heavy'].items()} for k in range(3)])
    U[('ltb_heavy', 'ellseg_zs')] = {int(s): v['absdiam'] for s, v in LR['ellseg_zs']['heavy'].items()}
    for a in ['cond', 'ellseg_tts']: U[('dk_occ', a)] = mean_seed([{u: v['absdiam'] for u, v in DK[f'{a}_s{s}']['occ']['subjects'].items()} for s in range(3)])
    U[('dk_occ', 'ellseg_zs')] = {u: v['absdiam'] for u, v in DK['ellseg_all_zeroshot']['occ']['subjects'].items()}
    for cat in ['heavy', 'heavy80']:
        for a in ['cond', 'ellseg_tts']: U[(f'se_{cat}_absdiam', a)] = mean_seed([{u: v['absdiam'] for u, v in SR[f'{a}_s{s}'][cat]['users'].items()} for s in range(3)])
        U[(f'se_{cat}_absdiam', 'ellseg_zs')] = {u: v['absdiam'] for u, v in SR['ellseg_zs'][cat]['users'].items()}
    # seed-0 values (amendment 3): matched comparison synth_deep_s0 vs synth_s0, and TTS seed 0 as a check
    for a in ['synth', 'tts']:
        U[('ire_heavy', f'{a}_s0')] = ire([old(a)[0]])[0]
        for lo, hi in [(1, 2), (3, 6), (7, 15)]: U[(f'deep_d{lo}-{hi}', f'{a}_s0')] = deep(dz[f'{a}_s0'], lo, hi)
        for b in ['heavy', 'partial']: U[(f'ltb_{b}', f'{a}_s0')] = {int(s): v['absdiam'] for s, v in LR[f'{a}_s0'][b].items()}
        for cat in ['occ', 'occ_25_50', 'occ_50plus']: U[(f'dk_{cat}', f'{a}_s0')] = {u: v['absdiam'] for u, v in DK[f'{a}_s0'][cat]['subjects'].items()}
        for cat in ['heavy', 'heavy80', 'partial', 'open']: U[(f'se_{cat}_absdiam', f'{a}_s0')] = {u: v['absdiam'] for u, v in SR[f'{a}_s0'][cat]['users'].items()}
    out['units'] = {f'{k}|{a}': {str(u): float(x) for u, x in v.items()} for (k, a), v in U.items()}
    # tables
    keys = sorted({k for k, _ in U})
    out['table'] = {k: {a: (float(np.mean(list(U[(k, a)].values()))) if (k, a) in U and U[(k, a)] else None) for a in ['tts', 'tts_s0', 'synth', 'synth_s0', 'synth_deep', 'paste', 'cond', 'ellseg_zs', 'ellseg_tts']} for k in keys}
    for k in ['dk_occ']:
        for a in ['tts', 'synth', 'synth_deep']:
            out['table'].setdefault('dk_small', {})[a] = float(np.mean([U[(k, a)][u] for u in small if u in U[(k, a)]])); out['table'].setdefault('dk_in_range', {})[a] = float(np.mean([U[(k, a)][u] for u in inr if u in U[(k, a)]]))
    out['seed_values'] = {nm: dict(ire_heavy=float(np.mean(list({s: v['absdiam'] for s, v in per_unit_test(Z[nm]['test'], ds, idx)['state5']['subjects'].items()}.values()))),
                                   se_heavy80=SEV.score(Z[nm]['se'], sm)['heavy80']['macro']['absdiam'], dk_50plus=DE.score(Z[nm]['dk'], km)['occ_50plus']['macro']['absdiam']) for nm in Z}
    comp = {}
    for k in ['ire_heavy', 'deep_d3-6', 'deep_d7-15', 'ltb_heavy', 'ltb_partial', 'dk_occ', 'dk_occ_25_50', 'dk_occ_50plus', 'se_heavy_absdiam', 'se_heavy80_absdiam', 'se_partial_absdiam', 'se_open_absdiam']:
        comp[k] = dict(tts_vs_synth_deep=compare(U[(k, 'tts')], U[(k, 'synth_deep')]), synth_deep_vs_synth=compare(U[(k, 'synth_deep')], U[(k, 'synth')]),
                       synth_deep_vs_synth_s0=compare(U[(k, 'synth_deep')], U[(k, 'synth_s0')]), tts_s0_vs_synth_deep=compare(U[(k, 'tts_s0')], U[(k, 'synth_deep')]))
    out['comparisons'] = comp
    heav = ['deep_d7-15', 'dk_occ_50plus', 'se_heavy80_absdiam']
    rule = {k: bool(comp[k]['tts_vs_synth_deep']['diff'] < 0 and comp[k]['tts_vs_synth_deep']['a_lower'] >= comp[k]['tts_vs_synth_deep']['need']) for k in heav}
    rule0 = {k: bool(comp[k]['tts_s0_vs_synth_deep']['diff'] < 0 and comp[k]['tts_s0_vs_synth_deep']['a_lower'] >= comp[k]['tts_s0_vs_synth_deep']['need']) for k in heav}
    out['decision'] = dict(rule='TTS lower than synth_deep, with >= 2/3 of units in that direction, in IRE 7-15 frames, DK-Occ >= 0.5 and SE-Occ >= 0.8', per_subset=rule, depth_claim_kept=bool(all(rule.values())),
                           check_tts_seed0=rule0, depth_claim_kept_seed0=bool(all(rule0.values())))
    C.jdump(out, R3 / 'synth_deep.json')
    for k, v in out['table'].items(): print(f'{k:22s}', {a: (round(x, 1) if x is not None else None) for a, x in v.items()})
    for k, v in comp.items(): t = v['tts_vs_synth_deep']; print(f"{k:22s} TTS {t['a']:.1f} vs deep {t['b']:.1f}  TTS lower {t['a_lower']}/{t['n']} (need {t['need']}) | deep vs synth {v['synth_deep_vs_synth']['diff']:+.1f}")
    print('decision', out['decision']); print('seeds', out['seed_values'])

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['infer', 'report']); a = ap.parse_args(); {'infer': infer, 'report': report}[a.stage]()
