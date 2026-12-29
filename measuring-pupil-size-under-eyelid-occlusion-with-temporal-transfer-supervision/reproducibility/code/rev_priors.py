"""R3: size-prior baselines on real TEST heavily occluded frames (near-occlusion reference), vs TTS. Diameter only.
Pre-registered as P1 in revision_prereg.json. Writes revision_20261107/priors_test.json."""
import sys, math, json
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2, rev_common as C
from rev_ltb import kasa

def arc_fit(L):
    P = L[0:12]; up, _ = M2.chains(P); yl = M2.interp_chain(P, up, L[20:28, 0]); keep = L[20:28, 1] > yl + 2
    return kasa(L[20:28][keep].astype(np.float64)) if keep.sum() >= 3 else np.full(5, np.nan, np.float32)

def main():
    ds = C.dataset('test'); idx = np.load(M.OUT / 'test/tts_s0_pred.npz')['idx']; R = C.reference(ds, idx); cat = ds.cat[idx]; sub = ds.m['subject'][idx]
    mk = (cat == 3) & np.isfinite(R).all(1); dref = C.diam(R)
    tr = C.dataset('train'); ci = np.where((tr.cat == 0) & np.isfinite(tr.m['landmarks']).all((1, 2)))[0][::5]
    dp = np.array([C.diam(C.label_param(tr.m['landmarks'][j])) for j in ci]); di = np.array([C.diam(M.to_param(M.fit5(tr.m['landmarks'][j][12:20]))) for j in ci])
    const = float(np.nanmedian(dp)); k = float(np.nanmedian(dp / di))
    subj = {int(s): float(np.nanmedian(C.diam(C.full_labels(int(s))['pupil'][C.full_labels(int(s))['clean']]))) for s in C.TEST}
    est = {'prior_constant': np.full(len(idx), const), 'prior_subject_median': np.array([subj[int(s)] for s in sub])}
    il = np.full(len(idx), np.nan); af = np.full(len(idx), np.nan)
    for n, j in enumerate(idx):
        if not mk[n]: continue
        L = ds.m['landmarks'][j].astype(np.float64)
        try: il[n] = k * C.diam(M.to_param(M.fit5(L[12:20])))
        except cv2.error: pass
        p = arc_fit(L); af[n] = C.diam(p) if np.isfinite(p).all() else np.nan
    est['prior_iris_ratio_label'] = il; est['arc_fit_circle'] = af
    for s in range(3): est[f'prior_iris_ratio_net_s{s}'] = k * C.diam(np.load(M.OUT / f'test/tts_s{s}_pred.npz')['iris'])
    for s in range(3): est[f'tts_s{s}'] = C.diam(np.load(M.OUT / f'test/tts_s{s}_pred.npz')['pupil'])
    def per_subject(d):
        e = d / dref - 1; out = {}
        for s in np.unique(sub[mk]):
            m = mk & (sub == s) & np.isfinite(e); out[int(s)] = dict(n=int(m.sum()), absdiam=float(np.median(np.abs(e[m])) * 100), bias=float(np.median(e[m]) * 100), coverage=float(m.sum() / (mk & (sub == s)).sum() * 100))
        return out
    per = {k_: per_subject(v) for k_, v in est.items()}
    tts = {s: float(np.mean([per[f'tts_s{i}'][s]['absdiam'] for i in range(3)])) for s in per['tts_s0']}
    irn = {s: float(np.mean([per[f'prior_iris_ratio_net_s{i}'][s]['absdiam'] for i in range(3)])) for s in per['tts_s0']}
    out = dict(constant_px=const, iris_ratio_k=k, subject_median_px=subj, per_subject=per, tts_seed_mean=tts, iris_ratio_net_seed_mean=irn,
               macro={k_: float(np.mean([v[s]['absdiam'] for s in v])) for k_, v in per.items()}, macro_bias={k_: float(np.mean([v[s]['bias'] for s in v])) for k_, v in per.items()})
    H = {}
    for b in ['prior_constant', 'prior_subject_median', 'arc_fit_circle']:
        d = [tts[s] - per[b][s]['absdiam'] for s in sorted(tts)]; st = C.paired_inference(d, 'less'); st['pass_'] = bool(np.mean(d) < 0 and st['n_favour'] >= 4); H[b] = st
    adj = C.holm([H[b]['wilcoxon_p'] for b in H])
    for b, p in zip(H, adj): H[b]['wilcoxon_p_holm'] = p
    out['P1'] = H; C.jdump(out, C.REV / 'priors_test.json')
    print('const', round(const, 1), 'k', round(k, 3)); print({k_: (round(v, 1), round(out['macro_bias'][k_], 1)) for k_, v in out['macro'].items()})
    print('tts mean', round(np.mean(list(tts.values())), 2), 'iris net', round(np.mean(list(irn.values())), 2))
    print({b: (v['pass_'], round(v['mean'], 2), v['n_favour'], round(v['wilcoxon_p_holm'], 4)) for b, v in H.items()})

if __name__ == '__main__':
    main()
