"""Deep-occlusion analysis for the revision (TEST, frozen models; deterministic re-inference because the one-shot deep
evaluation stored only aggregates). Adds: subject-level values and 95% CIs per distance bin; a noise floor matched to the
real bracket structure (gap before / after) of every evaluated frame; major-axis variant. Writes revision_20261107/deep_rev.json."""
import sys, json, math
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2, amodal_eval_deep as D, rev_common as C

BINS = [(1, 2), (3, 6), (7, 15)]

def brackets(ds, sel):
    db = np.zeros(len(sel), int); da = np.zeros(len(sel), int)
    for k, j in enumerate(sel):
        s = int(ds.m['subject'][j]); F = C.full_labels(s); i = int(ds.m['row'][j]); cl = F['clean'] & np.isfinite(F['pupil'][:, 2])
        ci = np.where(cl)[0]; b = ci[ci < i]; a = ci[ci > i]; db[k] = i - b[-1]; da[k] = a[0] - i
    return db, da

def matched_floor(ds, sel, db, da, kind, near_blink, K=20, seed=C.RNG_SEED):
    """For every deep frame, K clean rows j of the same subject with clean rows at j-db and j+da; interpolate the radius.
    near_blink: j must lie within 60 rows of a non-clean row (lid activity nearby)."""
    r = np.random.default_rng(seed); err = np.full(len(sel), np.nan)
    cache = {}
    for k, j in enumerate(sel):
        if kind[k] != 3: continue
        s = int(ds.m['subject'][j])
        if s not in cache:
            F = C.full_labels(s); cl = F['clean'] & np.isfinite(F['pupil'][:, 2]); rr = np.exp(F['pupil'][:, 2].astype(float))
            nc = ~F['clean']; near = np.convolve(nc.astype(float), np.ones(121), 'same') > 0
            cache[s] = (cl, rr, near)
        cl, rr, near = cache[s]; n = len(cl); b, a = db[k], da[k]
        cand = np.where(cl[b:n - a] & cl[:n - a - b] & cl[a + b:])[0] + b      # j with clean j, j-b, j+a
        if near_blink: cand = cand[near[cand]]
        if len(cand) == 0: continue
        js = r.choice(cand, min(K, len(cand)), replace=False); w = b / (a + b)
        est = (1 - w) * rr[js - b] + w * rr[js + a]; err[k] = float(np.median(np.abs(est / rr[js] - 1)) * 100)
    return err

def main():
    ds = C.dataset('test'); sel, ref, dist, kind = D.build(ds); deep = (kind == 3) | (kind == 2)
    sel, ref, dist, kind = sel[deep], ref[deep], dist[deep], kind[deep]
    db, da = brackets(ds, sel); sub = ds.m['subject'][sel]
    out = dict(n=int(len(sel)), counts={f'state5_d{lo}-{hi}': int(((kind == 3) & (dist >= lo) & (dist <= hi)).sum()) for lo, hi in BINS})
    preds = {}; from rev_ltb import predict_net
    X = np.stack([ds._img(int(j)) for j in sel])           # images loaded once; same normalisation as M.Frames (eval mode)
    lab = np.stack([C.label_param(ds.m['landmarks'][j]) for j in sel]); preds['label'] = lab
    es = M2.EllSegNet().cuda(); preds['ellseg_zs'] = predict_net(es, X, 'ellseg')[0]; del es
    F = json.loads((M.OUT / 'final_freeze.json').read_text(encoding='utf8'))
    for name in F['runs']:
        run = M.OUT / 'runs' / name; arm = json.loads((run / 'complete.json').read_text(encoding='utf8'))['arm']; kd = 'ellseg' if arm.startswith('ellseg') else 'unet'
        net = (M2.EllSegNet() if kd == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda(); net.load_state_dict(torch.load(run / 'best.pt', weights_only=True))
        preds[name] = predict_net(net, X, kd)[0]; del net; torch.cuda.empty_cache(); print(name, flush=True)
    for extra in ['paste']:
        for s in range(3):
            run = M.OUT / 'runs' / f'{extra}_s{s}'
            if (run / 'complete.json').exists():
                net = M.Net(0).cuda(); net.load_state_dict(torch.load(run / 'best.pt', weights_only=True)); preds[f'{extra}_s{s}'] = predict_net(net, X, 'unet')[0]; del net
    np.savez_compressed(C.REV / 'preds' / 'deep_test_preds.npz', sel=sel, ref=ref, dist=dist, kind=kind, db=db, da=da, **preds)
    # reproduction check against deep_eval_test.json
    old = json.loads((M.OUT / 'deep_eval_test.json').read_text(encoding='utf8')); chk = {}
    for name in ['tts_s0', 'cond_s0', 'label']:
        e = np.abs(np.exp(preds[name][:, 2]) / ref - 1) * 100; k_old = 'label_modal' if name == 'label' else name
        for lo, hi in BINS:
            mk = (kind == 3) & (dist >= lo) & (dist <= hi); v = [np.median(e[mk & (sub == s)]) for s in np.unique(sub) if (mk & (sub == s)).sum() >= 5]
            chk[f'{name}_d{lo}-{hi}'] = float(np.mean(v)) - old[k_old][f'state5_d{lo}-{hi}']['absdiam_med_macro']
    out['reproduction_max_abs_diff'] = float(max(abs(v) for v in chk.values()))
    # per-arm subject values per bin (seed means) + 95% t-CI over subjects
    arms = sorted(set(k.rsplit('_s', 1)[0] for k in preds if '_s' in k)) + ['label', 'ellseg_zs']
    from scipy import stats
    res = {}
    for a in arms:
        ks = [k for k in preds if k == a or (k.rsplit('_s', 1)[0] == a and '_s' in k)]
        res[a] = {}
        for lo, hi in BINS:
            mk = (kind == 3) & (dist >= lo) & (dist <= hi); per = {}
            for s in np.unique(sub[mk]):
                m = mk & (sub == s)
                if m.sum() < 5: continue
                per[int(s)] = dict(absdiam=float(np.mean([np.median(np.abs(np.exp(preds[k][m, 2]) / ref[m] - 1)) * 100 for k in ks])),
                                   bias=float(np.mean([np.median(np.exp(preds[k][m, 2]) / ref[m] - 1) * 100 for k in ks])), n=int(m.sum()))
            v = np.array([x['absdiam'] for x in per.values()]); n = len(v)
            ci = (v.mean() + np.array([-1, 1]) * stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)).tolist() if n > 1 else [None, None]
            res[a][f'd{lo}-{hi}'] = dict(macro=float(v.mean()) if n else None, ci_t=ci, n_subjects=n, subjects=per)
    out['arms'] = res
    # noise floors: original symmetric spans (from deep_eval_test.json) and matched to the bracket structure
    out['floor_symmetric_span'] = {d: old['label_modal'][f'floor_clean_span{d}']['absdiam_med_macro'] for d in (2, 5, 10)}
    for nm, nb in [('matched_any_clean', False), ('matched_near_blink', True)]:
        e = matched_floor(ds, sel, db, da, kind, nb); out[nm] = {}
        for lo, hi in BINS:
            mk = (kind == 3) & (dist >= lo) & (dist <= hi) & np.isfinite(e)
            v = [np.median(e[mk & (sub == s)]) for s in np.unique(sub[mk]) if (mk & (sub == s)).sum() >= 5]
            out[nm][f'd{lo}-{hi}'] = dict(macro=float(np.mean(v)) if v else None, n=int(mk.sum()))
    span = db + da
    out['bracket_span_by_bin'] = {f'd{lo}-{hi}': dict(median=float(np.median(span[(kind == 3) & (dist >= lo) & (dist <= hi)])), q90=float(np.percentile(span[(kind == 3) & (dist >= lo) & (dist <= hi)], 90))) for lo, hi in BINS}
    C.jdump(out, C.REV / 'deep_rev.json')
    print('repro', out['reproduction_max_abs_diff']); print('floors', out['floor_symmetric_span'], out['matched_any_clean'], out['matched_near_blink'])
    for a in ['tts', 'cond', 'synth', 'label', 'ellseg_zs']: print(a, {b: (round(v['macro'], 1), [round(x, 1) for x in v['ci_t']]) for b, v in res[a].items()})

if __name__ == '__main__':
    main()
