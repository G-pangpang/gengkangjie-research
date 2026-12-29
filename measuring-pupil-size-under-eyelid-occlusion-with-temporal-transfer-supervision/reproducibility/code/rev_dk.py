"""C6/C7: DK-Occ unit identity audit, K rules without pilot-person units, and small-pupil confound analyses (group, coupling,
absolute error, size-matched comparison). From saved per-unit results and per-frame predictions only. Writes revision_20261107/dk_rev.json."""
import sys, json, math
from pathlib import Path
import numpy as np
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_common as C

O = C.OUT / 'dkocc'; PILOT_PERSONS = ['DikablisSA_10', 'dikablisR_1']; ARMS = ['modal', 'cond', 'cond_clean', 'tts', 'synth', 'ellseg_clean', 'ellseg_tts']

def main():
    R = json.loads((O / 'dkocc_results.json').read_text(encoding='utf8'))
    units = sorted(set.intersection(*[set(R[f'tts_s{s}']['occ']['subjects']) for s in range(3)]))
    def sm(arm, cat='occ', key='absdiam'):
        ks = [arm] if arm in R else [f'{arm}_s{s}' for s in range(3)]
        return {u: float(np.mean([R[k][cat]['subjects'][u][key] for k in ks])) for u in units if all(u in R[k][cat]['subjects'] for k in ks)}
    def rule(a, b, us):
        A, B = sm(a), sm(b); us = [u for u in us if u in A and u in B]; low = sum(A[u] < B[u] for u in us); need = math.ceil(2 * len(us) / 3)
        seeds = None
        if b in R or a in R: seeds = None
        else:
            seeds = sum(np.mean([R[f'{a}_s{s}']['occ']['subjects'][u]['absdiam'] for u in us]) < np.mean([R[f'{b}_s{s}']['occ']['subjects'][u]['absdiam'] for u in us]) for s in range(3))
        ma, mb = float(np.mean([A[u] for u in us])), float(np.mean([B[u] for u in us]))
        ok = ma < mb and low >= need and (seeds is None or seeds >= 2)
        d = np.array([A[u] - B[u] for u in us]); w = stats.wilcoxon(d, alternative='less')
        return dict(n=len(us), a=ma, b=mb, units_lower=f'{low}/{len(us)}', need=need, seeds_lower=seeds, pass_=bool(ok), wilcoxon_p=float(w.pvalue),
                    mean_diff=float(d.mean()), ci_t=(d.mean() + np.array([-1, 1]) * stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))).tolist())
    out = {}
    z = np.load(C.ROOT / 'data/cache/dkocc/meta.npz'); m = {k: z[k] for k in z.files}
    recs = {u: sorted(set(m['rec'][m['subject'] == u])) for u in units}
    out['identity'] = dict(unit_definition='recording group x subject index (e.g. DikablisSA_10 = group SA, subject 10); identities across groups are not documented by TEyeD',
                           n_units=len(units), groups={g: sum(u.split('_')[0].endswith(g) for u in units) for g in ['SA', 'SS', 'T', 'R']},
                           recordings_per_unit_median=float(np.median([len(v) for v in recs.values()])),
                           pilot_recordings_excluded=['DikablisSA_10_1', 'dikablisR_1_1'],
                           pilot_person_units_in_test=[u for u in PILOT_PERSONS if u in units], their_recordings={u: recs.get(u) for u in PILOT_PERSONS if u in units})
    pairs = {'K1': ('tts', 'cond'), 'K2': ('tts', 'modal'), 'K3': ('tts', 'synth'), 'K4': ('tts', 'ellseg_all_zeroshot'), 'K5': ('ellseg_tts', 'ellseg_clean')}
    keep = [u for u in units if u not in PILOT_PERSONS]
    out['K_all_units'] = {k: rule(a, b, units) for k, (a, b) in pairs.items()}
    out['K_without_pilot_persons'] = {k: rule(a, b, keep) for k, (a, b) in pairs.items()}
    # size measures
    s640 = 640 / m['hw'][:, 0]; rad = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * s640
    occ = m['kind'] == 'occ'; cl = m['kind'] == 'clean'
    size, size_dec = {}, {}
    for u in units:
        mu = m['subject'] == u; size[u] = float(np.median(rad[mu & cl]))
        refs = set(zip(m['rec'][mu & occ], (m['frame'] + m['gap'])[mu & occ]))
        dec = [k for k in np.where(mu & cl)[0] if (m['rec'][k], m['frame'][k]) not in refs]
        size_dec[u] = float(np.median(rad[dec])) if len(dec) >= 10 else float('nan')
    tts_b = sm('tts', key='bias'); grp = {u: u.split('_')[0].replace('Dikablis', '').replace('dikablis', '') for u in units}
    def spear(us, sz):
        us = [u for u in us if np.isfinite(sz[u])]; r = stats.spearmanr([sz[u] for u in us], [tts_b[u] for u in us]); return dict(n=len(us), rho=float(r.correlation), p=float(r.pvalue))
    out['spearman_size_vs_tts_signed_error'] = dict(all_original=spear(units, size), all_decoupled_size=spear(units, size_dec),
        within_SA=spear([u for u in units if grp[u] == 'SA'], size_dec), within_T=spear([u for u in units if grp[u] == 'T'], size_dec),
        within_SS=spear([u for u in units if grp[u] == 'SS'], size_dec))
    # regression: signed error ~ size + group (units), decoupled size
    us = [u for u in units if np.isfinite(size_dec[u])]; X = np.column_stack([np.ones(len(us)), [size_dec[u] for u in us], [grp[u] == 'SA' for u in us], [grp[u] == 'SS' for u in us]]).astype(float)
    y = np.array([tts_b[u] for u in us]); beta, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ beta; s2 = res @ res / (len(y) - X.shape[1])
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))); out['ols_signed_error_on_size_and_group'] = dict(terms=['intercept', 'size_px', 'group_SA', 'group_SS'], beta=beta.tolist(), se=se.tolist(), n=len(us))
    # size-matched comparison SA vs T (nearest T unit in decoupled size, without replacement, |diff| <= 2 px)
    sa = sorted([u for u in us if grp[u] == 'SA'], key=lambda u: size_dec[u]); tt = [u for u in us if grp[u] == 'T']; used = set(); prs = []
    for u in sa:
        c = [v for v in tt if v not in used and abs(size_dec[v] - size_dec[u]) <= 3]
        if c: v = min(c, key=lambda v: abs(size_dec[v] - size_dec[u])); used.add(v); prs.append((u, v))
    if prs:
        d = np.array([tts_b[u] - tts_b[v] for u, v in prs]); out['size_matched_SA_minus_T'] = dict(n_pairs=len(prs), size_range=[min(size_dec[u] for u, _ in prs), max(size_dec[u] for u, _ in prs)],
            mean_signed_error_diff=float(d.mean()), wilcoxon_p_two_sided=float(stats.wilcoxon(d).pvalue), SA_mean=float(np.mean([tts_b[u] for u, _ in prs])), T_mean=float(np.mean([tts_b[v] for _, v in prs])))
    # absolute px error by size quartile (decoupled size), per arm, from per-frame predictions
    P = O / 'preds'; q = np.nanpercentile([size_dec[u] for u in units], [25, 50, 75]); quart = {u: int(np.searchsorted(q, size_dec[u])) if np.isfinite(size_dec[u]) else -1 for u in units}
    out['size_quartile_edges_px'] = q.tolist(); out['abs_px_error_by_quartile'] = {}
    for arm in ['tts', 'cond', 'synth', 'ellseg_all_zeroshot']:
        files = [P / f'{arm}.npy'] if (P / f'{arm}.npy').exists() else [P / f'{arm}_s{s}.npy' for s in range(3)]
        per_q = {k: [] for k in range(4)}; per_q_rel = {k: [] for k in range(4)}
        for u in units:
            if quart[u] < 0: continue
            mk = (m['subject'] == u) & occ; ref_d = 2 * rad[mk]
            vals = []; rel = []
            for f in files:
                pr = np.load(f)[mk]; d_hat = 2 * np.exp(pr[:, 2].astype(float))   # predictions are already in 640x480 coordinates
                vals.append(np.median(np.abs(d_hat - ref_d))); rel.append(np.median(d_hat / ref_d - 1) * 100)
            per_q[quart[u]].append(float(np.mean(vals))); per_q_rel[quart[u]].append(float(np.mean(rel)))
        out['abs_px_error_by_quartile'][arm] = {f'Q{k + 1}': dict(n_units=len(per_q[k]), abs_px_median_mean=float(np.mean(per_q[k])), signed_rel_mean=float(np.mean(per_q_rel[k]))) for k in range(4)}
    out['groups_by_quartile'] = {f'Q{k + 1}': {g: sum(1 for u in units if quart[u] == k and grp[u] == g) for g in ['SA', 'SS', 'T', 'R']} for k in range(4)}
    C.jdump(out, C.REV / 'dk_rev.json')
    print(json.dumps(out['identity'], indent=0)); print({k: (v['units_lower'], v['pass_'], round(v['wilcoxon_p'], 4)) for k, v in out['K_without_pilot_persons'].items()})
    print(json.dumps(out['spearman_size_vs_tts_signed_error'])); print(out['ols_signed_error_on_size_and_group']); print(out.get('size_matched_SA_minus_T')); print(out['groups_by_quartile'])
    for a, v in out['abs_px_error_by_quartile'].items(): print(a, {k: (x['n_units'], round(x['abs_px_median_mean'], 2), round(x['signed_rel_mean'], 1)) for k, x in v.items()})

if __name__ == '__main__':
    main()
