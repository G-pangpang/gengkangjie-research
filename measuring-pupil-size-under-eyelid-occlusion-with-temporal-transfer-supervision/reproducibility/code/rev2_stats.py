"""R2-B to R2-F (revision2_plan.md), from labels, saved per-frame predictions and saved result files only (no inference).
  B  rejection by task type, subject as the unit (replaces the frame-level chi-square)       -> task_rejection.json
  C  registered tests: effect, CI, consistency, test type, raw and Holm p, criterion met      -> registered_tests.json, table7.md
  D  blink sample accounting per closed run                                                   -> blink_accounting.json
  E  agreement of task-level outcomes (Bland-Altman, within-cell correlation, load effects)  -> downstream_agreement.json
  F  DK-Occ worst-case identity clusters (same subject index across groups = one person)      -> dk_clusters.json"""
import sys, json, math, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C

R2 = C.OUT / 'revision2_20261108'; R2.mkdir(exist_ok=True)
CONDS = ['cogL', 'cogH', 'perL', 'perH', 'phyL', 'phyH', 'comL', 'comH']; TYPES = ['cog', 'per', 'phy', 'com']
def J(p): return json.loads(Path(p).read_text(encoding='utf8'))
def tci(d):
    d = np.asarray(d, float); n = len(d); m = d.mean(); h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n); return [float(m - h), float(m + h)]

# ------------------------------------------------------------------ B
def task_rejection():
    ds = C.dataset('test'); idx = np.load(M.OUT / 'test/tts_s0_pred.npz')['idx']; R = C.reference(ds, idx); cat = ds.cat[idx]; sub = ds.m['subject'][idx]
    mk = np.isin(cat, [2, 3]) & np.isfinite(R).all(1)
    task = {s: pd.read_csv(C.LAB / f'tasks_sub{s}.csv')['Var1'].astype(str).values for s in C.TEST}
    blocks = np.array([task[int(s)][int(r)] if int(r) < len(task[int(s)]) else 'NA' for s, r in zip(sub, ds.m['row'][idx])])
    tt = np.array([b[:3] if b in CONDS else 'other' for b in blocks]); share = np.full((3, len(C.TEST), 5), np.nan); nfr = {}
    for seed in range(3):
        z = np.load(M.OUT / f'test/tts_s{seed}_pred.npz'); rej = np.zeros(len(idx), bool)
        for s in C.TEST:
            f = np.where(mk & (sub == s))[0]; k = int(round(0.2 * len(f))); rej[f[np.argsort(-z['unc'][f, 1], kind='stable')[:k]]] = True
        for i, s in enumerate(C.TEST):
            for j, t in enumerate(TYPES + ['other']):
                f = mk & (sub == s) & (tt == t); nfr[(s, t)] = int(f.sum())
                if f.sum() >= 10: share[seed, i, j] = rej[f].mean() * 100
    S = share.mean(0); ok = np.isfinite(S[:, :4]).all(1); fr = stats.friedmanchisquare(*[S[ok, j] for j in range(4)])
    out = dict(unit='subject', rule='20% most uncertain occluded frames per subject rejected (predicted size uncertainty, TTS, each seed); share per task type, seed mean',
               per_subject={int(s): {t: (None if not np.isfinite(S[i, j]) else float(S[i, j])) for j, t in enumerate(TYPES + ['other'])} for i, s in enumerate(C.TEST)},
               frames={f'{s}_{t}': n for (s, t), n in nfr.items()},
               per_type={t: dict(mean=float(np.nanmean(S[:, j])), ci_t=tci(S[np.isfinite(S[:, j]), j]), n_subjects=int(np.isfinite(S[:, j]).sum())) for j, t in enumerate(TYPES)},
               friedman=dict(n_subjects=int(ok.sum()), chi2=float(fr.statistic), p=float(fr.pvalue)),
               lowest_type_count={t: int(sum(np.nanargmin(S[i, :4]) == j for i in range(len(C.TEST)) if ok[i])) for j, t in enumerate(TYPES)},
               highest_type_count={t: int(sum(np.nanargmax(S[i, :4]) == j for i in range(len(C.TEST)) if ok[i])) for j, t in enumerate(TYPES)})
    C.jdump(out, R2 / 'task_rejection.json'); print('B', json.dumps({k: out[k] for k in ['per_type', 'friedman', 'lowest_type_count', 'highest_type_count']}))

# ------------------------------------------------------------------ D
def blink_accounting():
    E = np.load(C.ROOT / 'data/cache/amodal_blink/test_episodes.npy'); B = J(C.OUT / 'blink/test_results.json'); out = dict(per_subject={})
    for s in C.TEST:
        st = C.full_labels(s)['state'].astype(int); closed = (st >= 1) & (st <= 4); n = len(st); pos = np.arange(n); ci = np.where(closed)[0]
        j = np.clip(np.searchsorted(ci, pos), 1, len(ci) - 1); dist = np.minimum(np.abs(pos - ci[j - 1]), np.abs(ci[j] - pos))
        runs = int((closed & ~np.r_[False, closed[:-1]]).sum()); kept = (~closed) & (dist >= 2) & (dist <= 6)
        out['per_subject'][s] = dict(rows=n, nonclosed=int((~closed).sum()), closed_runs=runs, qualifying_episodes=int((E[:, 0] == s).sum()), rows_kept=int(kept.sum()),
                                     pct_of_nonclosed=float(kept.sum() / (~closed).sum() * 100), ms_per_closed_run=float(kept.sum() / runs * 1000 / 60),
                                     ms_per_qualifying_episode_old=float(kept.sum() / max(1, (E[:, 0] == s).sum()) * 1000 / 60))
    P = out['per_subject']; agg = lambda k: float(np.mean([v[k] for v in P.values()]))
    out['summary'] = dict(pct_of_nonclosed=agg('pct_of_nonclosed'), ms_per_closed_run=agg('ms_per_closed_run'), ms_per_qualifying_episode_old=agg('ms_per_qualifying_episode_old'),
                          closed_runs=int(sum(v['closed_runs'] for v in P.values())), qualifying_episodes=int(sum(v['qualifying_episodes'] for v in P.values())),
                          max_ms_per_closed_run=10 * 1000 / 60, inside_episodes_registered=dict(pct=B['recovered']['fixed100ms_vs_tts']['mean_pct'], ms_per_episode=B['recovered']['fixed100ms_vs_tts']['ms_per_episode_mean']),
                          rule='each non-closed row counted once, by its distance to the nearest closed row; kept by 17 ms padding but removed by 100 ms padding: 2 <= d <= 6')
    C.jdump(out, R2 / 'blink_accounting.json'); print('D', json.dumps(out['summary']))

def blink_d13():
    """Per-subject pooled d = 1-3 median |error| (registered D2 statistic), recomputed from the saved blink predictions."""
    BC = C.ROOT / 'data/cache/amodal_blink'; PD = C.OUT / 'blink/test/preds'; mz = np.load(BC / 'test_meta.npz'); m = {k: mz[k] for k in mz.files}
    scored = (m['episode'] >= 0) & (m['d'] >= 1) & (m['d'] <= 3) & np.isin(m['state'], [0, 5]) & np.isfinite(m['ref_r'])
    lab = np.stack([M.to_param(l) if np.isfinite(l).all() else np.full(5, np.nan, np.float32) for l in m['label']])
    def per(X):
        e = np.abs(np.exp(X[:, 2]) / m['ref_r'] - 1) * 100; return {int(s): float(np.median(e[scored & (m['subject'] == s) & np.isfinite(e)])) for s in np.unique(m['subject'])}
    def arm(a):
        if a == 'label': return per(lab)
        fs = [PD / f'{a}.npy'] if (PD / f'{a}.npy').exists() else sorted(PD.glob(f'{a}_s*.npy')); R = [per(np.load(f)) for f in fs]
        return {s: float(np.mean([r[s] for r in R])) for s in R[0]}
    return {a: arm(a) for a in ['tts', 'pure', 'label']}

# ------------------------------------------------------------------ E
def downstream_agreement():
    D = C.REV / 'downstream'; E = pd.read_csv(D / 'episodes.csv'); res = J(D / 'downstream_results.json')
    E['TTS17'] = E[[f'TTS17_s{k}' for k in range(3)]].mean(1); E['TTS100'] = E[[f'TTS100_s{k}' for k in range(3)]].mean(1); out = {}
    for p in ['TTS17', 'TTS100', 'PURE100']:
        m = E[['subject', 'cond', 'LABEL', p]].dropna().copy(); d = m[p] - m['LABEL']; sd = float(d.std(ddof=1))
        g = m.groupby(['subject', 'cond']); rl = m['LABEL'] - g['LABEL'].transform('mean'); rp = m[p] - g[p].transform('mean'); multi = g['LABEL'].transform('size') >= 2
        sb = d.groupby(m['subject']).mean()
        ld = {t: {s: np.mean([res['load_effect'][f'{p}_s{k}' if p.startswith('TTS') else p][t][s] for k in (range(3) if p.startswith('TTS') else [0])]) - res['load_effect']['LABEL'][t][s]
                  for s in res['load_effect']['LABEL'][t]} for t in TYPES}
        out[p] = dict(n_blocks=int(len(m)), bias=float(d.mean()), sd=sd, loa=[float(d.mean() - 1.96 * sd), float(d.mean() + 1.96 * sd)], abs_diff_p95=float(np.percentile(np.abs(d), 95)),
                      per_subject_bias_range=[float(sb.min()), float(sb.max())], r_raw=float(np.corrcoef(m['LABEL'], m[p])[0, 1]),
                      r_within_cell=float(np.corrcoef(rl[multi], rp[multi])[0, 1]), n_within=int(multi.sum()), sd_within_label=float(rl[multi].std(ddof=1)),
                      load_effect_diff={t: dict(mean=float(np.mean(list(v.values()))), min=float(min(v.values())), max=float(max(v.values())), n=len(v)) for t, v in ld.items()})
    out['note'] = 'block response = block mean minus its first 0.5 s, % of subject median diameter; differences are pipeline minus LABEL; no equivalence margin was pre-specified'
    C.jdump(out, R2 / 'downstream_agreement.json'); print('E', json.dumps({p: {k: out[p][k] for k in ['bias', 'loa', 'r_raw', 'r_within_cell', 'n_within', 'per_subject_bias_range']} for p in ['TTS17', 'PURE100']}))

# ------------------------------------------------------------------ F (+ unit-level K/B3 for C)
def dk_tables():
    R = J(C.OUT / 'dkocc/dkocc_results.json'); P = J(C.OUT / 'dkocc/classical_results.json')['runs']['pure']['metrics']
    units = sorted(set.intersection(*[set(R[f'tts_s{s}']['occ']['subjects']) for s in range(3)]))
    units_c = sorted(set.intersection(*[set(R[f'tts_s{s}']['clean']['subjects']) for s in range(3)]))   # K7 was registered on all units with clean frames
    def sm(arm, cat='occ', key='absdiam'):
        if arm == 'pure': src = [P]
        else: src = [R[arm]] if arm in R else [R[f'{arm}_s{s}'] for s in range(3)]
        return {u: float(np.mean([x[cat]['subjects'][u][key] for x in src])) for u in (units if cat == 'occ' else units_c) if all(u in x[cat]['subjects'] for x in src)}
    clus = {u: re.search(r'_(\d+)$', u).group(1) for u in sorted(set(units) | set(units_c))}
    pairs = {'K1': ('tts', 'cond', 'occ', 'absdiam', 'less'), 'K2': ('tts', 'modal', 'occ', 'absdiam', 'less'), 'K3': ('tts', 'synth', 'occ', 'absdiam', 'less'),
             'K4': ('tts', 'ellseg_all_zeroshot', 'occ', 'absdiam', 'less'), 'K5': ('ellseg_tts', 'ellseg_clean', 'occ', 'absdiam', 'less'),
             'K7': ('tts', 'modal', 'clean', 'C5', 'greater'), 'B3': ('tts', 'pure', 'occ', 'absdiam', 'less')}
    unit, clu = {}, {}
    for k, (a, b, cat, key, alt) in pairs.items():
        A, Bv = sm(a, cat, key), sm(b, cat, key); us = [u for u in (units if cat == 'occ' else units_c) if u in A and u in Bv]; d = np.array([A[u] - Bv[u] for u in us])
        w = stats.wilcoxon(d, alternative=alt); fav = int((d < 0).sum() if alt == 'less' else (d > 0).sum())
        unit[k] = dict(n=len(us), a=float(np.mean([A[u] for u in us])), b=float(np.mean([Bv[u] for u in us])), mean_diff=float(d.mean()), ci_t=tci(d), n_favour=fav, wilcoxon_p=float(w.pvalue))
        cl = sorted(set(clus[u] for u in us)); dc = np.array([np.mean([A[u] - Bv[u] for u in us if clus[u] == c]) for c in cl]); wc = stats.wilcoxon(dc, alternative=alt)
        clu[k] = dict(n_clusters=len(cl), mean_diff=float(dc.mean()), ci_t=tci(dc), n_favour=int((dc < 0).sum() if alt == 'less' else (dc > 0).sum()), wilcoxon_p=float(wc.pvalue))
    hk = C.holm([unit[k]['wilcoxon_p'] for k in ['K1', 'K2', 'K3', 'K4', 'K5']])
    for k, h in zip(['K1', 'K2', 'K3', 'K4', 'K5'], hk): unit[k]['wilcoxon_p_holm'] = h
    hc = C.holm([clu[k]['wilcoxon_p'] for k in ['K1', 'K2', 'K3', 'K4', 'K5']])
    for k, h in zip(['K1', 'K2', 'K3', 'K4', 'K5'], hc): clu[k]['wilcoxon_p_holm'] = h
    # K6 with cluster bootstrap
    z = np.load(C.ROOT / 'data/cache/dkocc/meta.npz'); m = {k: z[k] for k in z.files}; rad = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * (640 / m['hw'][:, 0])
    size = {u: float(np.median(rad[(m['subject'] == u) & (m['kind'] == 'clean')])) for u in units}; bias = sm('tts', 'occ', 'bias')
    x = np.array([size[u] for u in units]); y = np.array([bias[u] for u in units]); r0 = stats.spearmanr(x, y)
    cl = sorted(set(clus[u] for u in units)); members = {c: [i for i, u in enumerate(units) if clus[u] == c] for c in cl}; rng = np.random.default_rng(C.RNG_SEED); bs = []
    for _ in range(2000):
        ii = np.concatenate([members[c] for c in rng.choice(cl, len(cl), replace=True)]); bs.append(stats.spearmanr(x[ii], y[ii]).correlation)
    k6 = dict(n_units=len(units), rho=float(r0.correlation), p=float(r0.pvalue), n_clusters=len(cl), cluster_bootstrap_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
              largest_cluster=int(max(len(v) for v in members.values())), clusters_with_more_than_one_unit=int(sum(len(v) > 1 for v in members.values())))
    out = dict(units=unit, clusters=clu, K6=k6, cluster_rule='units with the same subject index in different recording groups (SA, SS, T, R) merged into one cluster (worst case: same person)')
    C.jdump(out, R2 / 'dk_clusters.json'); print('F', json.dumps({k: (v['n_favour'], v['n_clusters'], round(v['mean_diff'], 2), [round(c, 2) for c in v['ci_t']], round(v['wilcoxon_p'], 4)) for k, v in clu.items()}), json.dumps(k6))
    return out

# ------------------------------------------------------------------ C
def registered_tests(dk, d13):
    S = J(C.REV / 'stats_main.json'); TR = J(C.OUT / 'test/test_report.json')['hypotheses']; DP = J(C.REV / 'deep_rev.json')['arms']
    L = J(C.REV / 'ltb/test_report.json')['hypotheses']; PR = J(C.REV / 'priors_test.json')['P1']; SC = J(C.REV / 'scale_test.json')['S1']
    DKR = J(C.REV / 'dk_rev.json')['K_all_units']; BL = J(C.OUT / 'blink/test_results.json'); rows = []
    def row(i, tm, data, comp, eff, ci, cons, test, p, ph, met, note=''): rows.append(dict(id=i, timing=tm, data=data, comparison=comp, effect=eff, ci=ci, consistency=cons, test=test, p=p, p_holm=ph, criterion_met=met, note=note))
    seeds = {'H1': TR['H1_tts_vs_cond']['seeds_pos'], 'H2': TR['H2_tts_vs_synth']['seeds_pos'], 'H4': TR['H4_ellseg_tts_vs_ellseg_clean']['seeds_pos']}
    for h, comp, pk in [('H1', 'TTS vs CondSeg-style (primary)', 'H1_tts_vs_cond'), ('H2', 'TTS vs synthetic occlusion', 'H2_tts_vs_synth'), ('H3', 'TTS vs EllSeg released', 'H3_tts_vs_ellseg_zeroshot'),
                         ('H4', 'EllSeg + TTS vs EllSeg clean', 'H4_ellseg_tts_vs_ellseg_clean')]:
        a = S['H'][h]['absdiam']; row(h, 'A', 'IRE test', comp, a['mean'], a['ci_t'], f"{a['n_favour']}/6 subjects" + (f", {seeds[h]}/3 seeds" if h in seeds else ''), 'Wilcoxon, one-sided, subjects',
                                     a['wilcoxon_p'], a['wilcoxon_p_holm'], TR[pk]['pass_'], 'diameter error, pp')
    deep = []
    def dsub(arm, b): return {int(s): v['absdiam'] for s, v in DP[arm][b]['subjects'].items()}
    for h, comp, a, b, alt in [('H5', 'coupling lowers deep error (secondary)', 'tts_couple', 'tts', 'less'), ('H6', 'TTS deep error below synthetic', 'tts', 'synth', 'less'),
                               ('H6', 'TTS deep error below EllSeg released', 'tts', 'ellseg_zs', 'less'), ('H7', 'removing L_vis lowers deep error', 'tts_only', 'tts', 'less')]:
        for bn in ['d3-6', 'd7-15']:
            A, Bv = dsub(a, bn), dsub(b, bn); ss = sorted(set(A) & set(Bv)); r = C.paired_inference([A[s] - Bv[s] for s in ss], alt); deep.append((h, comp, bn, r))
    hd = C.holm([r['wilcoxon_p'] for *_, r in deep])
    pass_deep = {'H5': TR['H5_deep_coupling']['pass_'], 'H6': TR['H6_deep_completion']['pass_'], 'H7': TR['H7_deep_vis_tradeoff']['pass_']}
    sl = {'H5': TR['H5_deep_coupling'], 'H7': TR['H7_deep_vis_tradeoff']}
    for (h, comp, bn, r), ph in zip(deep, hd):
        cons = f"{r['n_favour']}/{r['n']} subjects" + (f", {sl[h][bn]['seeds_lower']}/3 seeds" if h in sl else '')
        row(f'{h} ({bn[1:]})', 'A', 'IRE test, deep', comp, r['mean'], r['ci_t'], cons, 'Wilcoxon, one-sided, subjects', r['wilcoxon_p'], ph, pass_deep[h], f'diameter error, pp, {bn[1:]} frames')
    for k, comp, key in [('B1', 'TTS vs PuRe, diameter', 'tts_vs_pure_absdiam'), ('B2', 'TTS vs PuRe, C5', 'tts_vs_pure_C5')]:
        a = S['B'][key]; row(k, 'B', 'IRE test', comp, a['mean'], a['ci_t'], f"{a['n_favour']}/6 subjects", 'Wilcoxon, one-sided, subjects', a['wilcoxon_p'], a['wilcoxon_p_holm'], True, 'pp')
    row('D1', 'B', 'IRE test, blinks', 'padding: TTS below PuRe and labels', None, None, '1 vs > 10 and 2 frames', 'criterion only', None, None, True, 'required padding')
    dd = []
    for b in ['pure', 'label']:
        ss = sorted(d13['tts']); dd.append((b, C.paired_inference([d13['tts'][s] - d13[b][s] for s in ss], 'less')))
    hb = C.holm([r['wilcoxon_p'] for _, r in dd])
    for (b, r), ph in zip(dd, hb):
        row('D2', 'B', 'IRE test, blinks', f"error at d = 1-3, TTS vs {'PuRe' if b == 'pure' else 'labels'}", r['mean'], r['ci_t'], f"{r['n_favour']}/6 subjects", 'Wilcoxon, one-sided, subjects', r['wilcoxon_p'], ph, True, 'pp')
    U = dk['units']
    for k, comp in [('K1', 'TTS vs CondSeg-style (primary)'), ('K2', 'TTS vs label-trained'), ('K3', 'TTS vs synthetic occlusion'), ('K4', 'TTS vs EllSeg released'), ('K5', 'EllSeg + TTS vs EllSeg clean')]:
        u = U[k]; sd = DKR[k].get('seeds_lower')
        row(k, 'C', 'DK-Occ', comp, u['mean_diff'], u['ci_t'], f"{u['n_favour']}/{u['n']} units" + (f", {sd}/3 seeds" if sd is not None else ''), 'Wilcoxon, one-sided, units', u['wilcoxon_p'], u['wilcoxon_p_holm'], DKR[k]['pass_'], 'diameter error, pp')
    k6 = dk['K6']; row('K6', 'C', 'DK-Occ', 'TTS overestimates small pupils', k6['rho'], k6['cluster_bootstrap_ci'], f"{k6['n_units']} units", 'Spearman, units', k6['p'], None, True, 'rho (size vs signed error); CI: cluster bootstrap')
    u = U['K7']; row('K7', 'C', 'DK-Occ', 'clean C5 not below label-trained', u['mean_diff'], u['ci_t'], f"{u['n_favour']}/{u['n']} units", 'Wilcoxon, one-sided, units', u['wilcoxon_p'], None, True, 'clean C5, pp')
    u = U['B3']; row('B3', 'B', 'DK-Occ', 'TTS vs PuRe, diameter', u['mean_diff'], u['ci_t'], f"{u['n_favour']}/{u['n']} units", 'Wilcoxon, one-sided, units', u['wilcoxon_p'], None, True, 'pp')
    for k, comp in [('L1', 'TTS vs CondSeg-style'), ('L2', 'TTS vs perfect visible-region fit'), ('L4', 'TTS vs subject size prior'), ('L5', 'TTS vs synthetic occlusion')]:
        a = L[k]; sp = sum(x < 0 for x in a['per_seed']) if 'per_seed' in a else None
        row(k, 'R', 'composites', comp, a['mean'], a['ci_t'], f"{a['n_favour']}/6 subjects" + (f", {sp}/3 seeds" if sp is not None else ''), 'Wilcoxon, one-sided, subjects', a['wilcoxon_p'], a['wilcoxon_p_holm'], a['pass_'], 'diameter error, pp')
    row('L3', 'R', 'composites', 'TTS signed bias within +-5%', L['L3']['macro_bias'], None, '', 'criterion only', None, None, L['L3']['pass_'], 'signed bias, %')
    a = S['descriptive']['tts|paste']['absdiam']; ps = sum(x < 0 for x in a.get('per_seed_macro_diff', [])) if a.get('per_seed_macro_diff') else 3
    row('H2b', 'R', 'IRE test', 'TTS vs real-lid paste', a['mean'], a['ci_t'], f"{a['n_favour']}/6 subjects, {ps}/3 seeds", 'Wilcoxon, one-sided, subjects', a['wilcoxon_p'], None, True, 'diameter error, pp')
    for k, comp in [('prior_subject_median', 'TTS vs subject size prior'), ('prior_constant', 'TTS vs training-set size prior'), ('arc_fit_circle', 'TTS vs visible-arc circle fit')]:
        a = PR[k]; row('P1', 'R', 'IRE test', comp, a['mean'], a['ci_t'], f"{a['n_favour']}/6 subjects", 'Wilcoxon, one-sided, subjects', a['wilcoxon_p'], a['wilcoxon_p_holm'], a['pass_'], 'diameter error, pp')
    row('S1', 'R', 'IRE test, scaled', 'overestimate grows on occluded but not clean frames', None, None, 's = 0.65: +3.6 vs +2.6%; s = 0.5: +19.4 vs +33.4%', 'criterion only', None, None, SC['pass_'], 'signed bias, %')
    C.jdump(rows, R2 / 'registered_tests.json')
    f = lambda v, d=1: '–' if v is None else (f'{v:+.{d}f}' if isinstance(v, float) else str(v))
    def fp(p):
        if p is None: return '–'
        return f'{p:.0e}'.replace('e-0', '×10⁻').replace('e-', '×10⁻') if p < 0.001 else f'{p:.3f}'
    md = ['| ID | Timing | Data | Comparison | Effect (95% CI) | Direction | Test | p (raw / Holm) | Criterion met |', '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        eff = '–' if r['effect'] is None else (f"{r['effect']:+.2f}" if r['id'] == 'K6' else f"{r['effect']:+.1f}") + ('' if r['ci'] is None else (f" ({r['ci'][0]:+.2f}, {r['ci'][1]:+.2f})" if r['id'] == 'K6' else f" ({r['ci'][0]:+.1f}, {r['ci'][1]:+.1f})"))
        md.append(f"| {r['id']} | {r['timing']} | {r['data']} | {r['comparison']} | {eff} | {r['consistency']} | {r['test']} | {fp(r['p'])} / {fp(r['p_holm'])} | {'yes' if r['criterion_met'] else 'no'} |")
    (R2 / 'table7.md').write_text('\n'.join(md), encoding='utf8'); print('\n'.join(md))

if __name__ == '__main__':
    task_rejection(); blink_accounting(); downstream_agreement(); dk = dk_tables(); d13 = blink_d13()
    print('D2 macro check', {a: round(float(np.mean(list(v.values()))), 2) for a, v in d13.items()})
    registered_tests(dk, d13)
