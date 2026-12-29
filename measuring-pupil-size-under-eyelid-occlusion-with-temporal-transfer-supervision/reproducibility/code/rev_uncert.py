"""C9: predicted uncertainty vs simple occlusion ranking, per-subject risk-coverage, and whether rejection changes the distribution
of missing data across task conditions. TEST, saved predictions only. Writes revision_20261107/uncert_rev.json."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C

COV = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]

def curve(score, ce, de, sub, mk):
    """retain frames with the LOWEST score within each subject; subject-macro C5 and median |diam| per coverage."""
    out = {}
    for c in COV:
        c5, dd = [], []
        for s in np.unique(sub[mk]):
            f = np.where(mk & (sub == s))[0]; k = max(5, int(round(c * len(f)))); keep = f[np.argsort(score[f], kind='stable')[:k]]
            c5.append(np.mean(ce[keep] <= 5) * 100); dd.append(np.median(np.abs(de[keep])) * 100)
        out[str(c)] = dict(C5=float(np.mean(c5)), absdiam=float(np.mean(dd)))
    return out

def main():
    ds = C.dataset('test'); idx = np.load(M.OUT / 'test/tts_s0_pred.npz')['idx']; R = C.reference(ds, idx); cat = ds.cat[idx]; sub = ds.m['subject'][idx]
    mk = np.isin(cat, [2, 3]) & np.isfinite(R).all(1); margin = ds.m['margin'][idx].astype(float)
    rng = np.random.default_rng(C.RNG_SEED); out = dict(n=int(mk.sum()), rankings={}, per_subject={}, task_rejection={})
    task = {s: pd.read_csv(C.LAB / f'tasks_sub{s}.csv')['Var1'].astype(str).values for s in C.TEST}
    for seed in range(3):
        z = np.load(M.OUT / f'test/tts_s{seed}_pred.npz'); ce, de, _ = C.frame_errors(z['pupil'], R)
        ranks = {'pred_size_unc': z['unc'][:, 1], 'pred_centre_unc': z['unc'][:, 0], 'label_margin_occlusion': -margin, 'oracle_size_error': np.abs(de), 'random': rng.random(len(idx))}
        for nm, sc in ranks.items(): out['rankings'].setdefault(nm, []).append(curve(sc, ce, de, sub, mk))
        for s in np.unique(sub[mk]):
            m1 = mk & (sub == s); out['per_subject'].setdefault(int(s), {}).setdefault('pred_size_unc', []).append(curve(z['unc'][:, 1], ce, de, sub, m1))
            out['per_subject'][int(s)].setdefault('label_margin_occlusion', []).append(curve(-margin, ce, de, sub, m1))
        # rejection of the 20% most uncertain occluded frames per subject, by task block
        rej = np.zeros(len(idx), bool)
        for s in np.unique(sub[mk]):
            f = np.where(mk & (sub == s))[0]; k = int(round(0.2 * len(f))); rej[f[np.argsort(-z['unc'][f, 1], kind='stable')[:k]]] = True
        blocks = np.array([task[int(s)][int(r)] if int(r) < len(task[int(s)]) else 'NA' for s, r in zip(sub, ds.m['row'][idx])])
        cond = np.where(np.isin(blocks, ['cogL', 'cogH', 'perL', 'perH', 'phyL', 'phyH', 'comL', 'comH']), blocks, 'other')
        tab = pd.crosstab(cond[mk], rej[mk]); chi = stats.chi2_contingency(tab.values)
        out['task_rejection'][f's{seed}'] = dict(rejected_pct_by_condition={c: float(tab.loc[c, True] / tab.loc[c].sum() * 100) if True in tab.columns else 0.0 for c in tab.index},
                                                n_by_condition={c: int(tab.loc[c].sum()) for c in tab.index}, chi2=float(chi[0]), p=float(chi[1]), dof=int(chi[2]))
    # seed means
    summ = {nm: {c: {q: float(np.mean([r[c][q] for r in v])) for q in ['C5', 'absdiam']} for c in map(str, COV)} for nm, v in out['rankings'].items()}
    out['summary'] = summ
    out['per_subject_summary'] = {s: {nm: {c: {q: float(np.mean([r[c][q] for r in v[nm]])) for q in ['C5', 'absdiam']} for c in ['1.0', '0.8', '0.5']} for nm in v} for s, v in out['per_subject'].items()}
    del out['per_subject']
    C.jdump(out, C.REV / 'uncert_rev.json')
    for nm, v in summ.items(): print(f'{nm:24s}', {c: (round(v[c]['C5'], 1), round(v[c]['absdiam'], 2)) for c in ['1.0', '0.8', '0.5', '0.3']})
    for s, v in out['task_rejection'].items(): print(s, 'chi2 p', round(v['p'], 4), {c: round(x, 1) for c, x in v['rejected_pct_by_condition'].items()})
    for s, v in out['per_subject_summary'].items(): print(s, {nm: (round(x['0.8']['absdiam'], 2), round(x['0.5']['absdiam'], 2)) for nm, x in v.items()})

if __name__ == '__main__':
    main()
