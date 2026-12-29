"""Direction One: one-shot DK-Occ evaluation (TEyeD-Dikablis, cross-device) of the frozen runs + EllSeg zero-shot, and K1-K7 decisions.
Requires research/.../dkocc/dkocc_hypotheses.json and final_freeze.json; refuses to overwrite dkocc_results.json.
Model input: cached 320x240 frames; outputs (640x480 frame) are scaled to Dikablis px by 384/640; center errors reported in 640-scale px.
"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2
C = M.ROOT / 'data/cache/dkocc'; OUT = M.OUT / 'dkocc'
ARMS = ['modal', 'cond', 'cond_clean', 'tts', 'tts_couple', 'tts_only', 'synth', 'tts_synth', 'ellseg_clean', 'ellseg_tts']

class DS(torch.utils.data.Dataset):
    def __init__(self): self.ims = np.load(C / 'images.npy', mmap_mode='r')
    def __len__(self): return len(self.ims)
    def __getitem__(self, i): return dict(x=torch.from_numpy(((np.array(self.ims[i]).astype(np.float32) / 255 - 0.45) / 0.25)[None]))

def score(P, m):
    s = 640 / m['hw'][:, 0]; cxy = P[:, :2] / s[:, None]; r = np.exp(P[:, 2]) / s
    ref = m['ref']; rr = np.sqrt(ref[:, 2] * ref[:, 3]); de = r / rr - 1; ce = np.linalg.norm(cxy - ref[:, :2], axis=1) * s
    out = {}
    for name, mk in [('occ', m['kind'] == 'occ'), ('occ_25_50', (m['kind'] == 'occ') & (m['occ'] < 0.5)), ('occ_50plus', (m['kind'] == 'occ') & (m['occ'] >= 0.5)), ('clean', m['kind'] == 'clean')]:
        per = {}
        for sj in np.unique(m['subject'][mk]):
            k = mk & (m['subject'] == sj)
            if k.sum() < 10: continue
            per[str(sj)] = dict(n=int(k.sum()), absdiam=float(np.median(np.abs(de[k])) * 100), bias=float(np.median(de[k]) * 100), C5=float(np.mean(ce[k] <= 5) * 100), C10=float(np.mean(ce[k] <= 10) * 100))
        if per: out[name] = dict(subjects=per, macro={q: float(np.mean([v[q] for v in per.values()])) for q in ['absdiam', 'bias', 'C5', 'C10']}, n=int(mk.sum()))
    return out

def run_all():
    F = json.loads((M.OUT / 'final_freeze.json').read_text(encoding='utf8')); assert (OUT / 'dkocc_hypotheses.json').exists()
    res_p = OUT / 'dkocc_results.json'; assert not res_p.exists(), 'DK-Occ already evaluated once'
    ds = DS(); mz = np.load(C / 'meta.npz'); m = {k: mz[k] for k in mz.files}; idx = np.arange(len(ds)); res = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), n=len(ds))
    lab = m['label']; s = 640 / m['hw'][:, 0]; Pl = np.stack([M.to_param(np.array([l[0] * si, l[1] * si, l[2] * si, l[3] * si, np.radians(l[4])])) for l, si in zip(lab, s)])
    res['teyed_label'] = score(Pl, m)
    # 2026-11-06: per-model checkpointing after two power losses (deterministic inference; metrics/decisions unchanged)
    part = OUT / 'partial'; part.mkdir(exist_ok=True)
    def cached(name, fn):
        p = part / f'{name}.json'
        if p.exists(): return json.loads(p.read_text(encoding='utf8'))
        r = fn(); p.write_text(json.dumps(r), encoding='utf8'); return r
    def zs():
        es = M2.EllSegNet().cuda(); r = score(M2.predict2(es, ds, idx, 'ellseg')['pupil'], m); del es; torch.cuda.empty_cache(); return r
    res['ellseg_all_zeroshot'] = cached('ellseg_all_zeroshot', zs)
    for name in F['runs']:
        def one(name=name):
            arm = json.loads((M.OUT / 'runs' / name / 'complete.json').read_text(encoding='utf8'))['arm']; kind = 'ellseg' if arm.startswith('ellseg') else 'unet'
            net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / name / 'best.pt', weights_only=True))
            r = score(M2.predict2(net, ds, idx, kind)['pupil'], m); del net; torch.cuda.empty_cache(); return r
        res[name] = cached(name, one); print(name, {k: round(v['macro']['absdiam'], 2) for k, v in res[name].items() if 'macro' in v}, flush=True)
    res_p.write_text(json.dumps(res, indent=1), encoding='utf8'); return res, m

def decide(res, m):
    def seedmean(a, cat='occ', q='absdiam'):
        rs = [res[f'{a}_s{s}'][cat] for s in range(3)]; subj = set.intersection(*[set(r['subjects']) for r in rs])
        return float(np.mean([r['macro'][q] for r in rs])), {t: float(np.mean([r['subjects'][t][q] for r in rs])) for t in subj}, [r['macro'][q] for r in rs]
    def lower(a, b):
        ma, sa, pa = seedmean(a); mb, sb, pb = seedmean(b); com = set(sa) & set(sb); nlow = sum(sa[t] < sb[t] for t in com)
        return dict(pass_=bool(ma < mb and sum(x < y for x, y in zip(pa, pb)) >= 2 and nlow >= int(np.ceil(2 * len(com) / 3))), a=ma, b=mb, per_seed=[x - y for x, y in zip(pa, pb)], subjects_lower=f'{nlow}/{len(com)}')
    K = dict(K1_tts_vs_cond=lower('tts', 'cond'), K2_tts_vs_modal=lower('tts', 'modal'), K3_tts_vs_synth=lower('tts', 'synth'), K5_ellseg_tts_vs_ellseg_clean=lower('ellseg_tts', 'ellseg_clean'))
    mt, st, _ = seedmean('tts'); z = res['ellseg_all_zeroshot']['occ']['subjects']; com = set(st) & set(z); nl = sum(st[t] < z[t]['absdiam'] for t in com)
    K['K4_tts_vs_ellseg_zeroshot'] = dict(pass_=bool(mt < res['ellseg_all_zeroshot']['occ']['macro']['absdiam'] and nl >= int(np.ceil(2 * len(com) / 3))), a=mt, b=res['ellseg_all_zeroshot']['occ']['macro']['absdiam'], subjects_lower=f'{nl}/{len(com)}')
    _, sb, _ = seedmean('tts', q='bias'); ref = m['ref']; rr = np.sqrt(ref[:, 2] * ref[:, 3]); radius = {t: float(np.median(rr[(m['subject'] == t) & (m['kind'] == 'clean')])) for t in sb if ((m['subject'] == t) & (m['kind'] == 'clean')).any()}
    ks = sorted(set(radius) & set(sb)); rho, p = spearmanr([radius[t] for t in ks], [sb[t] for t in ks])
    K['K6_small_pupil_failure'] = dict(pass_=bool(rho < 0 and p < 0.05), spearman=float(rho), p=float(p), n_subjects=len(ks))
    ct, _, _ = seedmean('tts', 'clean', 'C5'); cm, _, _ = seedmean('modal', 'clean', 'C5'); K['K7_clean_nonregression'] = dict(pass_=bool(ct >= cm - 1), tts=ct, modal=cm)
    table = {a: {cat: (float(np.mean([res[f'{a}_s{s}'][cat]['macro'][q] for s in range(3)])) if cat in res[f'{a}_s0'] else None) for cat, q in [('occ', 'absdiam'), ('occ_25_50', 'absdiam'), ('occ_50plus', 'absdiam'), ('clean', 'C5')]} for a in ARMS}
    for k in ['teyed_label', 'ellseg_all_zeroshot']: table[k] = {cat: (res[k][cat]['macro'][q] if cat in res[k] else None) for cat, q in [('occ', 'absdiam'), ('occ_25_50', 'absdiam'), ('occ_50plus', 'absdiam'), ('clean', 'C5')]}
    groups = sorted({str(t).rsplit('_', 1)[0] for t in st})
    by_group = {a: {g: float(np.mean([v for t, v in seedmean(a)[1].items() if t.rsplit('_', 1)[0] == g])) for g in groups} for a in ['tts', 'tts_only', 'cond', 'modal', 'synth', 'ellseg_tts', 'ellseg_clean']}
    by_group['ellseg_all_zeroshot'] = {g: float(np.mean([v['absdiam'] for t, v in z.items() if t.rsplit('_', 1)[0] == g])) for g in groups}
    rep = dict(hypotheses=K, table_occ_absdiam_and_clean_C5=table, occ_absdiam_by_group=by_group, n_frames={k: int((m['kind'] == k).sum()) for k in ['occ', 'clean']}, n_subjects=len(st))
    (OUT / 'dkocc_report.json').write_text(json.dumps(rep, indent=1, default=float), encoding='utf8'); print(json.dumps(rep, indent=1, default=float))

if __name__ == '__main__':
    res, m = run_all(); decide(res, m)
