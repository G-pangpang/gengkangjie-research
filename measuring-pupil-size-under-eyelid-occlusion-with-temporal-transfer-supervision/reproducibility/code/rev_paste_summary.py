"""Summary of the real-lid paste arm (post hoc): real TEST frames (neighbouring-frame reference), DK-Occ (same scoring as the
registered DK evaluation), and unit-level comparison with TTS on DK-Occ. Writes revision_20261107/paste_summary.json."""
import sys, json, math
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, rev_common as C, amodal_dik_eval as DE

def main():
    out = {}; seeds = [s for s in range(3) if (C.REV / 'preds' / f'paste_s{s}_test_pred.npz').exists()]; out['seeds'] = seeds
    ds = C.dataset('test'); rows = []
    for s in seeds:
        z = np.load(C.REV / 'preds' / f'paste_s{s}_test_pred.npz'); mt = M.metrics({k: z[k] for k in z.files}, ds, z['idx'])
        rows.append({c: mt[c]['macro'] for c in ['clean', 'touch', 'state5']})
    out['test'] = {c: {q: (float(np.mean([r[c][q] for r in rows])), float(np.std([r[c][q] for r in rows]))) for q in ['C5', 'C10', 'absdiam', 'diam_bias']} for c in ['clean', 'touch', 'state5']}
    mz = np.load(C.ROOT / 'data/cache/dkocc/meta.npz'); m = {k: mz[k] for k in mz.files}
    R = json.loads((C.OUT / 'dkocc/dkocc_results.json').read_text(encoding='utf8')); units = sorted(set.intersection(*[set(R[f'tts_s{s}']['occ']['subjects']) for s in range(3)]))
    sc = [DE.score(np.load(C.REV / 'preds' / f'paste_s{s}_dkocc_pred.npy'), m) for s in seeds if (C.REV / 'preds' / f'paste_s{s}_dkocc_pred.npy').exists()]
    P = json.loads((C.OUT / 'dkocc/posthoc.json').read_text(encoding='utf8')); p5 = P['pupil_size']['ire_train_clean_radius_px640']['p5']
    s640 = 640 / m['hw'][:, 0]; rr = np.sqrt(m['ref'][:, 2] * m['ref'][:, 3]) * s640
    rad = {u: float(np.median(rr[(m['subject'] == u) & (m['kind'] == 'clean')])) for u in units}; small = [u for u in units if rad[u] < p5]; inr = [u for u in units if rad[u] >= p5]
    def seedmean(res_list, cat, key, us):
        return float(np.mean([np.mean([r[cat]['subjects'][u][key] for u in us if u in r[cat]['subjects']]) for r in res_list]))
    out['dkocc'] = {cat: seedmean(sc, cat, 'absdiam', units) for cat in ['occ', 'occ_25_50', 'occ_50plus']}
    out['dkocc']['clean_C5'] = seedmean(sc, 'clean', 'C5', units); out['dkocc']['small'] = seedmean(sc, 'occ', 'absdiam', small); out['dkocc']['in_range'] = seedmean(sc, 'occ', 'absdiam', inr)
    tts = {u: float(np.mean([R[f'tts_s{s}']['occ']['subjects'][u]['absdiam'] for s in range(3)])) for u in units}
    pst = {u: float(np.mean([r['occ']['subjects'][u]['absdiam'] for r in sc])) for u in units}
    d = [tts[u] - pst[u] for u in units]; out['dkocc_tts_vs_paste'] = dict(tts=float(np.mean(list(tts.values()))), paste=float(np.mean(list(pst.values()))), units_tts_lower=f'{sum(x < 0 for x in d)}/{len(d)}')
    C.jdump(out, C.REV / 'paste_summary.json'); print(json.dumps(out, indent=0))

if __name__ == '__main__':
    main()
