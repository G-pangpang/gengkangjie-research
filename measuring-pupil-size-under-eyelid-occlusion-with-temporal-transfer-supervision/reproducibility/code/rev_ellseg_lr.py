"""N2 EllSeg learning-rate check (revision_prereg.json, N2_ellseg_lr_check): compare the VAL score of seed-0 EllSeg fine-tuning at
lr 3e-5 and 3e-4 with the frozen 1e-4 runs, and apply the registered rule (adopt a rate only if VAL improves by >= 1.0).
Reads runs/ellseg_{clean,tts}_s0[_lr*]/history.json and complete.json; writes revision_20261107/ellseg_lr_check.json. No TEST data."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_common as C

def main():
    out = dict(rule='adopt a learning rate only if its best VAL score exceeds the frozen 1e-4 run of the same variant by >= 1.0', variants={})
    for v in ['ellseg_clean', 'ellseg_tts']:
        rec = {}
        for lr, tag in [('1e-4 (frozen)', ''), ('3e-5', '_lr3e-5'), ('3e-4', '_lr3e-4')]:
            d = C.OUT / 'runs' / f'{v}_s0{tag}'; c = json.loads((d / 'complete.json').read_text(encoding='utf8')); h = json.loads((d / 'history.json').read_text(encoding='utf8'))
            traj = [dict(step=e['step'], score=e['val']['score'], clean_C5=e['val']['clean']['macro']['C5'], touch_C5=e['val']['touch']['macro']['C5'],
                         heavy_C5=e['val']['state5']['macro']['C5'], heavy_absdiam=e['val']['state5']['macro']['absdiam']) for e in h if e.get('val')]
            rec[lr] = dict(best_score=c['best_score'], best_step=c['best_step'], lr=c['cfg']['lr'], steps=c['cfg']['steps'], trajectory=traj)
        base = rec['1e-4 (frozen)']['best_score']
        for lr in ['3e-5', '3e-4']: rec[lr]['gain_over_frozen'] = rec[lr]['best_score'] - base
        rec['triggered'] = [lr for lr in ['3e-5', '3e-4'] if rec[lr]['gain_over_frozen'] >= 1.0]
        out['variants'][v] = rec
    out['decision'] = 'retrain seeds 1-2 at ' + str({v: r['triggered'] for v, r in out['variants'].items()}) if any(r['triggered'] for r in out['variants'].values()) else 'no rate triggered; the frozen 1e-4 setting is reported as adequate (H4b not run)'
    C.jdump(out, C.REV / 'ellseg_lr_check.json')
    for v, r in out['variants'].items():
        for lr in ['1e-4 (frozen)', '3e-5', '3e-4']:
            print(v, lr, round(r[lr]['best_score'], 2), 'step', r[lr]['best_step'], 'gain', round(r[lr].get('gain_over_frozen', 0.0), 2),
                  'traj', [(t['step'], round(t['score'], 2), round(t['heavy_absdiam'], 1)) for t in r[lr]['trajectory']])
    print(out['decision'])

if __name__ == '__main__':
    main()
