"""Per-subject modal bias of IREye4Task official labels (paper table). Labels only, no models.
For state-5 and touch frames with a temporal-transfer reference (clean frame within +-2 rows): center distance (px) and
relative mean-radius error of the official pupil-landmark ellipse vs the reference. All 18 video subjects (post-freeze analysis).
Output: research/amodal_occlusion_20261104/label_bias_by_subject.json (+ printed table).
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M

def main():
    out = {}
    for split in ['train', 'val', 'test']:
        ds = M.Frames(split, False); m = ds.m
        for s in np.unique(m['subject']):
            row = dict(split=split)
            for c, nm in [(3, 'state5'), (2, 'touch')]:
                idx = np.where((m['subject'] == s) & (ds.cat == c) & ds.valid & np.isfinite(m['amodal_target']).all(1))[0]
                if len(idx) < 5: continue
                lab = np.stack([M.to_param(M.fit5(m['landmarks'][j][20:28])) for j in idx]); tgt = np.stack([M.to_param(m['amodal_target'][j]) for j in idx])
                ce = np.linalg.norm(lab[:, :2] - tgt[:, :2], axis=1); de = np.exp(lab[:, 2] - tgt[:, 2]) - 1
                row[nm] = dict(n=int(len(idx)), center_med_px=float(np.median(ce)), diam_bias_med_pct=float(np.median(de) * 100), C5=float(np.mean(ce <= 5) * 100))
            out[int(s)] = row
    (M.OUT / 'label_bias_by_subject.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    print('| subject | split | state5 n | state5 center med px | state5 diam bias % | touch n | touch diam bias % |'); print('|---|---|---|---|---|---|---|')
    for s in sorted(out):
        r = out[s]; a = r.get('state5', {}); b = r.get('touch', {})
        print(f"| {s} | {r['split']} | {a.get('n', 0)} | {a.get('center_med_px', float('nan')):.1f} | {a.get('diam_bias_med_pct', float('nan')):+.1f} | {b.get('n', 0)} | {b.get('diam_bias_med_pct', float('nan')):+.1f} |")

if __name__ == '__main__':
    main()
