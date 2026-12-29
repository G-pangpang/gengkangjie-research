"""Direction One: label-only selection of TEyeD-Dikablis recordings for the cross-device occlusion benchmark (DK-Occ). NO models.
Per recording: TEyeD upper-lid occlusion fraction occ of the labelled pupil ellipse, clean frames (valid, margin >= 8 px),
evaluable occluded frames = valid pupil, occ >= 0.25, a clean frame within +-2 frames (TTS-style reference).
Excludes the two pilot recordings. Writes research/.../dkocc/selection.json
"""
import json, glob, re
from pathlib import Path
import numpy as np
from teyed_label_audit import read
from amodal_lpwocc_audit import occ_measure
ROOT = Path(__file__).resolve().parents[1]; ANN = ROOT / 'data/cache/teyed_peek/Dikablis/ANNOTATIONS'; OUT = ROOT / 'research/amodal_occlusion_20261104/dkocc'
PILOT = {'dikablisR_1_1', 'DikablisSA_10_1'}

def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = {}
    for pe in sorted(glob.glob(str(ANN / '*.mp4pupil_eli.txt'))):
        rec = Path(pe).name.split('.mp4')[0]; st = str(ANN / f'{rec}.mp4')
        try:
            E = np.array([r[1:6] for r in read(st + 'pupil_eli.txt')]); L = [np.array(r[2:]).reshape(-1, 2) for r in read(st + 'lid_lm_2D.txt')]
            VP = np.array([r[1] for r in read(st + 'validity_pupil.txt')]); VL = np.array([r[1] for r in read(st + 'validity_lid.txt')])
        except Exception as e:
            rows[rec] = dict(error=repr(e)); continue
        n = min(len(E), len(L), len(VP), len(VL)); occ = np.full(n, np.nan); mar = np.full(n, np.nan)
        for i in range(n):
            if VP[i] == 1 and VL[i] == 1 and E[i, 3] > 1: occ[i], mar[i] = occ_measure(E[i], L[i])
        clean = (VP[:n] == 1) & (VL[:n] == 1) & (mar >= 8)
        ev = [i for i in np.where((VP[:n] == 1) & (occ >= 0.25))[0] if any(0 <= j < n and clean[j] for j in (i - 1, i + 1, i - 2, i + 2))]
        m = re.match(r'(?i)(dikablis[a-z]*)_(\d+)_(\d+)', rec)
        rows[rec] = dict(group=m.group(1) if m else '?', subject=f'{m.group(1)}_{m.group(2)}' if m else rec, n=int(n), clean=int(clean.sum()), occ25=int(np.nansum(occ >= 0.25)),
                         occ50=int(np.nansum(occ >= 0.5)), evaluable=len(ev), radius_med=float(np.median(np.sqrt(E[:n, 3] * E[:n, 4])[clean] / 2)) if clean.any() else None, pilot=rec in PILOT)
        np.savez_compressed(OUT / f'{rec}.npz', occ=occ, margin=mar, clean=clean, ev=np.array(ev, int))
    (OUT / 'selection.json').write_text(json.dumps(rows, indent=1), encoding='utf8')
    ok = {k: v for k, v in rows.items() if 'error' not in v and not v['pilot']}
    groups = {}
    for v in ok.values(): g = groups.setdefault(v['group'], dict(recordings=0, subjects=set(), evaluable=0, occ50=0)); g['recordings'] += 1; g['subjects'].add(v['subject']); g['evaluable'] += v['evaluable']; g['occ50'] += v['occ50']
    print({g: dict(recordings=d['recordings'], subjects=len(d['subjects']), evaluable=d['evaluable'], occ50=d['occ50']) for g, d in groups.items()})
    print('errors', [k for k, v in rows.items() if 'error' in v][:5])
    subj = {}
    for v in ok.values(): subj[v['subject']] = subj.get(v['subject'], 0) + v['evaluable']
    print('subjects with >=30 evaluable frames:', sum(c >= 30 for c in subj.values()), 'of', len(subj), '; total evaluable', sum(subj.values()))

if __name__ == '__main__':
    main()
