"""Direction One: feasibility PILOT of frozen models on TEyeD-Dikablis (cross-device). PILOT ONLY: the two recordings used here
(dikablisR_1_1, DikablisSA_10_1) are excluded from any later Dikablis benchmark. No training, no tuning.
Input: 384x288 Dikablis frames resized to 320x240 (INTER_AREA); model output (640x480 frame) mapped back by x 0.6.
Reports: clean-frame center agreement with TEyeD labels (C5/C10 in Dikablis px x 640/384 -> reported in model-native px),
and occluded-frame (TEyeD upper-lid occ >= 0.25) radius ratio vs nearest clean TEyeD label within +-2 frames.
"""
import sys, json, glob
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2
from teyed_label_audit import read
from amodal_lpwocc_audit import occ_measure
SRC = M.ROOT / 'data/cache/teyed_peek/Dikablis'; OUT = M.OUT / 'teyed_audit'; S = 640 / 384

class DS(torch.utils.data.Dataset):
    def __init__(self, ims): self.ims = ims
    def __len__(self): return len(self.ims)
    def __getitem__(self, i): return dict(x=torch.from_numpy(((self.ims[i].astype(np.float32) / 255 - 0.45) / 0.25)[None]))

def main():
    res = {}
    for rec in ['dikablisR_1_1', 'DikablisSA_10_1']:
        st = str(SRC / 'ANNOTATIONS' / f'{rec}.mp4')
        E = np.array([r[1:6] for r in read(st + 'pupil_eli.txt')]); L = [np.array(r[2:]).reshape(-1, 2) for r in read(st + 'lid_lm_2D.txt')]
        VP = np.array([r[1] for r in read(st + 'validity_pupil.txt')]); VL = np.array([r[1] for r in read(st + 'validity_lid.txt')])
        n = len(E); occ = np.full(n, np.nan); mar = np.full(n, np.nan)
        for i in range(n):
            if VP[i] == 1 and VL[i] == 1 and E[i, 3] > 1: occ[i], mar[i] = occ_measure(E[i], L[i])
        clean = (VP == 1) & (VL == 1) & (mar >= 8); r = np.sqrt(E[:, 3] * E[:, 4]) / 2
        rng = np.random.default_rng(0); ci = rng.choice(np.where(clean)[0], min(1000, clean.sum()), replace=False)
        oi = []; ref = []
        for i in np.where((VP == 1) & (occ >= 0.25))[0]:
            near = [j for j in (i - 1, i + 1, i - 2, i + 2) if 0 <= j < n and clean[j]]
            if near: oi.append(i); ref.append(r[near[0]])
        idx = np.concatenate([ci, np.array(oi, int)]).astype(int); cap = cv2.VideoCapture(str(SRC / 'VIDEOS' / f'{rec}.mp4')); ims = {}
        for f in sorted(set(idx.tolist())):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read(); ims[f] = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA)
        ds = DS([ims[int(f)] for f in idx]); out = {}
        models = {'ellseg_all_zeroshot': None} | {f'{a}_s0': a for a in ['modal', 'cond', 'tts', 'tts_only', 'synth', 'ellseg_tts']}
        for name, arm in models.items():
            if arm is None:
                net = M2.EllSegNet().cuda(); kind = 'ellseg'
            else:
                kind = 'ellseg' if arm.startswith('ellseg') else 'unet'; net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(0)).cuda()
                net.load_state_dict(torch.load(M.OUT / 'runs' / name / 'best.pt', weights_only=True))
            P = M2.predict2(net, ds, np.arange(len(ds)), kind)['pupil']; del net; torch.cuda.empty_cache()
            cxy = P[:, :2] / S; rad = np.exp(P[:, 2]) / S; k = len(ci)
            ce = np.linalg.norm(cxy[:k] - E[ci, 1:3], axis=1) * S
            ratio = rad[k:] / np.array(ref) if len(oi) else np.array([np.nan])
            out[name] = dict(clean_C5=float(np.mean(ce <= 5) * 100), clean_C10=float(np.mean(ce <= 10) * 100), clean_med_px=float(np.median(ce)),
                             clean_absdiam=float(np.median(np.abs(rad[:k] / r[ci] - 1)) * 100), occ_n=len(oi), occ_absdiam=float(np.median(np.abs(ratio - 1)) * 100), occ_bias=float(np.median(ratio - 1) * 100))
        out['teyed_label_on_occ'] = dict(occ_absdiam=float(np.median(np.abs(r[np.array(oi, int)] / np.array(ref) - 1)) * 100) if oi else None, occ_bias=float(np.median(r[np.array(oi, int)] / np.array(ref) - 1) * 100) if oi else None)
        res[rec] = out; print(rec, 'clean', len(ci), 'occ', len(oi)); [print(' ', k, {kk: round(vv, 1) if isinstance(vv, float) else vv for kk, vv in v.items()}) for k, v in out.items()]
    (OUT / 'dikablis_pilot.json').write_text(json.dumps(res, indent=1), encoding='utf8')

if __name__ == '__main__':
    main()
