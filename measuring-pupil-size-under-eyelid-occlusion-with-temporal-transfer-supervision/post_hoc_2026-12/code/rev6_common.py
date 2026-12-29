"""Shared helpers for the sixth-revision inference (frozen weights only). The original modules are imported from the read-only
extraction rev6/project/experiments, so model definitions, read-outs and normalisation are the archived ones."""
import sys, json, os
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
REV6 = HERE.parent / 'rev6'
sys.path.insert(0, str(REV6 / 'project' / 'experiments'))
PAD_L, PAD_R = 67, 66            # 400 -> 533 wide (4:3 with 400 rows)
SX, SY = 320 / 533, 240 / 400    # resize factors to the 320x240 model input

def to_input(img400):
    """400x400 uint8 -> 240x320 uint8: edge-replicate pad to 533x400, INTER_AREA resize (revision6_plan.md, fixed preprocessing)."""
    import cv2
    p = cv2.copyMakeBorder(img400, 0, 0, PAD_L, PAD_R, cv2.BORDER_REPLICATE)
    return cv2.resize(p, (320, 240), interpolation=cv2.INTER_AREA)

def out_to_crop(P):
    """model output (640x480-scale cx, cy, log r) -> centre and radius in the 400x400 crop frame"""
    cx = P[:, 0] / 2 / SX - PAD_L; cy = P[:, 1] / 2 / SY; r = np.exp(P[:, 2].astype(np.float64)) / 2 / np.sqrt(SX * SY)
    return cx, cy, r

def run_names():
    import amodal_train as M
    F = json.loads((M.OUT / 'final_freeze.json').read_text(encoding='utf8'))
    return list(F['runs']) + ['paste_s0', 'paste_s1', 'paste_s2']

def predict_run(name, images, bs=64, log=None):
    """images: (N,240,320) uint8 array or memmap. name: a frozen run or 'ellseg_zs'. Returns (N,5) float32 as saved by the archive."""
    import torch, amodal_train as M, amodal_train2 as M2
    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(images)
        def __getitem__(self, i): return dict(x=torch.from_numpy(((np.asarray(images[i]).astype(np.float32) / 255 - 0.45) / 0.25)[None]))
    ds = DS(); idx = np.arange(len(ds))
    if name == 'ellseg_zs': net, kind = M2.EllSegNet().cuda(), 'ellseg'
    else:
        arm = json.loads((M.OUT / 'runs' / name / 'complete.json').read_text(encoding='utf8'))['arm']; kind = 'ellseg' if arm.startswith('ellseg') else 'unet'
        net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda()
        net.load_state_dict(torch.load(M.OUT / 'runs' / name / 'best.pt', weights_only=True))
    out = []; CH = 4096
    for s in range(0, len(idx), CH):
        out.append(M2.predict2(net, ds, idx[s:s + CH], kind, bs=bs)['pupil'])
        if log: log(f'{name} done {min(s + CH, len(idx))}/{len(idx)}')
    del net; torch.cuda.empty_cache()
    return np.concatenate(out).astype(np.float32)

def arm_of(name): return name if name == 'ellseg_zs' else name.rsplit('_s', 1)[0]
