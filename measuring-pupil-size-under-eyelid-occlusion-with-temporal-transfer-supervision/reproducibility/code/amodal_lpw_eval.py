"""LPW cross-dataset pupil-center non-regression (amodal study). Locked until final_freeze.json exists; runs once (refuses overwrite).
Frames: data/cache/amodal_lpw (every 10th frame of all 66 videos, 22 subjects; labels = pupil centers only).
Metrics in native 640x480 px: per-subject median error, C5, C10; macro over subjects. No training, no tuning on LPW.
Note: EllSeg-all weights were trained with LPW among other datasets, so EllSeg on LPW is NOT zero-shot (reported for reference only).
"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2
SRC = M.ROOT / 'data/cache/amodal_lpw'

class LPW(torch.utils.data.Dataset):
    def __init__(self):
        self.ims = np.load(SRC / 'images.npy', mmap_mode='r'); m = np.load(SRC / 'meta.npz'); self.m = {k: m[k] for k in m.files}
    def __len__(self): return len(self.ims)
    def __getitem__(self, i):
        x = (np.array(self.ims[i]).astype(np.float32) / 255.0 - 0.45) / 0.25; return dict(x=torch.from_numpy(x[None]))

def score(P, ds):
    e = np.linalg.norm(P[:, :2] - ds.m['center'], axis=1); sub = ds.m['subject']; per = {}
    for s in np.unique(sub):
        k = sub == s; per[int(s)] = dict(n=int(k.sum()), med=float(np.median(e[k])), C5=float(np.mean(e[k] <= 5) * 100), C10=float(np.mean(e[k] <= 10) * 100))
    return dict(subjects=per, macro={k: float(np.mean([v[k] for v in per.values()])) for k in ['med', 'C5', 'C10']}, pooled_C5=float(np.mean(e <= 5) * 100))

def main():
    fz = M.OUT / 'final_freeze.json'; assert fz.exists(), 'locked: write final_freeze.json first'
    F = json.loads(fz.read_text(encoding='utf8')); out = M.OUT / 'test/lpw_results.json'; assert not out.exists(), 'LPW already evaluated once'
    ds = LPW(); idx = np.arange(len(ds)); res = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), n=len(ds), checkpoint=F['checkpoint'])
    es = M2.EllSegNet().cuda(); res['ellseg_all_NOT_zeroshot'] = score(M2.predict2(es, ds, idx, 'ellseg')['pupil'], ds); del es
    for name in F['runs']:
        run = M.OUT / 'runs' / name; arm = json.loads((run / 'complete.json').read_text(encoding='utf8'))['arm']; kind = 'ellseg' if arm.startswith('ellseg') else 'unet'
        net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda()
        net.load_state_dict(torch.load(run / f"{F['checkpoint']}.pt", weights_only=True))
        res[name] = score(M2.predict2(net, ds, idx, kind)['pupil'], ds); print(name, res[name]['macro'], flush=True); del net; torch.cuda.empty_cache()
    out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(res, indent=1), encoding='utf8'); print('DONE')

if __name__ == '__main__':
    main()
