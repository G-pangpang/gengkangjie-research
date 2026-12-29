"""revision8_plan.md, inference with frozen tts_s0..s2: presence probability and diameter on (a) the val/test blink caches and (b) every
labelled row of the six test recordings, decoded exactly as rev_downstream.py. Output: rev8/out/*.npz. Resumable per file."""
import sys, json, glob, time
from pathlib import Path
import numpy as np, cv2, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'rev6/project/experiments'))
import amodal_train as M
torch.set_num_threads(4); cv2.setNumThreads(4)
OUT = HERE.parent / 'rev8/out'; OUT.mkdir(parents=True, exist_ok=True)
CACHE = M.ROOT / 'data/cache'; TEST = [3, 6, 9, 12, 16, 19]
nets = []
for s in range(3):
    n = M.Net(0).cuda(); n.load_state_dict(torch.load(M.OUT / f'runs/tts_s{s}/best.pt', weights_only=True)); n.eval(); nets.append(n)

@torch.no_grad()
def run(x):
    pr = np.empty((3, len(x)), np.float32); lr = np.empty((3, len(x)), np.float32)
    for b in range(0, len(x), 128):
        xb = torch.from_numpy(((np.asarray(x[b:b + 128]).astype(np.float32) / 255 - 0.45) / 0.25)[:, None]).cuda()
        for k, net in enumerate(nets):
            with torch.autocast('cuda', dtype=torch.bfloat16): o = net(xb)
            pr[k, b:b + 128] = torch.sigmoid(o['presence']).float().cpu().numpy(); lr[k, b:b + 128] = o['pupil'][:, 2].float().cpu().numpy()
    return pr, lr

for split in ('val', 'test'):
    f = OUT / f'blink_{split}.npz'
    if f.exists(): continue
    ims = np.load(CACHE / f'amodal_blink/{split}_images.npy', mmap_mode='r'); A, B = [], []
    for s in range(0, len(ims), 4096):
        a, b = run(ims[s:s + 4096]); A.append(a); B.append(b); print(f'{split} done {min(s + 4096, len(ims))}/{len(ims)}', flush=True)
    A, B = np.concatenate(A, 1), np.concatenate(B, 1)
    old = np.stack([np.load(M.OUT / f'blink/{split}/preds/tts_s{k}.npy')[:, 2] for k in range(3)])
    print(split, 'reproduction max |dlog d|', np.abs(B - old).max(1), flush=True); np.savez_compressed(f, presence=A, logr=B)

for i, s in enumerate(TEST):
    f = OUT / f'sub{s}.npz'
    if f.exists(): continue
    lab = glob.glob(str(CACHE / f'IREye4Task_labels/eye*_sub{s}.txt'))[0]; ts = np.loadtxt(lab, skiprows=1, usecols=0); n = len(ts)
    vf = glob.glob(str(CACHE / f'IREye4Task/eye*_sub{s}.mp4'))[0]; stem = Path(vf).stem
    cap = cv2.VideoCapture(vf); fr = np.round(ts * cap.get(cv2.CAP_PROP_FPS)).astype(int); row_of = {}
    for r in range(n): row_of.setdefault(int(fr[r]), []).append(r)
    P = np.full((3, n), np.nan, np.float32); D = np.full((3, n), np.nan, np.float32); buf, rows = [], []; t0 = time.time(); last = int(fr.max()); cur = 0
    def flush():
        if not buf: return
        a, b = run(np.stack(buf))
        for j, rr in enumerate(rows): P[:, rr] = a[:, j:j + 1]; D[:, rr] = 2 * np.exp(b[:, j:j + 1])
        buf.clear(); rows.clear(); print(f'subject {i + 1}/6 frame {cur}/{last} {time.time() - t0:.0f}s', flush=True)
    while cur <= last:
        if not cap.grab(): break
        if cur in row_of:
            ok, im = cap.retrieve(); im = cv2.flip(im, 0) if stem.startswith('eye0') else im
            buf.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA)); rows.append(row_of[cur])
            if len(buf) >= 4096: flush()
        cur += 1
    flush(); cap.release()
    old = np.load(M.OUT / f'revision_20261107/downstream/sub{s}_pred.npz')['tts']; k = np.isfinite(old) & np.isfinite(D)
    print('sub', s, 'rows', n, 'decoded', int(np.isfinite(P[0]).sum()), 'reproduction max |dlog d|', float(np.abs(np.log(D[k]) - np.log(old[k])).max()), 'finite mismatch', int((np.isfinite(old) != np.isfinite(D)).sum()), flush=True)
    np.savez_compressed(f, presence=P, diam=D)
print('peak VRAM GB', torch.cuda.max_memory_allocated() / 1e9, 'finished', flush=True)
