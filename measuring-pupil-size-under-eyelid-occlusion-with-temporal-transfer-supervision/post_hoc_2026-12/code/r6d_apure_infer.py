"""R6-D inference (revision6_plan.md, amendment 2): frozen TTS U-Nets on every APURE eye video, preprocessing P1 and P2.
Writes one npz per video with the raw model outputs (640x480-scale cx, cy, log r) per seed and preprocessing. No analysis here.
Usage: python r6d_apure_infer.py [ellseg]      (with 'ellseg': ellseg_tts_s0 only, for the preprocessing named in rev6/out/apure/chosen.json)"""
import sys, os, json, glob, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev6_common as C
import torch, amodal_train as M, amodal_train2 as M2
ROOT = r'<local path removed>'; OUT = C.REV6 / 'out' / 'apure' / 'preds'; OUT.mkdir(parents=True, exist_ok=True)
ELL = 'ellseg' in sys.argv[1:]
P2 = dict(l=293, r=294, t=170, b=170)          # 400x400 -> 987x740

def prep(fr, kind):
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
    if g.shape != (400, 400): raise RuntimeError(f'unexpected frame {g.shape}')
    if kind == 'P1': return C.to_input(g)
    return cv2.resize(cv2.copyMakeBorder(g, P2['t'], P2['b'], P2['l'], P2['r'], cv2.BORDER_REPLICATE), (320, 240), interpolation=cv2.INTER_AREA)

def load(name):
    arm = json.loads((M.OUT / 'runs' / name / 'complete.json').read_text(encoding='utf8'))['arm']; kind = 'ellseg' if arm.startswith('ellseg') else 'unet'
    net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / name / 'best.pt', weights_only=True)); return net.eval(), kind

@torch.no_grad()
def fwd(net, kind, x):
    with torch.autocast('cuda', dtype=torch.bfloat16): o = net(x)
    if kind == 'ellseg':
        P = M2.ellseg_readout(o.float()); miss = ~np.isfinite(P).all(1); P[miss] = np.array([-1000, -1000, 0, 0, 0], np.float32); return P[:, :3]
    return o['pupil'].float().cpu().numpy()[:, :3]

vids = sorted(glob.glob(ROOT + r'\*\*\eye_*.mp4'))
if ELL:
    kinds = [json.loads((C.REV6 / 'out' / 'apure' / 'chosen.json').read_text())['preprocessing']]; names = ['ellseg_tts_s0']; bs = 16
else: kinds = ['P1', 'P2']; names = ['tts_s0', 'tts_s1', 'tts_s2']; bs = 128
nets = {n: load(n) for n in names}; t0 = time.time()
for vi, v in enumerate(vids):
    parts = v.replace('\\', '/').split('/'); subj, cond, eye = parts[-3], ('baseline' if 'baseline' in parts[-2].lower() else 'audio'), parts[-1][4:-4]
    dst = OUT / f"{subj}_{cond}_{eye}{'_ellseg' if ELL else ''}.npz"
    if not dst.exists():
        cap = cv2.VideoCapture(v); res = {f'{n}_{k}': [] for n in names for k in kinds}; buf = {k: [] for k in kinds}; nfr = 0
        def flush():
            for k in kinds:
                if not buf[k]: continue
                x = torch.from_numpy(((np.stack(buf[k]).astype(np.float32) / 255 - 0.45) / 0.25)[:, None]).cuda()
                for n in names: res[f'{n}_{k}'].append(fwd(nets[n][0], nets[n][1], x))
                buf[k].clear()
        while True:
            ok, fr = cap.read()
            if not ok: break
            nfr += 1
            for k in kinds: buf[k].append(prep(fr, k))
            if len(buf[kinds[0]]) == bs: flush()
        flush(); cap.release()
        np.savez_compressed(dst, n_frames=nfr, **{k: np.concatenate(x).astype(np.float32) for k, x in res.items()})
    print(f'{subj} {cond} {eye}  video {vi + 1}/{len(vids)}  {time.time() - t0:.0f}s', flush=True)
print('finished', flush=True)
