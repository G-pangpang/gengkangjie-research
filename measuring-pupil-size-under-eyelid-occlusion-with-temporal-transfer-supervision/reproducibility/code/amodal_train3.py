"""Revision arms (2026-11-07; pre-registered in research/amodal_occlusion_20261104/revision_20261107/revision_prereg.json).
  paste   cond_clean + REAL-LID PASTE augmentation on clean TRAIN frames (p = 0.5). The lid region of a heavily occluded
          TRAIN frame of the same subject (donor) is pasted onto the clean frame after aligning the eye corners. The target
          is the clean frame's own label (exact amodal truth, no video needed). Stronger alternative to band remapping.
  ellseg LR check: ellseg_clean / ellseg_tts with a learning rate other than the frozen 1e-4 (tag _lr<value>).
amodal_train.py and amodal_train2.py stay frozen and are imported. TEST is never loaded.
"""
import sys, json, math, time, argparse, traceback
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2

P_PASTE = 1.0             # attempt on every clean frame; realised synthetic fraction ~ that of the band-remap arm (amendment 1)
CORNER_RMS_MAX = 8.0      # native px
F_MIN, F_MAX = 0.2, 0.95  # fraction of the clean pupil area covered by the pasted lid (part of the pupil must stay visible)
N_TRY = 10

def corners(L):
    P = L[0:12]; return P[int(np.argmin(P[:, 0]))], P[int(np.argmax(P[:, 0]))]

def lid_mask_input(L, shape=(240, 320), dil_native=2.0):
    """Lid mask in input space (320x240): region above the upper-lid chain, extended to the borders at corner heights,
    minus the dilated visible-pupil polygon of the same frame. L: 28x2 native."""
    P = L[0:12]; up, _ = M2.chains(P)
    pts = P[up]; pts = pts[np.argsort(pts[:, 0])]
    inp = (pts - 0.5) / 2.0
    W, H = shape[1], shape[0]
    poly = np.vstack([[-1, inp[0, 1]], inp, [W, inp[-1, 1]], [W, -1], [-1, -1]])
    m = np.zeros(shape, np.uint8); cv2.fillPoly(m, [np.round(poly * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
    pv = (L[20:28] - 0.5) / 2.0; pm = np.zeros(shape, np.uint8); cv2.fillPoly(pm, [np.round(pv * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
    k = int(math.ceil(dil_native / 2.0)); pm = cv2.dilate(pm, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    return (m & (1 - pm)).astype(np.float32)

def ellipse_mask_input(L, shape=(240, 320)):
    ep = M.fit5(L[20:28]); m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (((float(ep[0]) - 0.5) / 2, (float(ep[1]) - 0.5) / 2), (float(ep[2]), float(ep[3])), math.degrees(ep[4])), 1, -1)
    return m.astype(np.float32)

class FramesPaste(M2.Frames2):
    def __init__(self, split, train, synth):
        super().__init__(split, train, synth)
        L = self.m['landmarks']; ok = np.isfinite(L).all((1, 2))
        self.donors = {}
        for s in np.unique(self.m['subject']):
            d = np.where((self.m['subject'] == s) & (self.cat == 3) & ok)[0]
            if len(d): self.donors[int(s)] = (d, np.stack([np.concatenate(corners(L[j])) for j in d]))
    def paste(self, i, r):
        L = self.m['landmarks'][i].astype(np.float64); s = int(self.m['subject'][i])
        if s not in self.donors: return None
        d_idx, d_c = self.donors[s]; c = np.concatenate(corners(L))
        rms = np.sqrt(((d_c - c[None]) ** 2).reshape(len(d_c), 2, 2).sum(2).mean(1)); cand = d_idx[rms <= CORNER_RMS_MAX]
        if len(cand) == 0: return None
        im = M.Frames._img(self, i); emask = ellipse_mask_input(L); earea = max(emask.sum(), 1.0)
        for _ in range(N_TRY):
            j = int(r.choice(cand)); Ld = self.m['landmarks'][j].astype(np.float64)
            off = (c.reshape(2, 2) - np.concatenate(corners(Ld)).reshape(2, 2)).mean(0)           # native px
            Ls = Ld.copy(); Ls[:, :2] += off
            mk = lid_mask_input(Ls)
            f = float((mk * emask).sum() / earea)
            if not (F_MIN <= f <= F_MAX): continue
            dim = M.Frames._img(self, j).astype(np.float32)
            T = np.float32([[1, 0, off[0] / 2.0], [0, 1, off[1] / 2.0]])
            dim = cv2.warpAffine(dim, T, (320, 240), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            a = cv2.GaussianBlur(mk, (0, 0), 0.5)
            comp = np.clip(a * dim + (1 - a) * im.astype(np.float32), 0, 255).astype(np.uint8)
            P = L[0:12]; up, _ = M2.chains(P); Pd = Ls[0:12]; upd, _ = M2.chains(Pd)
            yd = M2.interp_chain(Pd, upd, L[up, 0]); L2 = L.copy(); L2[up, 1] = np.maximum(L[up, 1], yd)
            return comp, L2, f
        return None
    def __getitem__(self, item):
        i, aug_seed = item if isinstance(item, tuple) else (item, -1); syn = False
        if self.synth and self.train and aug_seed >= 0 and self.cat[i] == 0:
            r = np.random.default_rng(aug_seed + 11)
            if r.random() < P_PASTE:
                res = self.paste(i, r)
                if res is not None:
                    im2, L2, _ = res; keep = self.m['landmarks'][i].copy(); self.m['landmarks'][i] = L2.astype(np.float32); self._override = im2; syn = True
        try:
            out = M.Frames.__getitem__(self, item)
        finally:
            if syn: self.m['landmarks'][i] = keep
        out['synthetic'] = torch.tensor(float(syn))
        return out

SPECS = {'paste': dict(base='cond_clean', synth=1, model='unet'), 'ellseg_clean': dict(base=None, tts=0, model='ellseg'), 'ellseg_tts': dict(base=None, tts=1, model='ellseg')}

def train(arm, seed, cfg, lr=None, tag=''):
    spec = SPECS[arm]; name = f'{arm}_s{seed}{tag}'; run = M.OUT / 'runs' / name; run.mkdir(parents=True, exist_ok=True)
    if (run / 'complete.json').exists(): print('skip', name, flush=True); return
    torch.manual_seed(seed); np.random.seed(seed); torch.backends.cudnn.benchmark = True
    tr = (FramesPaste if arm == 'paste' else M2.Frames2)('train', True, spec.get('synth', 0)); va = M.Frames('val', False); vidx = M.val_subset(va)
    kind = spec['model']; net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(0)).cuda()
    if kind == 'ellseg': torch.cuda.set_per_process_memory_fraction(0.65)
    gx = (torch.arange(160) * 4 + 1.5).float().cuda(); gy = (torch.arange(120) * 4 + 1.5).float().cuda()
    lr = lr if lr is not None else (1e-4 if kind == 'ellseg' else cfg['lr'])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg['wd']); c2 = dict(cfg, lr=lr)
    sampler = M.StreamSampler(tr, seed, cfg['steps'] * cfg['batch'])
    dl = torch.utils.data.DataLoader(tr, batch_size=cfg['batch'], sampler=sampler, num_workers=cfg['workers'], pin_memory=True, drop_last=True, prefetch_factor=4)
    t0 = time.time(); tw = t0; net.train(); hist = []; best = (-1, None); acc = {}; nsyn = 0
    for step, b in enumerate(dl):
        b = {k: v.cuda(non_blocking=True) for k, v in b.items()}; nsyn += int(b['synthetic'].sum())
        for g in opt.param_groups: g['lr'] = M.lr_at(step, c2)
        if kind == 'ellseg':
            with torch.autocast('cuda', dtype=torch.bfloat16): lg = net(b['x'])
            L = M2.ellseg_loss(lg, b, spec['tts'], gx, gy)
        else:
            with torch.autocast('cuda', dtype=torch.bfloat16): out = net(b['x'])
            L = M.losses(out, b, spec['base'], cfg['tau'], gx, gy)
        tot = sum(L.values())
        if not torch.isfinite(tot): raise RuntimeError(f'non-finite loss {step}')
        opt.zero_grad(set_to_none=True); tot.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        for k, v in L.items(): acc[k] = acc.get(k, 0) + float(v.detach())
        s1 = step + 1
        if s1 % 500 == 0:
            spd = (time.time() - tw) / 500
            print(name, s1, {k: round(v / 500, 4) for k, v in acc.items()}, 'synthetic_frac', round(nsyn / (s1 * cfg['batch']), 3), f'window {spd:.3f}s/it', time.strftime('%H:%M:%S'), flush=True); acc = {}; tw = time.time()
            if spd > 1.0 and kind == 'unet': raise RuntimeError(f'too slow ({spd:.2f}s/it): memory spill suspected')   # 0.5 -> 1.0 on 2026-11-08: the GPU is shared with another user's job
        if s1 % cfg['eval_every'] == 0 or s1 == cfg['steps']:
            torch.cuda.empty_cache(); pr = M2.predict2(net, va, vidx, kind) if kind == 'ellseg' else M.predict(net, va, vidx); torch.cuda.empty_cache()
            mt = M.metrics(pr, va, vidx); hist.append(dict(step=s1, val=mt)); net.train()
            print(name, 'VAL', s1, {c: round(mt[c]['macro']['C5'], 2) for c in ['clean', 'touch', 'state5'] if c in mt}, 'state5 |d|', round(mt['state5']['macro']['absdiam'], 2), 'score', round(mt['score'], 3), flush=True)
            if mt['score'] > best[0]: best = (mt['score'], s1); torch.save(net.state_dict(), run / 'best.pt'); np.savez_compressed(run / 'val_best_pred.npz', idx=vidx, **pr)
            (run / 'history.json').write_text(json.dumps(hist, indent=1), encoding='utf8')
        if s1 >= cfg['steps']: break
    torch.save(net.state_dict(), run / 'last.pt')
    (run / 'complete.json').write_text(json.dumps(dict(arm=arm, seed=seed, cfg=c2, spec=spec, best_score=best[0], best_step=best[1], seconds=time.time() - t0,
        synthetic_fraction=nsyn / (cfg['steps'] * cfg['batch']), code_sha256=M.sha(__file__), base_code_sha256=[M.sha(M.__file__), M.sha(M2.__file__)],
        best_sha256=M.sha(run / 'best.pt')), indent=1), encoding='utf8')

def qa(n=12):
    ds = FramesPaste('train', True, 1); r = np.random.default_rng(1); tiles = []; fs = []; tried = 0
    gx = (torch.arange(160) * 4 + 1.5).float(); gy = (torch.arange(120) * 4 + 1.5).float()
    for i in r.choice(np.where((ds.cat == 0) & ds.valid)[0], 400, replace=False):
        tried += 1; res = ds.paste(int(i), np.random.default_rng(int(i)))
        if res is None: continue
        im2, L2, f = res; fs.append(f)
        if len(tiles) < n:
            v = cv2.cvtColor(cv2.resize(im2, (640, 480)), cv2.COLOR_GRAY2BGR); L = ds.m['landmarks'][i]
            ep = M.fit5(L[20:28]); cv2.ellipse(v, ((float(ep[0]), float(ep[1])), (float(2 * ep[2]), float(2 * ep[3])), math.degrees(ep[4])), (0, 255, 255), 1)
            cv2.polylines(v, [np.round(L2[0:12]).astype(np.int32)], True, (0, 0, 255), 1); cv2.putText(v, f'f={f:.2f}', (10, 30), 0, 0.8, (0, 255, 0), 2)
            tiles.append(cv2.resize(v, (400, 300)))
    grid = np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles) - len(tiles) % 4, 4)])
    out = M.OUT / 'revision_20261107' / 'qa'; out.mkdir(parents=True, exist_ok=True)
    cv2.imencode('.jpg', grid)[1].tofile(str(out / 'paste_train_qa.jpg'))
    print('qa', dict(tried=tried, pasted=len(fs), success_rate=round(len(fs) / tried, 3), f_median=round(float(np.median(fs)), 3), f_q=[round(float(q), 3) for q in np.percentile(fs, [10, 90])]))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arms', nargs='+', default=['paste']); ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--steps', type=int, default=M.CFG['steps']); ap.add_argument('--eval-every', type=int, default=M.CFG['eval_every'])
    ap.add_argument('--lr', type=float, default=None); ap.add_argument('--tag', default=''); ap.add_argument('--qa', action='store_true'); a = ap.parse_args()
    if a.qa: qa(); return
    cfg = dict(M.CFG, steps=a.steps, eval_every=a.eval_every)
    for seed in a.seeds:
        for arm in a.arms:
            try: train(arm, seed, cfg, a.lr, a.tag)
            except Exception: traceback.print_exc(); raise

if __name__ == '__main__':
    main()
