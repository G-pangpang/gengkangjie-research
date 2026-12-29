"""Wave-2b arms for the amodal study (added after G1 passed; amodal_train.py stays frozen and is imported).
  synth         cond_clean + synthetic eyelid lowering on clean frames (exact amodal truth, no video)   <- standard alternative to TTS
  tts_synth     tts + synthetic eyelid lowering                                                       <- complementarity
  ellseg_clean  EllSeg DenseNet2D (author 'all' weights) fine-tuned in-domain; full-pupil mask loss on CLEAN frames only
  ellseg_tts    same + temporal-transfer targets on occluded frames                                    <- is TTS architecture-agnostic?
Synthetic eyelid lowering (training only): the upper-lid chain of the official 12-point eyelid polygon is moved down by D(x)
(smooth bump, covering 30-75% of the pupil height at the pupil column, never crossing the lower lid); image content in the band
[upper lid - 80px, new lid] is resampled from [upper lid - 80px, old lid] (lid skin + lashes slide down), everything below the new
lid line is unchanged. Amodal target = the frame's own clean label (exact). Visible masks follow from the moved polygon.
Same sampler/augmentation streams as amodal_train.py for the same seed. TEST is never loaded.
"""
import sys, json, math, time, argparse, traceback
from pathlib import Path
import numpy as np, cv2, torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M

ARMS2 = {'synth': dict(base='cond_clean', synth=1, model='unet'), 'tts_synth': dict(base='tts', synth=1, model='unet'),
         'ellseg_clean': dict(base=None, tts=0, model='ellseg'), 'ellseg_tts': dict(base=None, tts=1, model='ellseg')}
P_SYNTH = 0.5

def chains(P):
    n = len(P); iL, iR = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
    c1 = [(iL + k) % n for k in range((iR - iL) % n + 1)]; c2 = [(iR + k) % n for k in range((iL - iR) % n + 1)][::-1]
    up, lo = (c1, c2) if P[c1, 1].mean() < P[c2, 1].mean() else (c2, c1)
    return up, lo

def interp_chain(P, ch, x):
    xs, ys = P[ch, 0], P[ch, 1]; o = np.argsort(xs); return np.interp(x, xs[o], ys[o])

def synth_occlude(im, L, rng):
    """im: 240x320 uint8 (input space), L: 28x2 native. Returns (im2, L2) or None."""
    P = L[0:12]; up, lo = chains(P)
    (cx, cy), (w, h), ang = cv2.fitEllipse(L[20:28].astype(np.float32)); a, b, t = w / 2, h / 2, math.radians(ang)
    half = math.sqrt((a * math.sin(t)) ** 2 + (b * math.cos(t)) ** 2); ytop = cy - half
    xL, xR = P[:, 0].min(), P[:, 0].max()
    if not (xL + 5 < cx < xR - 5): return None
    yl = float(interp_chain(P, up, cx)); f = rng.uniform(0.3, 0.75); d = ytop + f * 2 * half - yl
    if d <= 2: return None
    xs = np.arange(320) * 2 + 0.5
    bump = np.clip(np.sin(np.pi * (xs - xL) / (xR - xL)), 0, 1) ** 0.5; bump[(xs <= xL) | (xs >= xR)] = 0
    bc = math.sin(math.pi * (cx - xL) / (xR - xL)) ** 0.5; D = d * bump / max(bc, 1e-3)
    yU = interp_chain(P, up, xs); yLo = interp_chain(P, lo, xs); D = np.minimum(D, np.maximum(yLo - yU - 6, 0)); D[(xs <= xL) | (xs >= xR)] = 0
    H = 80.0; yN = yU + D
    ys = np.arange(240) * 2 + 0.5; Y = ys[:, None] * np.ones((1, 320)); top = (yU - H)[None, :]
    band = (Y >= top) & (Y <= yN[None, :])
    src = np.where(band, top + (Y - top) * H / (H + D[None, :]), Y)
    map_y = ((src - 0.5) / 2).astype(np.float32); map_x = np.repeat(np.arange(320, dtype=np.float32)[None, :], 240, 0)
    im2 = cv2.remap(im, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    L2 = L.copy(); L2[up, 1] = L[up, 1] + np.interp(L[up, 0], xs, D)
    return im2, L2

class Frames2(M.Frames):
    def __init__(self, split, train, synth):
        super().__init__(split, train); self.synth = synth
    def _img(self, i):
        im = super()._img(i)
        if getattr(self, '_override', None) is not None: im = self._override; self._override = None
        return im
    def __getitem__(self, item):
        i, aug_seed = item if isinstance(item, tuple) else (item, -1); syn = False
        if self.synth and self.train and aug_seed >= 0 and self.cat[i] == 0:
            r = np.random.default_rng(aug_seed + 7)
            if r.random() < P_SYNTH:
                res = synth_occlude(super()._img(i), self.m['landmarks'][i].astype(np.float64), r)
                if res is not None:
                    im2, L2 = res; keep = self.m['landmarks'][i].copy(); self.m['landmarks'][i] = L2.astype(np.float32); self._override = im2; syn = True
        try:
            out = super().__getitem__(item)
        finally:
            if syn: self.m['landmarks'][i] = keep
        out['synthetic'] = torch.tensor(float(syn))
        return out

class EllSegNet(torch.nn.Module):
    def __init__(self):
        super().__init__(); src = M.ROOT / 'third_party/ellseg_source/EllSeg-master'; sys.path.insert(0, str(src)); np.int = int
        from models.RITnet_v3 import DenseNet2D
        self.net = DenseNet2D(); st = torch.load(src / 'weights/all.git_ok', map_location='cpu', weights_only=True); self.net.load_state_dict(st['state_dict'], strict=True)
    def forward(self, x):
        raw = x * 0.25 + 0.45; z = (raw - raw.mean((2, 3), keepdim=True)) / raw.std((2, 3), keepdim=True).clamp_min(1e-6)
        s4, s3, s2, s1, lat = self.net.enc(z); return self.net.dec(s4, s3, s2, s1, lat)

def ellseg_readout(lg):
    seg = lg.argmax(1).cpu().numpy(); out = np.full((len(seg), 5), np.nan, np.float32)
    for k in range(len(seg)):
        mk = (seg[k] == 2).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(mk, 8)
        if n < 2: continue
        c = max(cv2.findContours((lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        if len(c) < 5: continue
        (ex, ey), (w, h), a = cv2.fitEllipse(c); out[k] = M.to_param(np.array([2 * ex + 0.5, 2 * ey + 0.5, w, h, math.radians(a)]))
    return out

def ellseg_loss(lg, b, tts, gx, gy):
    p = F.avg_pool2d(lg.float().softmax(1)[:, 2:3], 2)[:, 0]          # 120x160 pupil probability
    gap = b['gap'].abs(); fin = torch.isfinite(b['amod']).all(1)
    w = ((gap == 0) & fin & (b['cat'] == 0)).float() + tts * ((gap > 0) & fin).float() * torch.where(gap == 1, 0.7, 0.5)
    if w.sum() == 0: return {'pupil': p.sum() * 0}
    tgt = M.render(torch.nan_to_num(b['amod']), gx, gy, 1.0).detach()
    return {'pupil': M.cond_loss(p, tgt, w)}

@torch.no_grad()
def predict2(net, ds, idx, kind, bs=64):
    net.eval(); P = []
    if kind == 'ellseg': bs = min(bs, 16)  # 2026-11-05: bs64 full-res eval peaks 7.8GB -> with training cache (6.6GB) exceeded 12GB, WDDM sysmem fallback, ~60x slowdown
    for s in range(0, len(idx), bs):
        x = torch.stack([ds[int(i)]['x'] for i in idx[s:s + bs]]).cuda()
        if kind == 'ellseg':
            with torch.autocast('cuda', dtype=torch.bfloat16): lg = net(x)
            P.append(ellseg_readout(lg.float()))
        else:
            with torch.autocast('cuda', dtype=torch.bfloat16): o = net(x)
            P.append(o['pupil'].float().cpu().numpy())
    P = np.concatenate(P); miss = ~np.isfinite(P).all(1); P[miss] = np.array([-1000, -1000, 0, 0, 0], np.float32)
    return dict(pupil=P, presence=np.ones(len(idx), np.float32), missing=np.array(int(miss.sum())))

def train(arm, seed, cfg, tag=''):
    spec = ARMS2[arm]; name = f'{arm}_s{seed}{tag}'; run = M.OUT / 'runs' / name; run.mkdir(parents=True, exist_ok=True)
    if (run / 'complete.json').exists(): print('skip', name, flush=True); return
    torch.manual_seed(seed); np.random.seed(seed); torch.backends.cudnn.benchmark = True
    tr = Frames2('train', True, spec.get('synth', 0)); va = M.Frames('val', False); vidx = M.val_subset(va)
    kind = spec['model']; net = (EllSegNet() if kind == 'ellseg' else M.Net(0)).cuda()
    if kind == 'ellseg': torch.cuda.set_per_process_memory_fraction(0.65)  # ~7.9GB cap: fail loudly (OOM) instead of silently spilling to system memory
    gx =(torch.arange(160) * 4 + 1.5).float().cuda(); gy = (torch.arange(120) * 4 + 1.5).float().cuda()
    lr = 1e-4 if kind == 'ellseg' else cfg['lr']; opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=cfg['wd']); c2 = dict(cfg, lr=lr)
    sampler = M.StreamSampler(tr, seed, cfg['steps'] * cfg['batch'])
    dl = torch.utils.data.DataLoader(tr, batch_size=cfg['batch'], sampler=sampler, num_workers=cfg['workers'], pin_memory=True, drop_last=True, prefetch_factor=4)
    t0 = time.time(); tw = t0; net.train(); hist = []; best = (-1, None); acc = {}; nsyn = 0
    for step, b in enumerate(dl):
        b = {k: v.cuda(non_blocking=True) for k, v in b.items()}; nsyn += int(b['synthetic'].sum())
        for g in opt.param_groups: g['lr'] = M.lr_at(step, c2)
        if kind == 'ellseg':
            with torch.autocast('cuda', dtype=torch.bfloat16): lg = net(b['x'])
            L = ellseg_loss(lg, b, spec['tts'], gx, gy)
        else:
            b2 = dict(b); b2['cat'] = torch.where(b['synthetic'] > 0, torch.zeros_like(b['cat']), b['cat'])  # synthetic frames: exact amodal target (gap 0)
            with torch.autocast('cuda', dtype=torch.bfloat16): out = net(b['x'])
            L = M.losses(out, b2, spec['base'], cfg['tau'], gx, gy)
        tot = sum(L.values())
        if not torch.isfinite(tot): raise RuntimeError(f'non-finite loss {step}')
        opt.zero_grad(set_to_none=True); tot.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        for k, v in L.items(): acc[k] = acc.get(k, 0) + float(v.detach())
        s1 = step + 1
        if s1 % 500 == 0: print(name, s1, {k: round(v / 500, 4) for k, v in acc.items()}, 'synthetic_frac', round(nsyn / (s1 * cfg['batch']), 3), f'{(time.time() - t0) / s1:.3f}s/it', f'window {(time.time() - tw) / 500:.3f}s/it', time.strftime('%H:%M:%S'), flush=True); acc = {}; tw = time.time()
        if s1 % cfg['eval_every'] == 0 or s1 == cfg['steps']:
            torch.cuda.empty_cache(); pr = predict2(net, va, vidx, kind); torch.cuda.empty_cache()
            mt = M.metrics(pr, va, vidx); hist.append(dict(step=s1, val=mt)); net.train()
            print(name, 'VAL', s1, {c: round(mt[c]['macro']['C5'], 2) for c in ['clean', 'touch', 'state5'] if c in mt}, 'score', round(mt['score'], 3), flush=True)
            if mt['score'] > best[0]: best = (mt['score'], s1); torch.save(net.state_dict(), run / 'best.pt'); np.savez_compressed(run / 'val_best_pred.npz', idx=vidx, **pr)
            (run / 'history.json').write_text(json.dumps(hist, indent=1), encoding='utf8')
        if s1 >= cfg['steps']: break
    torch.save(net.state_dict(), run / 'last.pt'); np.savez_compressed(run / 'val_last_pred.npz', idx=vidx, **predict2(net, va, vidx, kind))
    (run / 'complete.json').write_text(json.dumps(dict(arm=arm, seed=seed, cfg=c2, spec=spec, best_score=best[0], best_step=best[1], seconds=time.time() - t0,
        synthetic_fraction=nsyn / (cfg['steps'] * cfg['batch']), code_sha256=M.sha(__file__), base_code_sha256=M.sha(M.__file__)), indent=1), encoding='utf8')

def qa():
    ds = Frames2('train', True, 1); r = np.random.default_rng(0); tiles = []
    gx = (torch.arange(160) * 4 + 1.5).float(); gy = (torch.arange(120) * 4 + 1.5).float()
    for k, i in enumerate(r.choice(np.where((ds.cat == 0) & ds.valid)[0], 40, replace=False)):
        b = ds[(int(i), 5000 + k)]
        if not b['synthetic']: continue
        im = ((b['x'][0].numpy() * 0.25 + 0.45) * 255).clip(0, 255).astype(np.uint8); v = cv2.cvtColor(cv2.resize(im, (640, 480)), cv2.COLOR_GRAY2BGR)
        for ch, col in [(0, (0, 0, 255)), (1, (0, 255, 0))]:
            mk = (cv2.resize(b['masks'][ch].numpy(), (640, 480)) > 0.5).astype(np.uint8); cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, cs, -1, col, 1)
        m = M.render(b['amod'][None], gx, gy, 0.3)[0].numpy(); mk = (cv2.resize(m, (640, 480)) > 0.5).astype(np.uint8)
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(v, cs, -1, (0, 255, 255), 1)
        tiles.append(cv2.resize(v, (480, 360)))
        if len(tiles) == 8: break
    grid = np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles) - len(tiles) % 4, 4)])
    cv2.imencode('.jpg', grid)[1].tofile(str(M.OUT / 'qa' / 'synth_occlusion.jpg')); print('wrote qa', len(tiles))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arms', nargs='+', default=list(ARMS2)); ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--steps', type=int, default=M.CFG['steps']); ap.add_argument('--qa', action='store_true'); ap.add_argument('--tag', default='')
    ap.add_argument('--eval-every', type=int, default=M.CFG['eval_every']); a = ap.parse_args()
    if a.qa: qa(); return
    cfg = dict(M.CFG, steps=a.steps, eval_every=a.eval_every)
    for seed in a.seeds:
        for arm in a.arms:
            try: train(arm, seed, cfg, a.tag)
            except Exception: traceback.print_exc(); raise

if __name__ == '__main__':
    main()
