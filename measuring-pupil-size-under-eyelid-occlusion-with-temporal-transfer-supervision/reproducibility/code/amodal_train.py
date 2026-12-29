"""Amodal pupil estimation under real eyelid occlusion (IREye4Task). Training + VAL evaluation.

All arms share: ResNet34-UNet backbone, identical sampler/augmentation streams per seed, the same heads
(eye-opening / visible-pupil / visible-iris segmentation, pupil & iris ellipse heads, uncertainty, presence).
Arms differ ONLY in which supervision terms are switched on:
  modal       ellipse heads regress the official (modal) landmark ellipses              -> "train on official labels"
  cond        CondSeg-style visibility-conditioned loss only (reimplementation)        -> CondSeg baseline
  cond_clean  cond + direct ellipse loss on CLEAN frames (own label is amodal)         -> all amodal info w/o video
  tts         cond_clean + temporal-transfer supervision on occluded frames (+-2 rows)  -> contribution 1
  tts_couple  tts + pupil-iris coupling (iris-anchored pupil branch, gate, shape tie)    -> full method
  cond_couple cond_clean + coupling (no TTS)                                            -> coupling w/o real amodal targets
  tts_only    clean + TTS ellipse losses, no conditioned loss                           -> is conditioning needed?
TEST subjects are never loaded by this script unless --allow-test is given AND the frozen-protocol file exists.
Coordinates: native 640x480 px, 0-based pixel centres. Output grid 160x120, cell centre = 4*j + 1.5.
"""
import argparse, hashlib, json, math, os, time, traceback
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F
from torchvision.models import resnet34

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/cache/amodal_ire'
OUT = ROOT / 'research/amodal_occlusion_20261104'
ARMS = {
    'modal':       dict(modal=1, cond=0, clean=0, tts=0, couple=0),
    'cond':        dict(modal=0, cond=1, clean=0, tts=0, couple=0),
    'cond_clean':  dict(modal=0, cond=1, clean=1, tts=0, couple=0),
    'tts':         dict(modal=0, cond=1, clean=1, tts=1, couple=0),
    'tts_couple':  dict(modal=0, cond=1, clean=1, tts=1, couple=1),
    'cond_couple': dict(modal=0, cond=1, clean=1, tts=0, couple=1),
    'tts_only':    dict(modal=0, cond=0, clean=1, tts=1, couple=0),
}
CAT_NAMES = ['clean', 'mid', 'touch', 'state5', 'nopupil']
SAMPLE_P = np.array([0.30, 0.10, 0.30, 0.25, 0.05])
CFG = dict(steps=30000, batch=16, lr=2e-4, wd=1e-4, warmup=1000, eval_every=3000, tau=2.0, workers=6)
WAVE1 = ['cond', 'tts_couple', 'tts', 'cond_clean', 'modal']; WAVE2 = ['cond_couple', 'tts_only']

# ----------------------------------------------------------------------------- geometry helpers (numpy)
def to_param(e):
    """(cx,cy,a,b,theta) -> (cx,cy,rho,ex,ey) with rho=log sqrt(ab), eps=1-b/a, e=eps*(cos2t,sin2t)."""
    cx, cy, a, b, t = [float(v) for v in e]
    if a < b: a, b, t = b, a, t + math.pi / 2
    eps = 1 - b / max(a, 1e-6)
    return np.array([cx, cy, math.log(math.sqrt(max(a * b, 1e-6))), eps * math.cos(2 * t), eps * math.sin(2 * t)], np.float32)

def fit5(pts):
    (cx, cy), (w, h), ang = cv2.fitEllipse(np.asarray(pts, np.float32)); return np.array([cx, cy, w / 2, h / 2, math.radians(ang)], np.float32)

def category(state, margin):
    if state in (1, 2, 3, 4): return 4
    if state == 5: return 3
    if margin >= 8: return 0
    if margin >= 4: return 1
    return 2

# ----------------------------------------------------------------------------- data
class Frames(torch.utils.data.Dataset):
    def __init__(self, split, train):
        self.split, self.train = split, train
        m = np.load(DATA / f'{split}_meta.npz'); self.m = {k: m[k] for k in m.files}; self.ims = None
        self.cat = np.array([category(int(s), float(g) if np.isfinite(g) else -1e9) for s, g in zip(self.m['state'], self.m['margin'])], np.int64)
        has_lm = np.isfinite(self.m['landmarks']).all((1, 2))
        self.valid = (self.cat == 4) | has_lm   # state 0/5 frames without usable landmarks are never sampled
    def __len__(self): return len(self.cat)
    def _img(self, i):
        if self.ims is None: self.ims = np.load(DATA / f'{self.split}_images.npy', mmap_mode='r')
        return np.array(self.ims[i])
    def __getitem__(self, item):
        i, aug_seed = item if isinstance(item, tuple) else (item, -1)
        im = self._img(i); L = self.m['landmarks'][i].astype(np.float64); T = self.m['amodal_target'][i].astype(np.float64)
        st = int(self.m['state'][i]); cat = int(self.cat[i]); gap = int(self.m['target_gap'][i])
        A = np.eye(2); t = np.zeros(2); flip = False; rot = 0.0; sc = 1.0
        if self.train and aug_seed >= 0:
            r = np.random.default_rng(aug_seed)
            flip = r.random() < 0.5; sc = math.exp(r.uniform(math.log(0.85), math.log(1.15))); rot = math.radians(r.uniform(-10, 10)); tr = r.uniform(-40, 40, 2)
            F_ = np.array([[-1.0, 0], [0, 1]]) if flip else np.eye(2)
            R = sc * np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
            A = R @ F_; c0 = np.array([319.5, 239.5]); t = c0 - A @ c0 + tr
            gam = math.exp(r.uniform(math.log(0.7), math.log(1.4))); con = r.uniform(0.8, 1.2); bri = r.uniform(-20, 20)
            blur = r.random() < 0.2; noise = r.random() < 0.3; nseed = int(r.integers(1 << 30))
            # warp the 320x240 image with the equivalent input-space affine
            Ain = A; tin = (A @ np.array([0.5, 0.5]) + t - 0.5) / 2
            im = cv2.warpAffine(im, np.hstack([Ain, tin[:, None]]).astype(np.float32), (320, 240), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            x = im.astype(np.float32) / 255.0; x = np.power(np.clip(x, 0, 1), gam); x = (x - 0.5) * con + 0.5 + bri / 255.0
            if blur: x = cv2.GaussianBlur(x, (0, 0), 0.8)
            if noise: x = x + np.random.default_rng(nseed).normal(0, 0.02, x.shape).astype(np.float32)
            x = np.clip(x, 0, 1)
        else:
            x = im.astype(np.float32) / 255.0
        def tp(p): return p @ A.T + t
        def te(e):  # transform (cx,cy,a,b,theta)
            c = tp(e[None, :2])[0]; th = e[4]
            if flip: th = -th
            return np.array([c[0], c[1], e[2] * sc, e[3] * sc, th + rot])
        masks = np.zeros((3, 120, 160), np.float32); has_mask = 0.0
        modal_p = np.full(5, np.nan, np.float32); modal_i = np.full(5, np.nan, np.float32); amod = np.full(5, np.nan, np.float32)
        if cat < 4 and np.isfinite(L).all():
            Lt = tp(L)
            try:
                big = np.zeros((3, 480, 640), np.uint8); S = 8
                cv2.fillPoly(big[0], [np.round(Lt[0:12] * S).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
                ep = fit5(Lt[20:28]); modal_p = to_param(ep); modal_i = to_param(fit5(Lt[12:20]))
                cv2.ellipse(big[1], ((float(ep[0]), float(ep[1])), (float(2 * ep[2]), float(2 * ep[3])), math.degrees(ep[4])), 1, -1)
                cv2.fillPoly(big[2], [np.round(Lt[12:20] * S).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
                big[1] &= big[0]; big[2] &= big[0]
                for k in range(3): masks[k] = cv2.resize(big[k].astype(np.float32), (160, 120), interpolation=cv2.INTER_AREA)
                has_mask = 1.0
            except cv2.error:
                pass
            if np.isfinite(T).all(): amod = to_param(te(T))
        x = (x - 0.45) / 0.25
        return dict(x=torch.from_numpy(x[None].astype(np.float32)), masks=torch.from_numpy(masks), has_mask=torch.tensor(has_mask),
                    modal_p=torch.from_numpy(modal_p), modal_i=torch.from_numpy(modal_i), amod=torch.from_numpy(amod),
                    gap=torch.tensor(gap), cat=torch.tensor(cat), present=torch.tensor(float(cat < 4)), idx=torch.tensor(i))

class StreamSampler(torch.utils.data.Sampler):
    """Category-balanced index stream + per-sample augmentation seed; identical for all arms of a seed."""
    def __init__(self, ds, seed, n):
        self.n = n; r = np.random.default_rng(10_000 + seed); w = np.zeros(len(ds))
        for c in range(5):
            mk = (ds.cat == c) & ds.valid
            if mk.any(): w[mk] = SAMPLE_P[c] / mk.sum()
        w /= w.sum(); self.idx = r.choice(len(ds), n, p=w); self.aug = r.integers(0, 1 << 31, n)
    def __iter__(self):
        for i, s in zip(self.idx, self.aug): yield (int(i), int(s))
    def __len__(self): return self.n

# ----------------------------------------------------------------------------- model
class Up(torch.nn.Module):
    def __init__(self, a, b, out):
        super().__init__(); self.up = torch.nn.ConvTranspose2d(a, out, 2, 2)
        self.conv = torch.nn.Sequential(torch.nn.Conv2d(out + b, out, 3, padding=1), torch.nn.GroupNorm(8, out), torch.nn.SiLU(),
                                        torch.nn.Conv2d(out, out, 3, padding=1), torch.nn.GroupNorm(8, out), torch.nn.SiLU())
    def forward(self, x, s): return self.conv(torch.cat([self.up(x), s], 1))

class Net(torch.nn.Module):
    # per-structure dense maps: heat(1), rho(1), e(2), unc(2)  -> 6 ; coupling extra: delta(2), gate(1)
    def __init__(self, couple):
        super().__init__(); self.couple = couple
        r = resnet34(weights=None); r.load_state_dict(torch.load(ROOT / 'third_party/downloads/resnet34-b627a593.pth', weights_only=True))
        w = r.conv1.weight.data.sum(1, keepdim=True); r.conv1 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False); r.conv1.weight.data = w
        self.stem = torch.nn.Sequential(r.conv1, r.bn1, r.relu); self.pool = r.maxpool; self.layers = torch.nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.ups = torch.nn.ModuleList([Up(512, 256, 128), Up(128, 128, 96), Up(96, 64, 64), Up(64, 64, 32)])
        self.head = torch.nn.Sequential(torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(64, 3 + 12 + 3, 1))
        self.presence = torch.nn.Linear(512, 1)
        torch.nn.init.zeros_(self.head[-1].bias)
        gx = torch.arange(160) * 4 + 1.5; gy = torch.arange(120) * 4 + 1.5
        self.register_buffer('gx', gx.float(), persistent=False); self.register_buffer('gy', gy.float(), persistent=False)
    def pool_struct(self, maps, rho0):
        heat, rho, e, unc = maps[:, 0], maps[:, 1], maps[:, 2:4], maps[:, 4:6]
        w = heat.flatten(1).float().softmax(1).reshape_as(heat)
        cx = (w.sum(1) * self.gx).sum(1); cy = (w.sum(2) * self.gy).sum(1)
        pool = lambda m: (w[:, None] * m.float()).flatten(2).sum(2)
        r = pool(rho[:, None])[:, 0] + math.log(rho0); er = pool(e); e = 0.9 * er / torch.sqrt(1 + er.square().sum(1, keepdim=True))
        u = pool(unc)
        return torch.stack([cx, cy, r, e[:, 0], e[:, 1]], 1), u, w
    def forward(self, x):
        x = F.pad(x, (0, 0, 0, 16), mode='replicate'); s0 = self.stem(x); s1 = self.layers[0](self.pool(s0)); s2 = self.layers[1](s1); s3 = self.layers[2](s2); z = self.layers[3](s3)
        pres = self.presence(z.mean((2, 3)))[:, 0]
        for up, s in zip(self.ups, [s3, s2, s1, s0]): z = up(z, s)
        h = self.head(z[:, :, :120]).float()
        seg = h[:, 0:3]; P, up_, wp = self.pool_struct(h[:, 3:9], 25.0); I, _, wi = self.pool_struct(h[:, 9:15], 55.0)
        out = dict(seg=seg, pupil_direct=P, iris=I, unc=up_, presence=pres.float())
        if self.couple:
            delta = 15 * torch.tanh((wi[:, None] * h[:, 15:17]).flatten(2).sum(2)); g = torch.sigmoid((wp * h[:, 17]).flatten(1).sum(1) + 2.0)
            anchored = I[:, :2] + delta; c = g[:, None] * P[:, :2] + (1 - g[:, None]) * anchored
            out.update(pupil=torch.cat([c, P[:, 2:]], 1), pupil_anchored=torch.cat([anchored, P[:, 2:]], 1), gate=g, delta=delta)
        else:
            out['pupil'] = P
        return out

# ----------------------------------------------------------------------------- losses
def render(p, gx, gy, tau):
    """Differentiable soft ellipse mask on the 120x160 grid. p=(cx,cy,rho,ex,ey)."""
    cx, cy, rho, ex, ey = [p[:, k, None, None] for k in range(5)]
    eps = torch.sqrt(ex * ex + ey * ey + 1e-8).clamp(max=0.95); R2 = torch.exp(2 * rho)
    m = ((1 - eps) + 1 / (1 - eps)) / (2 * R2); n_over = -(2 - eps) / (2 * R2 * (1 - eps))
    q11 = m + n_over * ex; q22 = m - n_over * ex; q12 = n_over * ey
    dx = gx[None, None, :] - cx; dy = gy[None, :, None] - cy
    r = torch.sqrt((q11 * dx * dx + 2 * q12 * dx * dy + q22 * dy * dy).clamp_min(0) + 1e-8)
    return torch.sigmoid((1 - r) * torch.exp(rho) / tau)

def seg_loss(logit, target, w):
    b = F.binary_cross_entropy_with_logits(logit, target, reduction='none').mean((1, 2))
    p = torch.sigmoid(logit); d = 1 - (2 * (p * target).sum((1, 2)) + 1) / (p.sum((1, 2)) + target.sum((1, 2)) + 1)
    return ((b + d) * w).sum() / w.sum().clamp_min(1)

def cond_loss(prob_vis, target, w):
    pv = prob_vis.clamp(1e-4, 1 - 1e-4)
    b = F.binary_cross_entropy(pv, target, reduction='none').mean((1, 2))
    d = 1 - (2 * (pv * target).sum((1, 2)) + 1) / (pv.sum((1, 2)) + target.sum((1, 2)) + 1)
    return ((b + d) * w).sum() / w.sum().clamp_min(1)

def ell_loss(p, t, w):
    """p,t: (cx,cy,rho,ex,ey); per-sample weights w (0 where target absent)."""
    ok = torch.isfinite(t).all(1) & (w > 0); w = torch.where(ok, w, torch.zeros_like(w)); t = torch.nan_to_num(t)
    dc = torch.sqrt(((p[:, :2] - t[:, :2]) / 4).square().sum(1) + 1) - 1
    l = dc + 5 * (p[:, 2] - t[:, 2]).abs() + 2 * (p[:, 3:5] - t[:, 3:5]).abs().sum(1)
    return (l * w).sum() / w.sum().clamp_min(1), w

def losses(out, b, arm, tau, gx, gy):
    cfg = ARMS[arm]; L = {}
    hm = b['has_mask']; masks = b['masks']
    L['seg'] = sum(seg_loss(out['seg'][:, k], masks[:, k], hm) for k in range(3))
    L['presence'] = 0.2 * F.binary_cross_entropy_with_logits(out['presence'], b['present'])
    P = out['pupil']; tgt_w = torch.zeros_like(hm); tgt = torch.full_like(P, float('nan'))
    if cfg['modal']:
        L['modal_p'], _ = ell_loss(P, b['modal_p'], hm); L['modal_i'], _ = ell_loss(out['iris'], b['modal_i'], hm)
        tgt = b['modal_p']; tgt_w = hm
    if cfg['cond']:
        opening = masks[:, 0]
        L['cond_p'] = cond_loss(render(P, gx, gy, tau) * opening, masks[:, 1], hm)
        L['cond_i'] = cond_loss(render(out['iris'], gx, gy, tau) * opening, masks[:, 2], hm)
    gap = b['gap'].abs(); finite = torch.isfinite(b['amod']).all(1)
    w_clean = ((gap == 0) & finite & (b['cat'] == 0)).float() * cfg['clean']
    w_tts = ((gap > 0) & finite).float() * torch.where(gap == 1, 0.7, 0.5) * cfg['tts']
    wa = w_clean + w_tts
    if wa.sum() > 0:
        L['amodal'], used = ell_loss(P, b['amod'], wa)
        if cfg['couple']:
            L['amodal_aux'] = 0.5 * (ell_loss(out['pupil_direct'], b['amod'], wa)[0] + ell_loss(out['pupil_anchored'], b['amod'], wa)[0])
        tgt = torch.where((wa > 0)[:, None], b['amod'], tgt); tgt_w = torch.maximum(tgt_w, (wa > 0).float())
    if cfg['couple']:
        I = out['iris']; L['shape_tie'] = 0.1 * ((P[:, 3:5] - I[:, 3:5]).abs().sum(1) * hm).sum() / hm.sum().clamp_min(1)
        L['delta_reg'] = 1e-3 * (out['delta'].square().sum(1) / 100 * hm).sum() / hm.sum().clamp_min(1)
    # uncertainty heads: Laplace NLL on detached errors w.r.t. whatever target this arm uses
    ok = torch.isfinite(tgt).all(1) & (tgt_w > 0)
    if ok.any():
        t = torch.nan_to_num(tgt); ec = (P[:, :2] - t[:, :2]).norm(dim=1).detach(); ed = (P[:, 2] - t[:, 2]).abs().detach()
        ls_c, ls_d = out['unc'][:, 0], out['unc'][:, 1] - 3
        nll = (ls_c + ec / torch.exp(ls_c)) + (ls_d + ed / torch.exp(ls_d))
        L['unc'] = 0.1 * (nll * ok.float()).sum() / ok.float().sum()
    return L

# ----------------------------------------------------------------------------- evaluation
def val_subset(ds, per_cat=400, seed=123):
    r = np.random.default_rng(seed); keep = []
    for s in np.unique(ds.m['subject']):
        for c in range(4):
            mk = np.where((ds.m['subject'] == s) & (ds.cat == c) & ds.valid & np.isfinite(ds.m['amodal_target']).all(1))[0]
            keep += list(r.choice(mk, min(per_cat, len(mk)), replace=False))
        mk = np.where((ds.m['subject'] == s) & (ds.cat == 4))[0]; keep += list(r.choice(mk, min(100, len(mk)), replace=False))
    return np.sort(np.array(keep))

@torch.no_grad()
def predict(net, ds, idx, bs=64):
    net.eval(); rows = []
    for s in range(0, len(idx), bs):
        bt = [ds[int(i)] for i in idx[s:s + bs]]; x = torch.stack([t['x'] for t in bt]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16): o = net(x)
        rec = dict(pupil=o['pupil'].float().cpu().numpy(), iris=o['iris'].float().cpu().numpy(), unc=o['unc'].float().cpu().numpy(),
                   presence=torch.sigmoid(o['presence']).float().cpu().numpy())
        if 'gate' in o: rec['gate'] = o['gate'].float().cpu().numpy()
        rows.append(rec)
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}

def metrics(pred, ds, idx):
    tgt = np.stack([to_param(t) if np.isfinite(t).all() else np.full(5, np.nan, np.float32) for t in ds.m['amodal_target'][idx]])
    cat = ds.cat[idx]; sub = ds.m['subject'][idx]; P = pred['pupil']
    ce = np.linalg.norm(P[:, :2] - tgt[:, :2], axis=1); de = np.exp(P[:, 2] - tgt[:, 2]) - 1
    res = {}
    for c in range(4):
        per = {}
        for s in np.unique(sub):
            mk = (cat == c) & (sub == s) & np.isfinite(ce)
            if mk.sum() < 5: continue
            per[int(s)] = dict(n=int(mk.sum()), C2=float(np.mean(ce[mk] <= 2) * 100), C5=float(np.mean(ce[mk] <= 5) * 100), C10=float(np.mean(ce[mk] <= 10) * 100),
                               med=float(np.median(ce[mk])), absdiam=float(np.median(np.abs(de[mk])) * 100), diam_bias=float(np.median(de[mk]) * 100))
        if per: res[CAT_NAMES[c]] = dict(subjects=per, macro={k: float(np.mean([v[k] for v in per.values()])) for k in ['C2', 'C5', 'C10', 'med', 'absdiam', 'diam_bias']})
    mk4 = cat == 4
    if mk4.any(): res['nopupil_presence_mean'] = float(pred['presence'][mk4].mean())
    res['score'] = float(np.mean([res[c]['macro']['C5'] for c in ['clean', 'touch', 'state5'] if c in res]))
    return res

# ----------------------------------------------------------------------------- training
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''): h.update(blk)
    return h.hexdigest()

def lr_at(step, cfg):
    if step < cfg['warmup']: return cfg['lr'] * (step + 1) / cfg['warmup']
    q = (step - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup']); return 1e-6 + (cfg['lr'] - 1e-6) * 0.5 * (1 + math.cos(math.pi * q))

def train(arm, seed, cfg, tag=''):
    name = f'{arm}_s{seed}{tag}'; run = OUT / 'runs' / name; run.mkdir(parents=True, exist_ok=True)
    if (run / 'complete.json').exists(): print('skip', name, flush=True); return
    torch.manual_seed(seed); np.random.seed(seed); torch.backends.cudnn.benchmark = True
    tr = Frames('train', True); va = Frames('val', False); vidx = val_subset(va)
    net = Net(ARMS[arm]['couple']).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    step0 = 0; hist = []; best = (-1, None)
    if (run / 'resume.pt').exists():
        st = torch.load(run / 'resume.pt', weights_only=False); net.load_state_dict(st['net']); opt.load_state_dict(st['opt']); step0 = st['step']; hist = st['hist']; best = tuple(st['best'])
    sampler = StreamSampler(tr, seed, cfg['steps'] * cfg['batch'])
    sampler.idx = sampler.idx[step0 * cfg['batch']:]; sampler.aug = sampler.aug[step0 * cfg['batch']:]; sampler.n = len(sampler.idx)
    dl = torch.utils.data.DataLoader(tr, batch_size=cfg['batch'], sampler=sampler, num_workers=cfg['workers'], pin_memory=True, drop_last=True, persistent_workers=False, prefetch_factor=4)
    t0 = time.time(); net.train(); run_l = {}
    for step, b in enumerate(dl, start=step0):
        b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
        for g in opt.param_groups: g['lr'] = lr_at(step, cfg)
        with torch.autocast('cuda', dtype=torch.bfloat16): out = net(b['x'])
        L = losses(out, b, arm, cfg['tau'], net.gx, net.gy); tot = sum(L.values())
        if not torch.isfinite(tot): raise RuntimeError(f'non-finite loss at {step}: { {k: float(v) for k, v in L.items()} }')
        opt.zero_grad(set_to_none=True); tot.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        for k, v in L.items(): run_l[k] = run_l.get(k, 0) + float(v.detach())
        s1 = step + 1
        if s1 % 500 == 0:
            print(name, s1, {k: round(v / 500, 4) for k, v in run_l.items()}, f'{(time.time() - t0) / (s1 - step0):.3f}s/it', flush=True); run_l = {}
        if s1 % cfg['eval_every'] == 0 or s1 == cfg['steps']:
            pr = predict(net, va, vidx); mt = metrics(pr, va, vidx); hist.append(dict(step=s1, val=mt)); net.train()
            print(name, 'VAL', s1, {c: round(mt[c]['macro']['C5'], 2) for c in ['clean', 'touch', 'state5'] if c in mt}, 'score', round(mt['score'], 3), flush=True)
            if mt['score'] > best[0]: best = (mt['score'], s1); torch.save(net.state_dict(), run / 'best.pt'); np.savez_compressed(run / 'val_best_pred.npz', idx=vidx, **pr)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), step=s1, hist=hist, best=list(best)), run / 'resume.pt')
            (run / 'history.json').write_text(json.dumps(hist, indent=1), encoding='utf8')
        if s1 >= cfg['steps']: break
    torch.save(net.state_dict(), run / 'last.pt'); np.savez_compressed(run / 'val_last_pred.npz', idx=vidx, **predict(net, va, vidx))
    (run / 'complete.json').write_text(json.dumps(dict(arm=arm, seed=seed, cfg=cfg, best_score=best[0], best_step=best[1], seconds=time.time() - t0,
        code_sha256=sha(__file__), best_sha256=sha(run / 'best.pt'), last_sha256=sha(run / 'last.pt')), indent=1), encoding='utf8')
    (run / 'resume.pt').unlink(missing_ok=True)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--arms', nargs='+', default=WAVE1); ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--steps', type=int, default=CFG['steps']); ap.add_argument('--tag', default=''); ap.add_argument('--eval-every', type=int, default=CFG['eval_every'])
    a = ap.parse_args(); cfg = dict(CFG, steps=a.steps, eval_every=a.eval_every)
    for seed in a.seeds:
        for arm in a.arms:
            try: train(arm, seed, cfg, a.tag)
            except Exception: traceback.print_exc(); raise

if __name__ == '__main__':
    main()
