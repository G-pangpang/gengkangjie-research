"""Plan-1 pilot: scale-anchored, source-free, per-device self-adaptation of the author RITnet (development data only).

Protocol: research/adapt_pilot_20261125/试验协议.md (sha256 in 试验协议.sha256.txt), written before this code ran.
Labels are never read here (cohort helpers are called only for subject / sensor ids; the sweep frame set is the fixed
scale_sweep.eval_set used by every earlier sweep). Scoring is adapt_pilot_eval.py.

  python adapt_pilot.py smoke                     tiny run (2 devices x 48 images, 20 steps) -> OUT/smoke, prints memory/time
  python adapt_pilot.py pseudo  [--devices ...]   7-view outputs per image          -> OUT/pseudo/<device>.npz
  python adapt_pilot.py train   [--devices ...]   arms A1/A2 x folds 0/1            -> OUT/models, OUT/train_logs
  python adapt_pilot.py predict [--devices ...]   A0/A1/A2 single pass + D1 ms_seed -> OUT/pred/<device>.npz
  python adapt_pilot.py all     [--devices ...]
"""
import common
import sys, os, json, time, copy, argparse, hashlib, warnings
import numpy as np, cv2, torch
warnings.filterwarnings('ignore', 'All-NaN slice')
import mh_canon_v11 as V
from mh_canon import back, lb_params, inside
import phase0_predict as PP
import scale_sweep as S

OUT = common.ROOT / 'research' / 'adapt_pilot_20261125'
VW, VH = 640, 480
D_SRC = None                       # RITnet source scale (56.17), read from backbone_ritnet.source_scale
ZO = (0.35, 0.6, 1.7, 2.9, 4.9)    # seed-centred zooms (x s1) for the A2 pseudo-labels
MS_ZOOMS = (0.6, 1.7, 2.9, 4.9)    # ms_seed (D1), identical to the post hoc baseline definition
AGREE_CENTRE, AGREE_SIZE, R_BAND = 0.25, 1.25, (0.5, 2.0)
STEPS, BATCH, LR, SEED, BAND_PX, MIN_LABELS = 600, 8, 1e-4, 0, 3, 8
REAL = ['openeds', 'neepu', 'excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens', 'mrl01', 'mrl02', 'mrl03', 'popeye']
SWEEP = ['excuse_f0.35', 'excuse_f2.0', 'openeds_f0.35', 'openeds_f2.0']
DEVICES = REAL + SWEEP
HIST = ['excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens']


def code_sha():
    here = common.ROOT / 'experiments' / 'v2_geometry_consistency'
    return json.dumps({n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ['adapt_pilot.py', 'mh_canon_v11.py', 'mh_canon.py', 'backbone_ritnet.py', 'scale_sweep.py']})


# ----------------------------------------------------------------------------------------------------------- backbone
class Rit:
    """Author RITnet with the project's rit640 pipeline (same as backbone_ritnet.RITnet) on an arbitrary net; also returns
    the fitted ellipse angle. run/legacy return (found, pupilvalid, confidence, (cx, cy, a, b, angle))."""
    view_size = (VW, VH)

    def __init__(self, net, fd):
        self.net = net; self.fd = fd

    def prep(self, img):
        return self.fd.clahe.apply(cv2.LUT(img, self.fd.gamma))

    @torch.inference_mode()
    def infer(self, img):
        H, W = img.shape; assert H % 16 == 0 and W % 16 == 0, img.shape
        x = self.prep(img).astype(np.float32) / 255
        x = torch.from_numpy((x - .5) / .5)[None, None].to('cuda')
        logits = self.net(x); p = logits.softmax(1)[0, 3].cpu().numpy(); seg = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        binary = (seg == 3).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(binary, 8)
        none = (False, False, 0., np.full(5, np.nan))
        if n < 2: return none
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); mask = (lab == k).astype(np.uint8)
        conf = float(p[mask > 0].mean())
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)
        if len(c) < 5: return (False, False, conf, np.full(5, np.nan))
        (cx, cy), (a, b), ang = cv2.fitEllipse(c)
        ok = np.isfinite([cx, cy, a, b]).all() and 0 <= cx < W and 0 <= cy < H and 2 < min(a, b) <= max(a, b) < max(W, H)
        return (bool(ok), bool(ok), conf, np.array([cx, cy, a, b, ang], np.float64) if ok else np.full(5, np.nan))

    def run(self, view):
        return self.infer(view)

    @staticmethod
    def canvas_params(H, W):
        s = min(VW / W, VH / H); w, h = max(1, round(W * s)), max(1, round(H * s))
        return s, w, h, (VW - w) // 2, (VH - h) // 2

    def canvas(self, im):
        H, W = im.shape; s, w, h, x0, y0 = self.canvas_params(H, W)
        c = np.zeros((VH, VW), np.uint8)
        c[y0:y0 + h, x0:x0 + w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
        return c

    def legacy(self, im):
        H, W = im.shape; s, w, h, x0, y0 = self.canvas_params(H, W)
        f, p, c, e = self.infer(self.canvas(im))
        if p:
            e = e.copy(); e[0] = (e[0] - x0 + .5) * W / w - .5; e[1] = (e[1] - y0 + .5) * H / h - .5; e[2:4] = e[2:4] * np.sqrt(W / w * H / h)
        return f, p, c, e


def base_model():
    from deep_pupil_probe import FrozenDetector
    import backbone_ritnet as BR
    global D_SRC
    fd = FrozenDetector('ritnet'); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    D_SRC = float(BR.source_scale()['median'])
    return fd


def view(b, im, s, c, fill):
    H, W = im.shape; ux, uy = V.crop_origin(H, W, c, s, VW, VH)
    f, p, conf, e = b.run(V.make_view(im, s, ux, uy, VW, VH, fill))
    if p and np.isfinite(e[:4]).all():
        e5 = np.r_[back(e[:4], s, s, ux, uy, VW), e[4]]; ok = bool(inside(e5[:2], H, W))
    else:
        e5 = np.full(5, np.nan); ok = False
    return bool(f), ok, float(conf), e5


def seven_views(b, im):
    """H0, H1, seed-centred zooms ZO (floor 0.35 s1; zoom-out views filled with the median grey, as v1.1)."""
    H, W = im.shape; fill = float(np.median(im)); centre = np.array([(W - 1) / 2, (H - 1) / 2]); s1 = lb_params(H, W, VW, VH)[0]
    F = np.zeros(7, bool); OK = np.zeros(7, bool); C = np.full(7, np.nan); E = np.full((7, 5), np.nan); SC = np.full(7, np.nan)
    f0, p0, c0, e0 = b.legacy(im); ok0 = bool(p0) and np.isfinite(e0[:4]).all() and inside(e0[:2], H, W)
    F[0], OK[0], C[0], SC[0] = f0, ok0, c0, s1
    if ok0: E[0] = e0
    F[1], OK[1], C[1], E[1] = view(b, im, s1, centre, None); SC[1] = s1
    seed = E[1, :2] if OK[1] else (E[0, :2] if OK[0] else centre)
    for j, z in enumerate(ZO):
        s = float(np.clip(z * s1, 0.35 * s1, max(6.0, s1)))
        F[2 + j], OK[2 + j], C[2 + j], E[2 + j] = view(b, im, s, seed, fill if s < s1 * (1 - 1e-9) else None); SC[2 + j] = s
    return F, OK, C, E, SC


def ms_seed(b, im):
    """D1: identical to scale_baselines.Generic ms_seed (H0, H1, seed-centred MS_ZOOMS with floor 0.5 s1; max confidence)."""
    H, W = im.shape; fill = float(np.median(im)); centre = np.array([(W - 1) / 2, (H - 1) / 2]); s1 = lb_params(H, W, VW, VH)[0]
    f0, p0, c0, e0 = b.legacy(im); ok0 = bool(p0) and np.isfinite(e0[:4]).all() and inside(e0[:2], H, W)
    f1, ok1, c1, e1 = view(b, im, s1, centre, None)
    cands = ([(c0, e0)] if ok0 else []) + ([(c1, e1)] if ok1 else [])
    seed = e1[:2] if ok1 else (e0[:2] if ok0 else centre)
    for z in MS_ZOOMS:
        s = float(np.clip(z * s1, 0.5 * s1, max(6.0, s1))); _, ok, conf, e = view(b, im, s, seed, fill if s < s1 * (1 - 1e-9) else None)
        if ok: cands.append((conf, e))
    if not cands: return bool(f0 or f1), np.full(2, np.nan)
    k = int(np.argmax([c for c, _ in cands])); return bool(f0 or f1), cands[k][1][:2]


# ------------------------------------------------------------------------------------------------------------- data
def load_device(dev):
    """Images, group ids (subject / recording; index halves where none exist) and source (dataset, index) per image."""
    import phase0_eval as E
    ims, groups, src = [], [], []
    if dev in SWEEP:
        ds, k = dev.split('_f'); k = float(k); idx = S.eval_set(ds); want = set(idx.tolist()); n = len(idx)
        sub = E.R.V.cohort(ds)[1] if ds != 'openeds' else None; pos = {int(i): j for j, i in enumerate(idx)}
        for i, im in enumerate(PP.frames(ds)):
            if i not in want: continue
            x, _ = S.transform(im, np.zeros(2), 'fov', k); ims.append(x); src.append((ds, i))
            groups.append(sub[i] if sub is not None else ('h0' if pos[i] < n / 2 else 'h1'))
            if len(ims) >= n: break
    elif dev.startswith('mrl'):
        s = dev[3:]; _, sub_open, sensor_open = E.R.V.cohort('mrl')
        for i, im in enumerate(PP.frames('mrl')):
            if i % 3 == 0 and sensor_open[i] == s: ims.append(im); groups.append(sub_open[i]); src.append(('mrl', i))
        sen, subc = E.closed_meta()
        for i, im in enumerate(PP.frames('closed')):
            if sen[i] == s: ims.append(im); groups.append(subc[i]); src.append(('closed', i))
    else:
        ds = {'neepu': 'neepu_halves'}.get(dev, dev); frames = list(PP.frames(ds)); n = len(frames)
        if dev in HIST: g = E.R.V.cohort(ds)[1]
        elif dev == 'neepu': g = np.array([r['person'] for r in E.neepu_rows()])
        else: g = np.array(['h0' if i < n / 2 else 'h1' for i in range(n)])
        for i, im in enumerate(frames): ims.append(im); groups.append(g[i]); src.append((ds, i))
    groups = np.array(groups).astype(str); u = sorted(set(groups.tolist())); fold = np.array([u.index(x) % 2 for x in groups])
    return ims, groups, fold, src


# ------------------------------------------------------------------------------------------------------- pseudo-labels
def select_a2(ok, conf, E, SC):
    """Scale-anchored consensus label: the most-supported view's agreeing group, its member closest to the training scale."""
    D = np.nanmax(E[:, 2:4], 1); r = D * SC / D_SRC; n = len(ok); A = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(n):
            if ok[i] and ok[j]:
                dc = np.linalg.norm(E[i, :2] - E[j, :2]); A[i, j] = dc <= AGREE_CENTRE * (D[i] + D[j]) / 2 and abs(np.log(D[i] / D[j])) <= np.log(AGREE_SIZE)
    sup = A.sum(1)
    if sup.max() < 2: return None, -1
    key = np.where(ok, sup + np.nan_to_num(conf, nan=0.) * 1e-3, -1); k = int(np.argmax(key))
    mem = np.where(A[k])[0]; m = int(mem[np.argmin(np.abs(np.log(r[mem])))])
    if not (R_BAND[0] <= r[m] <= R_BAND[1]): return None, -1
    return E[m], m


def labels(z, fold_k):
    """Pseudo-labels for the images of one fold: dict arm -> (indices, ellipses)."""
    ix = np.where(z['fold'] == fold_k)[0]; a2i, a2e, a2v = [], [], []
    for i in ix:
        e, m = select_a2(z['ok'][i], z['conf'][i], z['ell'][i], z['sc'][i])
        if e is not None: a2i.append(i); a2e.append(e); a2v.append(m)
    K = len(a2i)
    h0 = [i for i in ix if z['f'][i, 0] and z['ok'][i, 0]]
    h0 = sorted(h0, key=lambda i: -z['conf'][i, 0])[:K]
    return {'A2': (np.array(a2i, int), np.array(a2e).reshape(-1, 5), np.array(a2v, int)), 'A1': (np.array(h0, int), z['ell'][h0, 0].reshape(-1, 5), np.zeros(len(h0), int))}


def mask_canvas(shape, e):
    """Target on the rit640 canvas: 1 pupil core, 0 background, 255 ignore band (+-BAND_PX canvas px around the boundary)."""
    H, W = shape; s, w, h, x0, y0 = Rit.canvas_params(H, W); sx, sy = w / W, h / H; k = np.sqrt(sx * sy)
    cx, cy = (e[0] + .5) * sx - .5 + x0, (e[1] + .5) * sy - .5 + y0; a, b = e[2] * k / 2, e[3] * k / 2
    sh = 16; ctr = (int(round(cx * sh)), int(round(cy * sh)))
    outer = np.zeros((VH, VW), np.uint8); core = np.zeros((VH, VW), np.uint8)
    cv2.ellipse(outer, ctr, (int(round((a + BAND_PX) * sh)), int(round((b + BAND_PX) * sh))), float(e[4]), 0, 360, 1, -1, cv2.LINE_8, 4)
    cv2.ellipse(core, ctr, (int(round(max(a - BAND_PX, 1.) * sh)), int(round(max(b - BAND_PX, 1.) * sh))), float(e[4]), 0, 360, 1, -1, cv2.LINE_8, 4)
    m = np.zeros((VH, VW), np.uint8); m[outer > 0] = 255; m[core > 0] = 1
    return m


# ------------------------------------------------------------------------------------------------------------ stages
def pseudo_job(fd, dev, limit=None, out=None):
    dest = (out or OUT) / 'pseudo' / f'{dev}.npz'
    if dest.exists() and not limit: return dest
    dest.parent.mkdir(parents=True, exist_ok=True); b = Rit(fd.net.eval(), fd)
    ims, groups, fold, src = load_device(dev)
    if limit: ims, groups, src = ims[:limit], groups[:limit], src[:limit]; fold = np.arange(limit) % 2   # smoke only: both folds populated
    acc = {k: [] for k in ['f', 'ok', 'conf', 'ell', 'sc']}; t = time.time()
    for n, im in enumerate(ims):
        for k, v in zip(acc, seven_views(b, im)): acc[k].append(v)
        if (n + 1) % 1000 == 0: print('PSEUDO', dev, n + 1, len(ims), round(time.time() - t), flush=True)
    np.savez_compressed(dest, groups=groups, fold=fold, src_ds=np.array([s[0] for s in src]), src_idx=np.array([s[1] for s in src]),
                        shapes=np.array([im.shape for im in ims]), seconds=time.time() - t, d_src=D_SRC, zooms=np.array(ZO), code_sha256=code_sha(),
                        **{k: np.array(v) for k, v in acc.items()})
    print('PSEUDO_DONE', dev, len(ims), round(time.time() - t), flush=True); return dest


def train_one(fd, ims, shapes, idx, ells, steps, tag, out):
    b = Rit(fd.net, fd); canv = np.stack([b.prep(b.canvas(ims[i])) for i in idx]); masks = np.stack([mask_canvas(shapes[i], e) for i, e in zip(idx, ells)])
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    # eval mode during fine-tuning: BN running statistics frozen, dropout off (train-mode BN collapsed the original net on the
    # smoke batch: loss 1.47 -> 7.08, IoU 0.64 -> 0.15; deviation recorded in 试验记录.md). bf16 autocast for speed (training only).
    net = copy.deepcopy(fd.net).eval()
    for p in net.parameters(): p.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=LR); losses = []; t = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        ix = rng.integers(0, len(canv), BATCH); flip = rng.random(BATCH) < .5
        x = canv[ix]; y = masks[ix]; x[flip] = x[flip][:, :, ::-1]; y[flip] = y[flip][:, :, ::-1]
        xt = torch.from_numpy(np.ascontiguousarray(x)).to('cuda').float().div(255).sub(.5).div(.5)[:, None]
        yt = torch.from_numpy(np.ascontiguousarray(y)).to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = net(xt)
        logp = logits.float().log_softmax(1); lp = logp[:, 3]; ln = torch.logsumexp(logp[:, :3], 1)
        pos = (yt == 1).float(); neg = (yt == 0).float()
        loss = (-.5 * (lp * pos).sum((1, 2)) / pos.sum((1, 2)).clamp(min=1) - .5 * (ln * neg).sum((1, 2)) / neg.sum((1, 2)).clamp(min=1)).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.item())
    net.eval(); state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save(state, out / 'models' / f'{tag}.pt')
    log = dict(tag=tag, n_labels=int(len(idx)), steps=steps, batch=BATCH, lr=LR, bn='eval (frozen running stats), dropout off', precision='bf16 autocast forward, fp32 loss/weights',
               seconds=time.time() - t, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
               loss_first50=float(np.mean(losses[:50])), loss_last50=float(np.mean(losses[-50:])), loss=losses[::10], code_sha256=code_sha())
    common.dump(out / 'train_logs' / f'{tag}.json', log); print('TRAINED', tag, log['n_labels'], round(log['seconds']), 'peak MB', round(log['peak_gpu_mb']), flush=True)
    del net, opt; torch.cuda.empty_cache(); return log


def train_job(fd, dev, steps=STEPS, limit=None, out=None):
    out = out or OUT; (out / 'models').mkdir(parents=True, exist_ok=True); (out / 'train_logs').mkdir(parents=True, exist_ok=True)
    tags = [f'{dev}_{arm}_f{k}' for arm in ('A1', 'A2') for k in (0, 1)]
    if not limit and all((out / 'train_logs' / f'{t}.json').exists() for t in tags): return
    z = dict(np.load(out / 'pseudo' / f'{dev}.npz')); ims = load_device(dev)[0]
    if limit: ims = ims[:limit]
    for k in (0, 1):
        L = labels(z, k)
        common.dump(out / 'train_logs' / f'{dev}_labels_f{k}.json', {arm: dict(n=int(len(v[0])), idx=v[0].tolist(), view=v[2].tolist(), ell=v[1].tolist()) for arm, v in L.items()})
        for arm in ('A1', 'A2'):
            tag = f'{dev}_{arm}_f{k}'
            if (out / 'train_logs' / f'{tag}.json').exists() and not limit: continue
            idx, ells, _ = L[arm]
            if len(idx) < MIN_LABELS:
                common.dump(out / 'train_logs' / f'{tag}.json', dict(tag=tag, n_labels=int(len(idx)), skipped=True, note=f'fewer than {MIN_LABELS} pseudo-labels: predictions of this fold use A0'))
                print('SKIPPED', tag, len(idx), flush=True); continue
            train_one(fd, ims, z['shapes'], idx, ells, steps, tag, out)


def predict_job(fd, dev, limit=None, out=None):
    out = out or OUT; dest = out / 'pred' / f'{dev}.npz'
    if dest.exists() and not limit: return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(out / 'pseudo' / f'{dev}.npz')); ims = load_device(dev)[0]
    if limit: ims = ims[:limit]
    n = len(ims); res = {'A0__found': z['f'][:, 0], 'A0__centre': np.where(z['ok'][:, :1], z['ell'][:, 0, :2], np.nan)}
    for arm in ('A1', 'A2', 'D1'):
        res[f'{arm}__found'] = np.zeros(n, bool); res[f'{arm}__centre'] = np.full((n, 2), np.nan); res[f'{arm}__model_fold'] = np.full(n, -1)
    t = time.time()
    for k in (0, 1):
        ix = np.where(z['fold'] == k)[0]
        for arm in ('A1', 'A2'):
            tag = f'{dev}_{arm}_f{1 - k}'; f = out / 'models' / f'{tag}.pt'
            net = copy.deepcopy(fd.net)
            if f.exists(): net.load_state_dict(torch.load(f, weights_only=True)); mf = 1 - k
            else: mf = -1                                    # skipped fold (too few labels): original weights
            net.eval(); b = Rit(net, fd)
            for i in ix:
                fo, p, c, e = b.legacy(ims[i]); ok = bool(p) and np.isfinite(e[:4]).all() and inside(e[:2], *ims[i].shape)
                res[f'{arm}__found'][i] = fo; res[f'{arm}__centre'][i] = e[:2] if ok else np.nan; res[f'{arm}__model_fold'][i] = mf
                if arm == 'A2':
                    fd1, c1 = ms_seed(b, ims[i]); res['D1__found'][i] = fd1; res['D1__centre'][i] = c1; res['D1__model_fold'][i] = mf
            del net; torch.cuda.empty_cache()
    np.savez_compressed(dest, fold=z['fold'], src_ds=z['src_ds'], src_idx=z['src_idx'], shapes=z['shapes'], seconds=time.time() - t, code_sha256=code_sha(), **res)
    print('PRED_DONE', dev, n, round(time.time() - t), flush=True); return dest


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['smoke', 'pseudo', 'train', 'predict', 'all'])
    ap.add_argument('--devices', nargs='*'); ap.add_argument('--threads', type=int, default=4); a = ap.parse_args()
    torch.set_num_threads(a.threads); cv2.setNumThreads(1)
    print('TORCH', torch.__version__, torch.cuda.get_device_name(0), 'threads', a.threads, flush=True)
    fd = base_model(); devs = a.devices or DEVICES
    if a.cmd == 'smoke':
        sm = OUT / 'smoke'
        for dev in ['excuse', 'mrl01']:
            pseudo_job(fd, dev, limit=48, out=sm); train_job(fd, dev, steps=20, limit=48, out=sm); predict_job(fd, dev, limit=48, out=sm)
        print('SMOKE_DONE', flush=True); return
    for dev in devs:
        if a.cmd in ('pseudo', 'all'): pseudo_job(fd, dev)
        if a.cmd in ('train', 'all'): train_job(fd, dev)
        if a.cmd in ('predict', 'all'): predict_job(fd, dev)
    print('ADAPT_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
