"""Training-side pilot (2026-11-26): scale-randomised fine-tuning of the author RITnet on development data only.

Protocol: research/scale_train_pilot_20261126/试验协议.md (sha256 in 试验协议.sha256.txt), written before this code ran.
Training labels: OpenEDS-2019 validation masks with index % 4 != 0. No other label is read here; scoring is strain_eval.py.

  python strain.py smoke                 tiny run -> OUT/smoke (alignment check, QA montage, 30 steps per arm, few predictions)
  python strain.py train  [--arms ...]   T0 / Ts / Tsp                -> OUT/models, OUT/train_logs
  python strain.py predict               orig / T0 / Ts / Tsp x P1 / P2 / MS on dev sets and the FOV sweep -> OUT/{dev,sweep}
"""
import common
import json, time, copy, argparse, hashlib
import numpy as np, cv2, torch
import torch.nn.functional as F
import adapt_pilot as AP
from mh_canon import lb_params, inside
import phase0_predict as PP
import scale_sweep as S

OUT = common.ROOT / 'research' / 'scale_train_pilot_20261126'
OE = common.ROOT / 'research' / 'p1_confirmation_20261103' / 'openeds'
VW, VH = 640, 480
STEPS, BATCH, LR, SEED = 6000, 8, 1e-4, 0
R_RANGE, S_CLIP, P_ON_PUPIL, POS_BAND = (0.15, 3.0), (0.12, 6.0), 0.9, (0.05, 0.95)
ARMS = ['T0', 'Ts', 'Tsp']; MODELS = ['orig'] + ARMS; METHODS = ['P1', 'P2', 'MS']
DEV = ['openeds', 'neepu_halves', 'popeye', 'closed', 'excuse', 'else', 'meye', 'itmo', 'meyelens', 'pupilnet', 'mrl']
MRL_STRIDE = 3


def code_sha():
    here = common.ROOT / 'experiments' / 'v2_geometry_consistency'
    return json.dumps({n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ['strain.py', 'adapt_pilot.py', 'mh_canon_v11.py', 'mh_canon.py', 'backbone_ritnet.py', 'scale_sweep.py']})


# ------------------------------------------------------------------------------------------------------------- data
def pool(limit=None):
    """OpenEDS-2019 validation images with index % 4 != 0: images, 4-class masks, mask-centroid centres, equivalent diameters."""
    recs = json.loads((OE / 'inputs.json').read_text(encoding='utf8'))['records']; ref = np.load(OE / 'references.npz')
    assert len(recs) == len(ref['ids']) and all(int(r['id']) == int(i) for r, i in zip(recs, ref['ids']))
    ims, lbs, idx = [], [], []
    for i, r in enumerate(recs):
        if i % 4 == 0: continue
        ims.append(cv2.imdecode(np.fromfile(str(OE / r['images']['file']), np.uint8), 0)); lbs.append(np.load(OE / r['labels']['file'])); idx.append(i)
        if limit and len(idx) >= limit: break
    idx = np.array(idx); D = 2 * np.sqrt(np.maximum(ref['pupil_area'][idx], 0) / np.pi); c = ref['centers'][idx].astype(float)
    return ims, lbs, idx, c, D


def warp(im, s, u0x, u0y, interp, border, value):
    """View pixel = s * (x + .5 - u0) - .5 (same convention as phase0_predict.make_view); INTER_AREA pre-shrink when s < 0.75."""
    src = im; kx = ky = 1.0
    if s < 0.75 and interp != cv2.INTER_NEAREST:
        H, W = im.shape; nw, nh = max(1, int(round(W * s))), max(1, int(round(H * s)))
        src = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA); kx, ky = nw / W, nh / H
    ax, ay = s / kx, s / ky
    M = np.array([[ax, 0, ax * (.5 - u0x * kx) - .5], [0, ay, ay * (.5 - u0y * ky) - .5]], np.float64)
    return cv2.warpAffine(src, M, (VW, VH), flags=interp, borderMode=border, borderValue=value)


def photometric(rng, x):
    x = x.astype(np.float32); x = 255 * (x / 255) ** float(np.exp(rng.uniform(np.log(.5), np.log(2.))))
    m = x.mean(); x = (x - m) * rng.uniform(.6, 1.4) + m + rng.uniform(-25, 25)
    if rng.random() < .5:
        sg = rng.uniform(0, 2.)
        if sg > .1: x = cv2.GaussianBlur(x, (0, 0), sg)
    if rng.random() < .5: x = x + rng.normal(0, rng.uniform(0, 8.), x.shape).astype(np.float32)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def sample(rng, arm, im, lb, c, D, d_med, d_src):
    """One training view (uint8 640x480, before the inference preprocessing) and its label map (255 = ignore); also the
    view transform (s, u0x, u0y) for the alignment check (None for T0)."""
    H, W = im.shape
    if arm == 'T0':
        s, w, h, x0, y0 = AP.Rit.canvas_params(H, W)
        x = np.zeros((VH, VW), np.uint8); x[y0:y0 + h, x0:x0 + w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
        y = np.zeros((VH, VW), np.uint8); y[y0:y0 + h, x0:x0 + w] = cv2.resize(lb, (w, h), interpolation=cv2.INTER_NEAREST); tf = None
    else:
        has = D > 0 and np.isfinite(c).all()
        r = float(np.exp(rng.uniform(np.log(R_RANGE[0]), np.log(R_RANGE[1])))); s = float(np.clip(r * d_src / (D if has else d_med), *S_CLIP))
        cw, ch = VW / s, VH / s
        if has and rng.random() < P_ON_PUPIL:
            u, v = rng.uniform(*POS_BAND, 2); u0x, u0y = c[0] + .5 - u * cw, c[1] + .5 - v * ch
        else:
            u0x, u0y = rng.uniform(0, W) - cw / 2, rng.uniform(0, H) - ch / 2
        fill = int(rng.integers(3))                    # 0 black, 1 image median, 2 replicate border
        if fill == 2:
            x = warp(im, s, u0x, u0y, cv2.INTER_LINEAR, cv2.BORDER_REPLICATE, 0); y = warp(lb, s, u0x, u0y, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT, 255)
        else:
            x = warp(im, s, u0x, u0y, cv2.INTER_LINEAR, cv2.BORDER_CONSTANT, 0 if fill == 0 else int(np.median(im))); y = warp(lb, s, u0x, u0y, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT, 0)
        if arm == 'Tsp': x = photometric(rng, x)
        tf = (s, u0x, u0y)
    if rng.random() < .5: x = np.ascontiguousarray(x[:, ::-1]); y = np.ascontiguousarray(y[:, ::-1]); tf = None if tf is None else tf + ('flip',)
    return x, y, tf


# --------------------------------------------------------------------------------------------------------- training
def train(fd, arm, data, steps, out, d_src):
    ims, lbs, idx, c, D = data; d_med = float(np.median(D[D > 0])); b = AP.Rit(fd.net, fd)
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    net = copy.deepcopy(fd.net).eval()                 # BN running statistics frozen, dropout off (as in the adaptation pilots)
    for p in net.parameters(): p.requires_grad_(True)
    opt = torch.optim.Adam(net.parameters(), lr=LR); losses = []; t = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(steps):
        ix = rng.integers(0, len(ims), BATCH); xs, ys = [], []
        for i in ix:
            x, y, _ = sample(rng, arm, ims[i], lbs[i], c[i], D[i], d_med, d_src); xs.append(b.prep(x)); ys.append(y)
        xt = torch.from_numpy(np.stack(xs)).to('cuda').float().div(255).sub(.5).div(.5)[:, None]; yt = torch.from_numpy(np.stack(ys)).to('cuda').long()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = net(xt)
        logp = logits.float().log_softmax(1); ce = F.nll_loss(logp, yt, ignore_index=255)
        lp = logp[:, 3]; ln = torch.logsumexp(logp[:, :3], 1); pos = (yt == 3).float(); neg = ((yt != 3) & (yt != 255)).float()
        haspos = (pos.sum((1, 2)) > 0).float()
        bal = (-.5 * haspos * (lp * pos).sum((1, 2)) / pos.sum((1, 2)).clamp(min=1) - .5 * (ln * neg).sum((1, 2)) / neg.sum((1, 2)).clamp(min=1)).mean()
        loss = ce + .5 * bal
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(loss.item())
        if (step + 1) % 500 == 0: print('TRAIN', arm, step + 1, steps, round(float(np.mean(losses[-500:])), 4), round(time.time() - t), flush=True)
    net.eval(); (out / 'models').mkdir(parents=True, exist_ok=True); (out / 'train_logs').mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out / 'models' / f'{arm}.pt')
    log = dict(arm=arm, n_images=len(ims), steps=steps, batch=BATCH, lr=LR, seed=SEED, bn='eval (frozen running stats), dropout off', precision='bf16 autocast forward, fp32 loss/weights',
               loss='4-class CE (ignore 255) + 0.5 x balanced pupil/non-pupil log loss', seconds=time.time() - t, peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20,
               loss_first100=float(np.mean(losses[:100])), loss_last100=float(np.mean(losses[-100:])), loss_curve=losses[::20], d_src=d_src, d_med=d_med,
               model_sha256=hashlib.sha256((out / 'models' / f'{arm}.pt').read_bytes()).hexdigest(), code_sha256=code_sha())
    common.dump(out / 'train_logs' / f'{arm}.json', log)
    print('TRAINED', arm, round(log['seconds']), 'loss', round(log['loss_first100'], 4), '->', round(log['loss_last100'], 4), 'peak MB', round(log['peak_gpu_mb']), flush=True)
    del net, opt; torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------------- prediction
def load_models(fd, out):
    B = {'orig': AP.Rit(fd.net.eval(), fd)}
    for arm in ARMS:
        net = copy.deepcopy(fd.net); net.load_state_dict(torch.load(out / 'models' / f'{arm}.pt', weights_only=True)); B[arm] = AP.Rit(net.eval(), fd)
    return B


def run_methods(b, im, d_src):
    """P1 = legacy single pass; P2 = P1 + one view centred on the P1 estimate at s = d_src / D_hat; MS = ms_seed (adapt_pilot definition).
    Returns {method: (found, centre)} and the P2 view scale relative to the letterbox scale (nan when P1 gave no estimate)."""
    H, W = im.shape; fill = float(np.median(im)); s1 = lb_params(H, W, VW, VH)[0]; nan2 = np.full(2, np.nan)
    f0, p0, c0, e0 = b.legacy(im); ok0 = bool(p0) and np.isfinite(e0[:4]).all() and bool(inside(e0[:2], H, W))
    res = {'P1': (bool(f0), e0[:2].copy() if ok0 else nan2)}; z2 = np.nan
    if ok0:
        s = float(np.clip(d_src / float(np.max(e0[2:4])), 0.35 * s1, max(6.0, s1))); z2 = s / s1
        _, ok, _, e = AP.view(b, im, s, e0[:2], fill if s < s1 * (1 - 1e-9) else None)
        res['P2'] = (bool(f0), e[:2].copy() if ok else e0[:2].copy())
    else:
        res['P2'] = (bool(f0), nan2)
    res['MS'] = AP.ms_seed(b, im)
    return res, z2


def pack(rows, zs):
    out = {}
    for m in MODELS:
        for k in METHODS:
            out[f'{m}_{k}__found'] = np.array([r[m][k][0] for r in rows], bool); out[f'{m}_{k}__centre'] = np.array([np.asarray(r[m][k][1], np.float64) for r in rows])
        out[f'{m}__p2_zoom'] = np.array([z[m] for z in zs], np.float64)
    return out


def dev_job(B, d_src, ds, out, limit=None):
    dest = out / 'dev' / f'{ds}.npz'
    if dest.exists() and not limit: return dest
    dest.parent.mkdir(parents=True, exist_ok=True); rows, zs, idx, shapes = [], [], [], []; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if limit is not None and len(idx) >= limit: break
        if ds == 'mrl' and i % MRL_STRIDE: continue
        r = {m: run_methods(B[m], im, d_src) for m in MODELS}
        rows.append({m: r[m][0] for m in MODELS}); zs.append({m: r[m][1] for m in MODELS}); idx.append(i); shapes.append(im.shape)
        if len(idx) % 500 == 0: print('PRED', ds, len(idx), round(time.time() - t), flush=True)
    np.savez_compressed(dest, idx=np.array(idx), shapes=np.array(shapes), seconds=time.time() - t, d_src=d_src, code_sha256=code_sha(), **pack(rows, zs))
    print('PRED_DONE', ds, len(idx), round(time.time() - t), flush=True); return dest


def sweep_job(B, d_src, ds, out, limit=None):
    dest = out / 'sweep' / f'{ds}.npz'
    if dest.exists() and not limit: return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    idx = S.eval_set(ds); idx = idx[:limit] if limit else idx; want = set(idx.tolist()); c, _, _ = S.gt_native(ds); conds = [(a, k) for a, k in S.CONDS if a == 'fov']
    rows, zs, gts = [], [], []; n = 0; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if i not in want: continue
        for kind, k in conds:
            x, g = S.transform(im, c[i], kind, k); r = {m: run_methods(B[m], x, d_src) for m in MODELS}
            rows.append({m: r[m][0] for m in MODELS}); zs.append({m: r[m][1] for m in MODELS}); gts.append(g)
        n += 1
        if n % 100 == 0: print('SWEEP', ds, n, len(idx), round(time.time() - t), flush=True)
        if n >= len(idx): break
    arr = {k: v.reshape(len(idx), len(conds), *v.shape[1:]) for k, v in pack(rows, zs).items()}
    np.savez_compressed(dest, idx=idx, conds=np.array([f'{a}{k}' for a, k in conds]), gt=np.array(gts).reshape(len(idx), len(conds), 2), seconds=time.time() - t,
                        d_src=d_src, code_sha256=code_sha(), **arr)
    print('SWEEP_DONE', ds, round(time.time() - t), flush=True); return dest


# ------------------------------------------------------------------------------------------------------------ smoke
def smoke(fd, d_src):
    sm = OUT / 'smoke'; sm.mkdir(parents=True, exist_ok=True); data = pool(limit=64); ims, lbs, idx, c, D = data
    for j, im in enumerate(PP.frames('openeds')):      # PP.frames('openeds') follows the inputs.json record order
        if j >= 6: break
        if j % 4: assert np.array_equal(im, ims[list(idx).index(j)]), j
    rng = np.random.default_rng(1); d_med = float(np.median(D[D > 0])); dev = []; tiles = []; rs = []
    for n in range(400):
        i = int(rng.integers(len(ims))); x, y, tf = sample(rng, 'Ts', ims[i], lbs[i], c[i], D[i], d_med, d_src); m = y == 3
        if n < 12:
            v = cv2.cvtColor(x, cv2.COLOR_GRAY2BGR); v[m] = (.5 * v[m] + .5 * np.array([0, 0, 255])).astype(np.uint8); v[y == 255] = (0, 80, 0); tiles.append(cv2.resize(v, (320, 240)))
        if tf is None or len(tf) == 4 or not m.any(): continue
        s, u0x, u0y = tf; g = s * (c[i] + .5 - np.array([u0x, u0y])) - .5; rad = s * D[i] / 2
        if rad + 2 < g[0] < VW - rad - 2 and rad + 2 < g[1] < VH - rad - 2 and m.sum() >= 30:
            ys_, xs_ = np.nonzero(m); dev.append(np.hypot(xs_.mean() - g[0], ys_.mean() - g[1])); rs.append(s * D[i] / d_src)
    print('ALIGN n', len(dev), 'median px', round(float(np.median(dev)), 3), 'max px', round(float(np.max(dev)), 3), 'r range', round(min(rs), 3), round(max(rs), 3), flush=True)
    cv2.imencode('.png', np.vstack([np.hstack(tiles[k:k + 4]) for k in (0, 4, 8)]))[1].tofile(str(sm / 'aug_qa.png'))
    for arm in ARMS: train(fd, arm, data, 30, sm, d_src)
    B = load_models(fd, sm)
    for ds in ['openeds', 'excuse', 'closed']: dev_job(B, d_src, ds, sm, limit=12)
    sweep_job(B, d_src, 'excuse', sm, limit=4)
    z = np.load(sm / 'sweep' / 'excuse.npz'); print('SMOKE keys', len(z.files), z['orig_MS__centre'].shape, [str(x) for x in z['conds']], flush=True)
    print('SMOKE_DONE', flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['smoke', 'train', 'predict']); ap.add_argument('--arms', nargs='*'); ap.add_argument('--datasets', nargs='*')
    ap.add_argument('--threads', type=int, default=4); a = ap.parse_args()
    torch.set_num_threads(a.threads); cv2.setNumThreads(1)
    print('TORCH', torch.__version__, torch.cuda.get_device_name(0), 'threads', a.threads, flush=True)
    fd = AP.base_model(); d_src = float(AP.D_SRC); print('D_SRC', d_src, flush=True)
    if a.cmd == 'smoke': return smoke(fd, d_src)
    if a.cmd == 'train':
        data = pool(); print('POOL', len(data[0]), 'no-pupil', int((data[4] == 0).sum()), flush=True)
        for arm in (a.arms or ARMS):
            if (OUT / 'train_logs' / f'{arm}.json').exists(): print('EXISTS', arm, flush=True); continue
            train(fd, arm, data, STEPS, OUT, d_src)
        print('TRAIN_ALL_DONE', flush=True); return
    B = load_models(fd, OUT)
    for ds in S.DATASETS:
        if not a.datasets or ds in a.datasets: sweep_job(B, d_src, ds, OUT)
    for ds in (a.datasets or DEV): dev_job(B, d_src, ds, OUT)
    print('PREDICT_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
