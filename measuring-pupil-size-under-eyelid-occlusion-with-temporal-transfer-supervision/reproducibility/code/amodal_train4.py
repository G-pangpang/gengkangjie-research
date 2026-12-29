"""Third-revision arm (2026-11-08; plan research/amodal_occlusion_20261104/revision3_20261108/revision3_plan.md, R3-C).
  synth_deep   identical to the synthetic-occlusion arm (amodal_train2 'synth': cond_clean base, P_SYNTH 0.5 on clean TRAIN frames,
               band remapping, same sampler and augmentation streams) except that the covered fraction of the pupil height is
               drawn from U(0.30, 0.95) instead of U(0.30, 0.75). The random stream is the same, so the same frames are occluded.
amodal_train.py, amodal_train2.py and amodal_train3.py stay frozen and are imported. TEST is never loaded.
Usage: amodal_train4.py [--seeds 0 1 2]   |   amodal_train4.py --qa
"""
import sys, json, math, time, argparse, traceback
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2

F_LO, F_HI = 0.30, 0.95

def synth_occlude_deep(im, L, rng):
    """amodal_train2.synth_occlude with the upper bound of f raised to F_HI (all other steps unchanged)."""
    P = L[0:12]; up, lo = M2.chains(P)
    (cx, cy), (w, h), ang = cv2.fitEllipse(L[20:28].astype(np.float32)); a, b, t = w / 2, h / 2, math.radians(ang)
    half = math.sqrt((a * math.sin(t)) ** 2 + (b * math.cos(t)) ** 2); ytop = cy - half
    xL, xR = P[:, 0].min(), P[:, 0].max()
    if not (xL + 5 < cx < xR - 5): return None
    yl = float(M2.interp_chain(P, up, cx)); f = rng.uniform(F_LO, F_HI); d = ytop + f * 2 * half - yl
    if d <= 2: return None
    xs = np.arange(320) * 2 + 0.5
    bump = np.clip(np.sin(np.pi * (xs - xL) / (xR - xL)), 0, 1) ** 0.5; bump[(xs <= xL) | (xs >= xR)] = 0
    bc = math.sin(math.pi * (cx - xL) / (xR - xL)) ** 0.5; D = d * bump / max(bc, 1e-3)
    yU = M2.interp_chain(P, up, xs); yLo = M2.interp_chain(P, lo, xs); D = np.minimum(D, np.maximum(yLo - yU - 6, 0)); D[(xs <= xL) | (xs >= xR)] = 0
    H = 80.0; yN = yU + D
    ys = np.arange(240) * 2 + 0.5; Y = ys[:, None] * np.ones((1, 320)); top = (yU - H)[None, :]
    band = (Y >= top) & (Y <= yN[None, :])
    src = np.where(band, top + (Y - top) * H / (H + D[None, :]), Y)
    map_y = ((src - 0.5) / 2).astype(np.float32); map_x = np.repeat(np.arange(320, dtype=np.float32)[None, :], 240, 0)
    im2 = cv2.remap(im, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    L2 = L.copy(); L2[up, 1] = L[up, 1] + np.interp(L[up, 0], xs, D)
    return im2, L2

class FramesDeep(M2.Frames2):
    def __getitem__(self, item):
        i, aug_seed = item if isinstance(item, tuple) else (item, -1); syn = False
        if self.synth and self.train and aug_seed >= 0 and self.cat[i] == 0:
            r = np.random.default_rng(aug_seed + 7)
            if r.random() < M2.P_SYNTH:
                res = synth_occlude_deep(M.Frames._img(self, i), self.m['landmarks'][i].astype(np.float64), r)
                if res is not None:
                    im2, L2 = res; keep = self.m['landmarks'][i].copy(); self.m['landmarks'][i] = L2.astype(np.float32); self._override = im2; syn = True
        try:
            out = M.Frames.__getitem__(self, item)
        finally:
            if syn: self.m['landmarks'][i] = keep
        out['synthetic'] = torch.tensor(float(syn))
        return out

SPEC = dict(base='cond_clean', synth=1, model='unet')

def train(seed, cfg):
    name = f'synth_deep_s{seed}'; run = M.OUT / 'runs' / name; run.mkdir(parents=True, exist_ok=True)
    if (run / 'complete.json').exists(): print('skip', name, flush=True); return
    torch.manual_seed(seed); np.random.seed(seed); torch.backends.cudnn.benchmark = True
    tr = FramesDeep('train', True, 1); va = M.Frames('val', False); vidx = M.val_subset(va)
    net = M.Net(0).cuda()
    gx = (torch.arange(160) * 4 + 1.5).float().cuda(); gy = (torch.arange(120) * 4 + 1.5).float().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    sampler = M.StreamSampler(tr, seed, cfg['steps'] * cfg['batch'])
    dl = torch.utils.data.DataLoader(tr, batch_size=cfg['batch'], sampler=sampler, num_workers=cfg['workers'], pin_memory=True, drop_last=True, prefetch_factor=4)
    t0 = time.time(); tw = t0; net.train(); hist = []; best = (-1, None); acc = {}; nsyn = 0
    for step, b in enumerate(dl):
        b = {k: v.cuda(non_blocking=True) for k, v in b.items()}; nsyn += int(b['synthetic'].sum())
        for g in opt.param_groups: g['lr'] = M.lr_at(step, cfg)
        with torch.autocast('cuda', dtype=torch.bfloat16): out = net(b['x'])
        b2 = dict(b); b2['cat'] = torch.where(b['synthetic'] > 0, torch.zeros_like(b['cat']), b['cat'])   # as amodal_train2: synthetic frames -> exact target (gap 0)
        L = M.losses(out, b2, SPEC['base'], cfg['tau'], gx, gy)
        tot = sum(L.values())
        if not torch.isfinite(tot): raise RuntimeError(f'non-finite loss {step}')
        opt.zero_grad(set_to_none=True); tot.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step()
        for k, v in L.items(): acc[k] = acc.get(k, 0) + float(v.detach())
        s1 = step + 1
        if s1 % 500 == 0:
            spd = (time.time() - tw) / 500
            print(name, s1, {k: round(v / 500, 4) for k, v in acc.items()}, 'synthetic_frac', round(nsyn / (s1 * cfg['batch']), 3), f'window {spd:.3f}s/it', time.strftime('%H:%M:%S'), flush=True); acc = {}; tw = time.time()
            if spd > 1.0: raise RuntimeError(f'too slow ({spd:.2f}s/it)')
        if s1 % cfg['eval_every'] == 0 or s1 == cfg['steps']:
            torch.cuda.empty_cache(); pr = M.predict(net, va, vidx); torch.cuda.empty_cache()
            mt = M.metrics(pr, va, vidx); hist.append(dict(step=s1, val=mt)); net.train()
            print(name, 'VAL', s1, {c: round(mt[c]['macro']['C5'], 2) for c in ['clean', 'touch', 'state5'] if c in mt}, 'state5 |d|', round(mt['state5']['macro']['absdiam'], 2), 'score', round(mt['score'], 3), flush=True)
            if mt['score'] > best[0]: best = (mt['score'], s1); torch.save(net.state_dict(), run / 'best.pt'); np.savez_compressed(run / 'val_best_pred.npz', idx=vidx, **pr)
            (run / 'history.json').write_text(json.dumps(hist, indent=1), encoding='utf8')
        if s1 >= cfg['steps']: break
    torch.save(net.state_dict(), run / 'last.pt')
    (run / 'complete.json').write_text(json.dumps(dict(arm='synth_deep', seed=seed, cfg=cfg, spec=SPEC, f_range=[F_LO, F_HI], best_score=best[0], best_step=best[1],
        seconds=time.time() - t0, synthetic_fraction=nsyn / (cfg['steps'] * cfg['batch']), code_sha256=M.sha(__file__),
        base_code_sha256=[M.sha(M.__file__), M.sha(M2.__file__)], best_sha256=M.sha(run / 'best.pt')), indent=1), encoding='utf8')

def qa(n=12):
    """Realised covered fraction (label geometry) on a sample of clean TRAIN frames, for synth (0.75) and synth_deep (0.95)."""
    ds = FramesDeep('train', True, 1); r0 = np.random.default_rng(3); idx = r0.choice(np.where((ds.cat == 0) & ds.valid)[0], 600, replace=False)
    out = {}; tiles = []
    for nm, fn in [('synth', M2.synth_occlude), ('synth_deep', synth_occlude_deep)]:
        fs = []
        for i in idx:
            L = ds.m['landmarks'][i].astype(np.float64); res = fn(M.Frames._img(ds, int(i)), L, np.random.default_rng(int(i)))
            if res is None: continue
            im2, L2 = res; P = L2[0:12]; up, _ = M2.chains(P)
            (cx, cy), (w, h), ang = cv2.fitEllipse(L[20:28].astype(np.float32)); a, b, t = w / 2, h / 2, math.radians(ang)
            half = math.sqrt((a * math.sin(t)) ** 2 + (b * math.cos(t)) ** 2); f = float(np.clip((M2.interp_chain(P, up, cx) - (cy - half)) / (2 * half), 0, 1)); fs.append(f)
            if nm == 'synth_deep' and len(tiles) < n and f > 0.8:
                v = cv2.cvtColor(cv2.resize(im2, (640, 480)), cv2.COLOR_GRAY2BGR); cv2.ellipse(v, ((cx, cy), (w, h), ang), (0, 255, 255), 1)
                cv2.polylines(v, [np.round(L2[0:12]).astype(np.int32)], True, (0, 0, 255), 1); cv2.putText(v, f'f={f:.2f}', (10, 30), 0, 0.8, (0, 255, 0), 2); tiles.append(cv2.resize(v, (400, 300)))
        fs = np.array(fs); out[nm] = dict(applied=int(len(fs)), of=int(len(idx)), pct=np.percentile(fs, [5, 25, 50, 75, 95]).round(3).tolist(), share_ge_0_5=float((fs >= 0.5).mean()), share_ge_0_8=float((fs >= 0.8).mean()))
    qd = M.OUT / 'revision3_20261108' / 'qa'; qd.mkdir(parents=True, exist_ok=True)
    if len(tiles) >= 4: cv2.imencode('.jpg', np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles) - len(tiles) % 4, 4)]))[1].tofile(str(qd / 'synth_deep_qa.jpg'))
    (qd / 'synth_deep_qa.json').write_text(json.dumps(out, indent=1), encoding='utf8'); print(json.dumps(out, indent=1))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2]); ap.add_argument('--qa', action='store_true'); a = ap.parse_args()
    if a.qa: qa(); return
    for seed in a.seeds:
        try: train(seed, dict(M.CFG))
        except Exception: traceback.print_exc(); raise

if __name__ == '__main__':
    main()
