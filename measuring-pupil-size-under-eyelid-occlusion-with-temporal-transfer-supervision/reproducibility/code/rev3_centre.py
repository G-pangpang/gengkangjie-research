"""R3-B (revision3_plan.md): diagnostics of the downward centre offset of the U-Net models on SE-Occ. Post hoc; frozen weights;
no registered outcome (E0-E9, Table 8) is re-scored. Writes revision3_20261108/centre_diag.json.
Per run, on the cached SE-Occ inputs (320x240, full frame):
  stored    pupil centre of the network output (must reproduce swifteye/preds/<run>.npy)
  window    soft-argmax of the pupil heat map restricted to +-3 grid cells (12 px at 640x480) around its hard peak
  conc      share of the soft-argmax weight within 3 cells of the hard peak
  segc      centroid of the network's visible-pupil segmentation (p > 0.5); open frames only
  flip      input flipped vertically, prediction flipped back
  zoom      centre crop of 1/1.5 of the input resized to 320x240 (pupils 1.5x larger), prediction mapped back"""
import sys, json, math
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2

SE = M.ROOT / 'data/cache/swifteye'; PR = M.OUT / 'swifteye/preds'; R3 = M.OUT / 'revision3_20261108'
UNET_ARMS = ['modal', 'cond', 'synth', 'paste', 'tts', 'tts_only']   # couple = 0 arms only (single forward pass)
Z = 1.5; W = 3

def warp_zoom(ims):
    A = np.float32([[Z, 0, -(Z - 1) * 159.5], [0, Z, -(Z - 1) * 119.5]])
    return np.stack([cv2.warpAffine(im, A, (320, 240), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101) for im in ims])

@torch.no_grad()
def run_unet(net, ims, bs=64):
    gx = net.gx; gy = net.gy; out = {k: [] for k in ['P', 'win', 'conc', 'segc', 'segn']}
    for b in range(0, len(ims), bs):
        x = torch.from_numpy(((ims[b:b + bs].astype(np.float32) / 255 - 0.45) / 0.25)[:, None]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            xp = torch.nn.functional.pad(x, (0, 0, 0, 16), mode='replicate'); s0 = net.stem(xp); s1 = net.layers[0](net.pool(s0)); s2 = net.layers[1](s1); s3 = net.layers[2](s2); z = net.layers[3](s3)
            for up, sk in zip(net.ups, [s3, s2, s1, s0]): z = up(z, sk)
            h = net.head(z[:, :, :120]).float()
        P, _, _ = net.pool_struct(h[:, 3:9], 25.0)          # identical to Net.forward for couple = 0
        out['P'].append(P.float().cpu().numpy())
        heat = h[:, 3]; w = heat.flatten(1).softmax(1).reshape_as(heat)            # same weights as Net.pool_struct for the pupil
        n = len(w); pk = w.flatten(1).argmax(1); py, px = pk // 160, pk % 160
        yy = torch.arange(120, device=w.device)[None, :, None]; xx = torch.arange(160, device=w.device)[None, None, :]
        win = ((yy - py[:, None, None]).abs() <= W) & ((xx - px[:, None, None]).abs() <= W)
        ww = w * win; conc = ww.flatten(1).sum(1)
        cx = (ww.sum(1) * gx).sum(1) / conc; cy = (ww.sum(2) * gy).sum(1) / conc
        out['win'].append(torch.stack([cx, cy], 1).cpu().numpy()); out['conc'].append(conc.cpu().numpy())
        sg = torch.sigmoid(h[:, 1]) > 0.5; cnt = sg.flatten(1).sum(1).float()
        sx = (sg.float() * gx[None, None, :]).flatten(1).sum(1) / cnt.clamp_min(1); sy = (sg.float() * gy[None, :, None]).flatten(1).sum(1) / cnt.clamp_min(1)
        out['segc'].append(torch.stack([sx, sy], 1).cpu().numpy()); out['segn'].append(cnt.cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}

@torch.no_grad()
def run_ellseg(net, ims, bs=16):
    P = []
    for b in range(0, len(ims), bs):
        x = torch.from_numpy(((ims[b:b + bs].astype(np.float32) / 255 - 0.45) / 0.25)[:, None]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16): lg = net(x)
        P.append(M2.ellseg_readout(lg.float()))
    return dict(P=np.concatenate(P))

def summarise(cxy, rad, m, mask_name, minn):
    s = 640 / m['hw'][:, 0]; ref = m['ref'].astype(float); dx = cxy[:, 0] - ref[:, 0] * s; dy = cxy[:, 1] - ref[:, 1] * s
    out = {}
    for cat, mk in mask_name.items():
        us = [u for u in np.unique(m['user']) if (mk & (m['user'] == u)).sum() >= minn[cat]]
        out[cat] = dict(dy=float(np.mean([np.nanmedian(dy[mk & (m['user'] == u)]) for u in us])), dx=float(np.mean([np.nanmedian(dx[mk & (m['user'] == u)]) for u in us])), users=len(us))
        if rad is not None:
            de = rad / (np.sqrt(ref[:, 2] * ref[:, 3]) * s) - 1
            out[cat]['bias'] = float(np.mean([np.nanmedian(de[mk & (m['user'] == u)]) * 100 for u in us]))
            out[cat]['absdiam'] = float(np.mean([np.nanmedian(np.abs(de[mk & (m['user'] == u)])) * 100 for u in us]))
    return out

def main():
    z = np.load(SE / 'meta.npz'); m = {k: z[k] for k in z.files}; occ = m['occ']
    ims = np.load(SE / 'images.npy'); flip = ims[:, ::-1, :].copy(); zoom = warp_zoom(ims)
    masks = dict(open=occ < 0.25, heavy=occ >= 0.5); minn = dict(open=10, heavy=5)
    res = dict(window_cells=W, zoom=Z, runs={})
    def unmap_flip(P): Q = P.copy(); Q[:, 1] = 479.0 - Q[:, 1]; Q[:, 4] = -Q[:, 4]; return Q
    def unmap_zoom(P): Q = P.copy(); Q[:, 0] = (Q[:, 0] - 319.5) / Z + 319.5; Q[:, 1] = (Q[:, 1] - 239.5) / Z + 239.5; Q[:, 2] = Q[:, 2] - math.log(Z); return Q
    names = [f'{a}_s{s}' for a in UNET_ARMS for s in range(3)] + ['ellseg_zs', 'ellseg_tts_s0', 'ellseg_clean_s0']
    for nm in names:
        if nm == 'ellseg_zs': net, kd = M2.EllSegNet().cuda(), 'ellseg'
        else:
            arm = json.loads((M.OUT / 'runs' / nm / 'complete.json').read_text(encoding='utf8'))['arm']; kd = 'ellseg' if arm.startswith('ellseg') else 'unet'
            net = (M2.EllSegNet() if kd == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / nm / 'best.pt', weights_only=True))
        net.eval(); fn = run_unet if kd == 'unet' else run_ellseg
        A = fn(net, ims); Fp = fn(net, flip); Zm = fn(net, zoom); del net; torch.cuda.empty_cache()
        stored = np.load(PR / f'{nm}.npy'); ok = np.isfinite(A['P']).all(1) & (stored[:, 0] > -500)
        rep = float(np.max(np.abs(A['P'][ok] - stored[ok]))) if ok.any() else None
        r = dict(reproduction_max_abs=rep)
        rad = lambda P: np.exp(P[:, 2].astype(float))
        r['stored'] = summarise(A['P'][:, :2], rad(A['P']), m, masks, minn)
        Pf = unmap_flip(Fp['P']); r['flip'] = summarise(Pf[:, :2], rad(Pf), m, masks, minn)
        Pz = unmap_zoom(Zm['P']); r['zoom'] = summarise(Pz[:, :2], rad(Pz), m, masks, minn)
        if kd == 'unet':
            r['window'] = summarise(A['win'], None, m, masks, minn)
            r['conc'] = {c: float(np.median(A['conc'][mk])) for c, mk in masks.items()}
            sgok = A['segn'] >= 3; r['segc'] = summarise(np.where(sgok[:, None], A['segc'], np.nan), None, m, dict(open=masks['open'] & sgok), dict(open=10))
            r['zoom_window'] = summarise(np.stack([(A2 - c) / Z + c for A2, c in [(Zm['win'][:, 0], 319.5), (Zm['win'][:, 1], 239.5)]], 1), None, m, masks, minn)
            r['zoom_conc'] = {c: float(np.median(Zm['conc'][mk])) for c, mk in masks.items()}
        res['runs'][nm] = r
        print(nm, 'repro', None if rep is None else round(rep, 4), {k: {c: (round(v[c]['dy'], 1), round(v[c].get('bias', float('nan')), 1)) for c in v} for k, v in r.items() if isinstance(v, dict) and k not in ('conc', 'zoom_conc')},
              'conc', r.get('conc'), flush=True)
    (R3 / 'centre_diag.json').write_text(json.dumps(res, indent=1), encoding='utf8')

if __name__ == '__main__':
    main()
