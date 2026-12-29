"""R3-B, follow-up of rev3_centre.py (post hoc diagnostic; frozen U-Net weights; SE-Occ cached inputs, original framing only).
Reads out centre AND log-size with the soft-argmax weights restricted to +-3 grid cells around the hard peak of the pupil heat map,
and scores both readouts with the SE-Occ scoring function (user macro, as Table 7). Registered outcomes are not re-scored.
Writes revision3_20261108/centre_window_readout.json."""
import sys, json, math
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_se_eval as SEV

SE = M.ROOT / 'data/cache/swifteye'; R3 = M.OUT / 'revision3_20261108'; W = 3
ARMS = ['modal', 'cond', 'synth', 'paste', 'tts', 'tts_only']

@torch.no_grad()
def readouts(net, ims, bs=64):
    full, win = [], []
    for b in range(0, len(ims), bs):
        x = torch.from_numpy(((ims[b:b + bs].astype(np.float32) / 255 - 0.45) / 0.25)[:, None]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            xp = torch.nn.functional.pad(x, (0, 0, 0, 16), mode='replicate'); s0 = net.stem(xp); s1 = net.layers[0](net.pool(s0)); s2 = net.layers[1](s1); s3 = net.layers[2](s2); z = net.layers[3](s3)
            for up, sk in zip(net.ups, [s3, s2, s1, s0]): z = up(z, sk)
            h = net.head(z[:, :, :120]).float()
        maps = h[:, 3:9]; P, _, w = net.pool_struct(maps, 25.0); full.append(P.cpu().numpy())
        pk = w.flatten(1).argmax(1); py, px = pk // 160, pk % 160
        yy = torch.arange(120, device=w.device)[None, :, None]; xx = torch.arange(160, device=w.device)[None, None, :]
        ww = w * (((yy - py[:, None, None]).abs() <= W) & ((xx - px[:, None, None]).abs() <= W)); ww = ww / ww.flatten(1).sum(1)[:, None, None]
        cx = (ww.sum(1) * net.gx).sum(1); cy = (ww.sum(2) * net.gy).sum(1)
        pool = lambda m: (ww[:, None] * m.float()).flatten(2).sum(2)
        r = pool(maps[:, 1:2])[:, 0] + math.log(25.0); er = pool(maps[:, 2:4]); e = 0.9 * er / torch.sqrt(1 + er.square().sum(1, keepdim=True))
        win.append(torch.stack([cx, cy, r, e[:, 0], e[:, 1]], 1).cpu().numpy())
    return np.concatenate(full), np.concatenate(win)

def main():
    ims = np.load(SE / 'images.npy'); m = SEV.meta(); res = {}
    for a in ARMS:
        for s in range(3):
            nm = f'{a}_s{s}'; net = M.Net(0).cuda(); net.load_state_dict(torch.load(M.OUT / 'runs' / nm / 'best.pt', weights_only=True)); net.eval()
            Pf, Pw = readouts(net, ims); del net; torch.cuda.empty_cache()
            stored = np.load(M.OUT / 'swifteye/preds' / f'{nm}.npy'); rep = float(np.max(np.abs(Pf - stored)))
            res[nm] = dict(reproduction_max_abs=rep, full=SEV.score(Pf, m), window=SEV.score(Pw, m)); print(nm, 'repro', round(rep, 4), {k: {c: (round(v[c]['macro']['absdiam'], 1), round(v[c]['macro']['dy'], 1), round(v[c]['macro']['C10'], 1)) for c in ['heavy', 'heavy80', 'open']} for k, v in res[nm].items() if k != 'reproduction_max_abs'}, flush=True)
    summ = {}
    for a in ARMS:
        for ro in ['full', 'window']:
            for c in ['heavy', 'heavy80', 'partial', 'open']:
                for q in ['absdiam', 'bias', 'C5', 'C10', 'dy']:
                    summ.setdefault(a, {}).setdefault(ro, {}).setdefault(c, {})[q] = float(np.mean([res[f'{a}_s{s}'][ro][c]['macro'][q] for s in range(3)]))
    (R3 / 'centre_window_readout.json').write_text(json.dumps(dict(window_cells=W, runs=res, arm_seed_mean=summ), indent=1), encoding='utf8')
    for a in ARMS: print(a, {ro: {c: (round(summ[a][ro][c]['absdiam'], 1), round(summ[a][ro][c]['bias'], 1), round(summ[a][ro][c]['dy'], 1), round(summ[a][ro][c]['C10'], 1)) for c in ['heavy', 'heavy80', 'open']} for ro in ['full', 'window']})

if __name__ == '__main__':
    main()
