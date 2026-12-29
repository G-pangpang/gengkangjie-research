"""V3 of the v1.1 protocol: training-free acceptance on the final MH-Canon v1.1-dev ellipse (development data only).

Features (computed on the native image around the picked ellipse; angle-free because the backbone adapters keep
(cx, cy, axis_a, axis_b) only):
  ring  = (median(annulus) - median(disc)) / (median(annulus) + 1)
          disc = radius 0.6*r_min, annulus = radii [1.25*r_max, 1.75*r_max]  (r = axis/2)
  ratio = min/max axis ratio
A single global rule is selected on development devices only:  accept = found_any & ring >= tau
tau is chosen to maximise the mean closed-eye false-accept reduction subject to a pooled open-eye miss increase <= 2 pp,
then checked leave-one-device-out (tau re-chosen without the held-out device, applied to it).
  python v11_accept.py --features   (needs dev/v11/<backbone>/*.npz)      python v11_accept.py --select
"""
import common
import json, argparse
import numpy as np, cv2
import phase0_predict as PP
import phase0_eval as E
import v11_run as VR
import v11_eval as VE

OPEN = ['openeds', 'neepu_halves', 'excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens', 'mrl']
CLOSED = ['closed', 'popeye']
FEAT = VR.OUT / 'accept'


def feats(im, c, ax):
    if not (np.isfinite(c).all() and np.isfinite(ax).all()): return np.nan, np.nan
    H, W = im.shape; rmin, rmax = max(float(np.min(ax)) / 2, 1.0), max(float(np.max(ax)) / 2, 1.0)
    R = int(np.ceil(1.75 * rmax)) + 2; x0, y0 = int(round(c[0])), int(round(c[1]))
    xs, ys = np.arange(x0 - R, x0 + R + 1), np.arange(y0 - R, y0 + R + 1)
    xs, ys = xs[(xs >= 0) & (xs < W)], ys[(ys >= 0) & (ys < H)]
    if len(xs) < 3 or len(ys) < 3: return np.nan, float(np.min(ax) / np.max(ax))
    patch = im[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1].astype(np.float32)
    gx, gy = np.meshgrid(xs - c[0], ys - c[1]); rr = np.hypot(gx, gy)
    disc = patch[rr <= .6 * rmin]; ann = patch[(rr >= 1.25 * rmax) & (rr <= 1.75 * rmax)]
    if disc.size < 3 or ann.size < 8: return np.nan, float(np.min(ax) / np.max(ax))
    ma, md = float(np.median(ann)), float(np.median(disc))
    return (ma - md) / (ma + 1.0), float(np.min(ax) / np.max(ax))


def features(backbone):
    out = {}
    for ds in OPEN + CLOSED:
        z = VE.load(VR.OUT / 'dev' / 'v11' / backbone / f'{ds}.npz', ds == 'mrl'); want = {int(i): j for j, i in enumerate(z['idx'])}
        ring = np.full(len(z['idx']), np.nan); ratio = np.full(len(z['idx']), np.nan)
        for i, im in enumerate(PP.frames(ds)):
            j = want.get(i)
            if j is None: continue
            ring[j], ratio[j] = feats(im, z['centre'][j], z['axes'][j])
        out[ds] = dict(idx=z['idx'], ring=ring, ratio=ratio, found_any=z['found_any'], found=z['found'])
        print('FEAT', backbone, ds, len(ring), flush=True)
    FEAT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEAT / f'{backbone}.npz', **{f'{ds}__{k}': v for ds, d in out.items() for k, v in d.items()})


def units(backbone):
    """Per device: open-eye miss rate and closed-eye false-accept rate as functions of tau (device = scoring unit)."""
    z = dict(np.load(FEAT / f'{backbone}.npz'))
    g = lambda ds, k: z[f'{ds}__{k}']
    dev = {}
    for ds in OPEN:
        if ds == 'mrl':
            _, sub, sensor = E.R.V.cohort('mrl'); sensor = sensor[g(ds, 'idx')]
            for s in E.P.P.M.SENSORS: dev[f'open_mrl{s}'] = (g(ds, 'found_any')[sensor == s], g(ds, 'ring')[sensor == s])
        else: dev[f'open_{ds}'] = (g(ds, 'found_any'), g(ds, 'ring'))
    sen, sub = E.closed_meta(); sen = sen[g('closed', 'idx')]
    for s in np.unique(sen): dev[f'closed_mrl{s}'] = (g('closed', 'found_any')[sen == s], g('closed', 'ring')[sen == s])
    cl = E.popeye_classes()[g('popeye', 'idx')]
    dev['closed_popeye'] = (g('popeye', 'found_any')[cl == 'closed'], g('popeye', 'ring')[cl == 'closed'])
    dev['open_popeye'] = (g('popeye', 'found_any')[cl == 'correct'], g('popeye', 'ring')[cl == 'correct'])
    return dev


def rates(dev, tau, keys=None):
    r = {}
    for k, (f, ring) in dev.items():
        if keys is not None and k not in keys: continue
        acc = f & (np.nan_to_num(ring, nan=-9) >= tau)
        r[k] = float(acc.mean()) if k.startswith('closed') else float((~acc).mean())
    return r


def choose(dev, keys, grid):
    base = rates(dev, -9, keys); best = None
    for tau in grid:
        r = rates(dev, tau, keys)
        dmiss = np.mean([r[k] - base[k] for k in r if k.startswith('open')])
        red = np.mean([(base[k] - r[k]) / base[k] for k in r if k.startswith('closed') and base[k] > 0])
        if dmiss <= .02 and (best is None or red > best[1]): best = (float(tau), float(red), float(dmiss))
    return best


def select(backbone):
    dev = units(backbone); grid = np.round(np.arange(0.0, 0.81, 0.01), 2); allk = list(dev)
    best = choose(dev, allk, grid); base = rates(dev, -9); at = rates(dev, best[0])
    lodo = {}
    for held in [k for k in allk if k.startswith('closed')] + [k for k in allk if k.startswith('open')]:
        b = choose(dev, [k for k in allk if k != held], grid)
        lodo[held] = dict(tau=b[0], base=round(base[held] * 100, 2), with_rule=round(rates(dev, b[0], [held])[held] * 100, 2))
    res = dict(backbone=backbone, tau=best[0], pooled_closed_fa_rel_reduction=round(best[1], 3), pooled_open_miss_increase_pp=round(best[2] * 100, 2),
               per_device={k: dict(base=round(base[k] * 100, 2), with_rule=round(at[k] * 100, 2)) for k in allk}, leave_one_device_out=lodo,
               criterion=dict(closed_fa_rel_reduction_ge_30pct=best[1] >= .30, open_miss_increase_le_2pp=best[2] <= .02))
    common.dump(FEAT / f'select_{backbone}.json', res); print(json.dumps(res, indent=1)); return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--features', action='store_true'); ap.add_argument('--select', action='store_true')
    ap.add_argument('--backbones', nargs='*', default=['original']); a = ap.parse_args()
    for bb in a.backbones:
        if a.features: features(bb)
        if a.select: select(bb)
