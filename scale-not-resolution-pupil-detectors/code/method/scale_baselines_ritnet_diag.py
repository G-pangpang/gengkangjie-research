"""POST HOC diagnostic: with RITnet, which single multi-scale view (seed-centred, zoom z x s1) is right on APURE and on
ExCuSe fov1/fov2, and which scale does MH-Canon v1.1 pick there?  Writes one npz to research/posthoc_scale_baselines_20261124/ritnet/diag."""
import sys, os, json
W = r'<workstation>\双目近红外\experiments\v2_geometry_consistency'
sys.path.insert(0, W); os.chdir(W)
import numpy as np, torch
torch.set_num_threads(4)
import common, scale_baselines as SB, mh_canon_v11 as V, backbone_ritnet as BR
from mh_canon import lb_params
b = BR.RITnet(); d = BR.source_scale(b)['median']; g = SB.Generic(b); v11 = V.MHCanonV11(b, d, h1_candidate=False)
ZO = [0.35, 0.6, 1.0, 1.7, 2.9, 4.9]


def per_view(im):
    H, Wd = im.shape; fill = float(np.median(im)); centre = np.array([(Wd - 1) / 2, (H - 1) / 2])
    f0, p0, c0, e0 = b.legacy(im); e0 = np.asarray(e0, np.float64)[:4] if p0 else np.full(4, np.nan)
    ok0 = bool(p0) and np.isfinite(e0).all()
    g.s1 = s1 = lb_params(H, Wd, g.VW, g.VH)[0]
    _, ok1, c1, e1 = g.view(im, s1, centre, fill)
    seed = e1[:2] if ok1 else (e0[:2] if ok0 else centre)
    cs, es = [], []
    for z in ZO:
        s = float(np.clip(z * s1, 0.35 * s1, max(6.0, s1))); _, ok, conf, e = g.view(im, s, seed, fill)
        cs.append(conf if ok else -np.inf); es.append(e[:2] if ok else np.full(2, np.nan))
    r = v11(im)
    return np.array(cs), np.array(es), float(r.get('pick_scale', np.nan)) / s1, s1, float(r['conf']) if 'conf' in r else np.nan


out = {}
for ds in ['apure']:
    ims = SB.external_images(ds); acc = [per_view(im) for im in ims]
    out[f'{ds}__conf'] = np.array([a[0] for a in acc]); out[f'{ds}__centre'] = np.array([a[1] for a in acc])
    out[f'{ds}__v11_zoom'] = np.array([a[2] for a in acc]); out[f'{ds}__s1'] = np.array([a[3] for a in acc])
    print('DIAG_DONE', ds, flush=True)
import phase0_predict as PP, scale_sweep as S
idx = S.eval_set('excuse'); want = set(idx.tolist()); c, _, _ = S.gt_native('excuse'); n = 0
for k in [1.0, 2.0]:
    acc, gts = [], []
    for i, im in enumerate(PP.frames('excuse')):
        if i not in want: continue
        x, gg = S.transform(im, c[i], 'fov', k); acc.append(per_view(x)); gts.append(gg)
    t = f'excuse_fov{k}'
    out[f'{t}__conf'] = np.array([a[0] for a in acc]); out[f'{t}__centre'] = np.array([a[1] for a in acc]); out[f'{t}__gt'] = np.array(gts)
    out[f'{t}__v11_zoom'] = np.array([a[2] for a in acc]); out[f'{t}__s1'] = np.array([a[3] for a in acc])
    print('DIAG_DONE', t, flush=True)
dest = SB.outdir('ritnet') / 'diag' / 'zoom_views.npz'; dest.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dest, zooms=np.array(ZO), idx_excuse=idx, d_src=d, **out); print('SAVED', dest)
