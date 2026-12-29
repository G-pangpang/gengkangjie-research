"""Exploratory (2026-11-25): can RITnet's IRIS class serve as an anatomical scale ruler?

Idea: the visible iris diameter is anatomically near-constant (adults ~11-12.5 mm) while the pupil varies ~2-8 mm, so a
scale estimate from the iris (limbus ellipse, gaze- and eyelid-robust) should track the eye-region view scale better than
one from the pupil. Label-free measurement only (no accuracy is computed here); the sweep frame set is scale_sweep.eval_set.

  python iris_scale_probe.py   -> research/iris_scale_probe_20261125/probe.json (+ printed summary)
"""
import common
import json, time
import numpy as np, cv2, torch
import adapt_pilot as A
import mh_canon_v11 as V
from mh_canon import lb_params
import phase0_predict as PP
import scale_sweep as S

OUT = common.ROOT / 'research' / 'iris_scale_probe_20261125'
VW, VH = A.VW, A.VH
KS = [0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
REAL_N = 200


@torch.inference_mode()
def seg_of(b, img):
    x = b.prep(img).astype(np.float32) / 255; x = torch.from_numpy((x - .5) / .5)[None, None].to('cuda')
    return b.net(x).argmax(1)[0].to(torch.uint8).cpu().numpy()


def largest(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n < 2: return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); return lab == k


def measure(b, im):
    """H1 view (whole-image letterbox). Returns (iris_limbus_major, iris_disc_major, pupil_major) in ORIGINAL px (nan if absent)."""
    H, W = im.shape; s1 = lb_params(H, W, VW, VH)[0]; c = np.array([(W - 1) / 2, (H - 1) / 2]); ux, uy = V.crop_origin(H, W, c, s1, VW, VH)
    seg = seg_of(b, V.make_view(im, s1, ux, uy, VW, VH, None)); out = [np.nan, np.nan, np.nan]
    disc = largest((seg == 2) | (seg == 3))
    if disc is not None and disc.sum() >= 30:
        cs, _ = cv2.findContours(disc.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cc = max(cs, key=cv2.contourArea)
        if len(cc) >= 5: out[1] = max(cv2.fitEllipse(cc)[1]) / s1
        scl = cv2.dilate((seg == 1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        edge = disc & ~cv2.erode(disc.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & scl
        ys, xs = np.nonzero(edge)
        if len(xs) >= 20:
            (cx, cy), (a, bb), ang = cv2.fitEllipse(np.stack([xs, ys], 1).astype(np.float32))
            if np.isfinite([a, bb]).all() and max(a, bb) < 4 * max(VW, VH): out[0] = max(a, bb) / s1
    pup = largest(seg == 3)
    if pup is not None and pup.sum() >= 10:
        cs, _ = cv2.findContours(pup.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cc = max(cs, key=cv2.contourArea)
        if len(cc) >= 5: out[2] = max(cv2.fitEllipse(cc)[1]) / s1
    return out


def main():
    torch.set_num_threads(2); cv2.setNumThreads(1); OUT.mkdir(parents=True, exist_ok=True)
    fd = A.base_model(); b = A.Rit(fd.net.eval(), fd); res = {'sweep': {}, 'real': {}}; t = time.time()
    for ds in ['openeds', 'excuse']:
        idx = S.eval_set(ds); want = set(idx.tolist()); M = np.full((len(idx), len(KS), 3), np.nan); j = 0
        for i, im in enumerate(PP.frames(ds)):
            if i not in want: continue
            for q, k in enumerate(KS): M[j, q] = measure(b, S.transform(im, np.zeros(2), 'fov', k)[0])
            j += 1
            if j >= len(idx): break
        np.save(OUT / f'sweep_{ds}.npy', M); summ = {}
        for e, name in enumerate(['iris_limbus', 'iris_disc', 'pupil']):
            ref = M[:, KS.index(1.0), e]; per = {}
            for q, k in enumerate(KS):
                ratio = M[:, q, e] / (k * ref); ok = np.isfinite(ratio)
                per[str(k)] = dict(available=round(float(np.isfinite(M[:, q, e]).mean() * 100), 1), within15=round(float((np.abs(np.log(ratio[ok])) <= np.log(1.15)).mean() * 100), 1) if ok.any() else None,
                                   median_ratio=round(float(np.median(ratio[ok])), 3) if ok.any() else None)
            summ[name] = per
        res['sweep'][ds] = summ; print('SWEEP', ds, json.dumps(summ), round(time.time() - t), flush=True)
    for dev in A.REAL:
        ims = A.load_device(dev)[0]; rng = np.random.default_rng(0); pick = np.sort(rng.choice(len(ims), min(REAL_N, len(ims)), replace=False))
        M = np.array([measure(b, ims[i]) for i in pick]); s1 = np.array([lb_params(*ims[i].shape, VW, VH)[0] for i in pick])
        res['real'][dev] = {name: dict(available=round(float(np.isfinite(M[:, e]).mean() * 100), 1), median_canvas_px=round(float(np.nanmedian(M[:, e] * s1)), 1) if np.isfinite(M[:, e]).any() else None)
                            for e, name in enumerate(['iris_limbus', 'iris_disc', 'pupil'])}
        print('REAL', dev, json.dumps(res['real'][dev]), flush=True)
    common.dump(OUT / 'probe.json', res); print('PROBE_DONE', round(time.time() - t), flush=True)


if __name__ == '__main__':
    main()
