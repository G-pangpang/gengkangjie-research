"""MH-Canon v1.1 (DEVELOPMENT, not frozen): scale ladder + bidirectional fixed point + miss fallback.

Protocol: research/v11_dev_20261111/v11_开发协议.md (written before any v1.1 result). v1.0 (mh_canon.py) is unchanged
and its geometry helpers are reused.

Per image:
  H0  legacy pipeline (native)                 H1  isotropic letterbox (scale s1)
  Chains: from each coarse candidate with a pupil (H0, H1; merged when they agree), base scale s* = d_src / d_hat
          (d_hat = coarse major axis, native px). Ladder rungs m in LADDER: view scale s = clip(m * s*, [ZOOM_OUT*s1, cap]),
          crop centred on the coarse centre (zoom-out views are padded with the image median grey).
          Rung m=3 encodes the hypothesis "the coarse detection was the iris" (iris/pupil diameter ratio ~3).
          Fixed-point step: if the rung's view-space major axis / d_src is outside FP_BAND, re-run once at d_src / d_new,
          centred on the new centre.
  Fallback (only when neither H0 nor H1 reports a pupil): zoom FALLBACK_ZOOMS * s1 around the image centre and the
          darkest point of a heavily blurred image, each with one fixed-point step.
  Arbitration: argmax confidence over all evaluated candidates that report an in-image pupil (ties: evaluation order).
  Acceptance: found = found(H0) | found(H1) (v1.0 semantics); found_fallback = backbone 'found' flag on the picked
          fallback view; found_any = found | found_fallback; found_pupil = any refined/fallback candidate has an in-image pupil.
"""
import numpy as np, cv2
from mh_canon import back, lb_params, inside

V11 = dict(version='MH-Canon v1.1-dev', ladder=(1.0, 3.0), fp_band=(0.8, 1.25), zoom_out_floor=0.5, max_up=6.0,
           fallback_zooms=(2.0, 4.0), merge_centre_frac=0.25, merge_size_tol=0.25, pre_shrink_below=0.75, fallback_blur_frac=0.03,
           h1_candidate=True)
# h1_candidate=False (variant 'v11b', 2026-11-11 after the first dev scoring): the unrefined letterbox result H1 enters the
# arbitration only when no refined chain candidate exists (as in v1.0, where A fell back to H1 only without refinement).
# Reason: with H1 always competing, OpenEDS C2 fell 87.2 -> 80.5 (original) and 85.0 -> 69.9 (replay_s0) at unchanged C5.


def make_view(im, s, u0x, u0y, VW, VH, fill):
    """Same pixel convention as v1.0 (view = s*(x+.5-u0)-.5). fill=None: replicate border exactly as v1.0 (used for
    every view at or above the letterbox scale); a number: constant grey (used only for zoom-out views below s1)."""
    src = im; k = 1.0
    if s < V11['pre_shrink_below']:
        H, W = im.shape; nw, nh = max(1, int(round(W * s))), max(1, int(round(H * s)))
        src = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA); k = nw / W; ky = nh / H
    else:
        ky = 1.0
    ax, ay = s / k, s / ky
    M = np.array([[ax, 0, ax * (.5 - u0x * k) - .5], [0, ay, ay * (.5 - u0y * ky) - .5]], np.float64)
    if fill is None: return cv2.warpAffine(src, M, (VW, VH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpAffine(src, M, (VW, VH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=int(fill))


def crop_origin(H, W, c, s, VW, VH):
    """Crop window of size (VW/s, VH/s) centred on c, clamped inside the image when it fits, centred on the image otherwise."""
    cw, ch = VW / s, VH / s
    u0x = (W - cw) / 2 if cw >= W else min(max(c[0] + .5 - cw / 2, 0.), W - cw)
    u0y = (H - ch) / 2 if ch >= H else min(max(c[1] + .5 - ch / 2, 0.), H - ch)
    return u0x, u0y


class MHCanonV11:
    FIELDS = ['found', 'found_any', 'found_fallback', 'found_pupil', 'centre', 'axes', 'conf', 'pick', 'pick_scale', 'n_cand', 'forwards',
              'found_h0', 'pv_h0', 'centre_h0', 'axes_h0', 'conf_h0', 'found_h1', 'pv_h1', 'centre_h1', 'axes_h1', 'conf_h1', 'used_fallback']
    PICK = {'H0': 0, 'H1': 1, 'chain': 2, 'chain_fp': 3, 'fallback': 4, 'fallback_fp': 5}

    def __init__(self, backbone, d_src, **kw):
        self.b = backbone; self.d_src = float(d_src); self.p = dict(V11, **kw); self.VW, self.VH = backbone.view_size

    def _run(self, im, s, c, fill):
        H, W = im.shape; ux, uy = crop_origin(H, W, c, s, self.VW, self.VH)
        f, p, conf, e = self.b.run(make_view(im, s, ux, uy, self.VW, self.VH, fill if s < self.s1 * (1 - 1e-9) else None))
        e = back(np.asarray(e, np.float64)[:4], s, s, ux, uy, self.VW) if p and np.isfinite(e[:4]).all() else np.full(4, np.nan)
        ok = bool(p) and np.isfinite(e).all() and inside(e[:2], H, W)
        return bool(f), ok, float(conf), e

    def _refine(self, im, s, c, fill, lo, hi, cands, tag, nf):
        """One rung + optional fixed-point step; appends candidates; returns forwards used."""
        f, ok, conf, e = self._run(im, s, c, fill); nf += 1
        if ok: cands.append((conf, e, s, self.PICK[tag], f))
        if ok:
            ratio = float(np.max(e[2:4])) * s / self.d_src
            if not (self.p['fp_band'][0] <= ratio <= self.p['fp_band'][1]):
                s2 = float(np.clip(self.d_src / max(float(np.max(e[2:4])), 1e-3), lo, hi))
                if abs(np.log(s2 / s)) > 1e-3:
                    f2, ok2, conf2, e2 = self._run(im, s2, e[:2], fill); nf += 1
                    if ok2: cands.append((conf2, e2, s2, self.PICK[tag + '_fp'], f2))
        return nf

    def __call__(self, im):
        H, W = im.shape; VW, VH = self.VW, self.VH; P = self.p; nf = 0; fill = float(np.median(im))
        f0, p0, c0, e0 = self.b.legacy(im); nf += 1
        e0 = np.asarray(e0, np.float64)[:4] if p0 else np.full(4, np.nan); ok0 = bool(p0) and np.isfinite(e0).all() and inside(e0[:2], H, W)
        s1, ux1, uy1 = lb_params(H, W, VW, VH); self.s1 = s1
        f1, ok1, c1, e1 = self._run(im, s1, np.array([(W - 1) / 2, (H - 1) / 2]), fill); nf += 1
        lo, hi = P['zoom_out_floor'] * s1, max(P['max_up'], s1)
        cands = []
        if ok0: cands.append((c0, e0, np.nan, self.PICK['H0'], bool(f0)))
        if ok1 and P['h1_candidate']: cands.append((c1, e1, s1, self.PICK['H1'], bool(f1)))
        seeds = []
        if ok0: seeds.append((c0, e0))
        if ok1:
            if ok0:
                d0, d1 = float(np.max(e0[2:4])), float(np.max(e1[2:4]))
                near = np.linalg.norm(e0[:2] - e1[:2]) * s1 < P['merge_centre_frac'] * self.d_src and abs(d0 - d1) <= P['merge_size_tol'] * max(d0, d1)
                if not near: seeds.append((c1, e1))
                elif c1 > c0: seeds[0] = (c1, e1)
            else: seeds.append((c1, e1))
        for _, e in seeds:
            sstar = self.d_src / max(float(np.max(e[2:4])), 1e-3); used = []
            for m in P['ladder']:
                s = float(np.clip(m * sstar, lo, hi))
                if any(abs(np.log(s / u)) < 1e-3 for u in used): continue
                used.append(s); nf = self._refine(im, s, e[:2], fill, lo, hi, cands, 'chain', nf)
        if ok1 and not P['h1_candidate'] and not any(c[3] in (self.PICK['chain'], self.PICK['chain_fp']) for c in cands):
            cands.append((c1, e1, s1, self.PICK['H1'], bool(f1)))
        used_fb = False
        if not seeds:
            used_fb = True; sig = max(1.0, P['fallback_blur_frac'] * max(H, W))
            blur = cv2.GaussianBlur(im, (0, 0), sig); yx = np.unravel_index(int(np.argmin(blur)), blur.shape)
            for c in [np.array([(W - 1) / 2, (H - 1) / 2]), np.array([yx[1], yx[0]], np.float64)]:
                for z in P['fallback_zooms']:
                    nf = self._refine(im, float(np.clip(z * s1, lo, hi)), c, fill, lo, hi, cands, 'fallback', nf)
        if cands:
            k = int(np.argmax([c[0] for c in cands])); conf, e, s, pick, fflag = cands[k]
        else:
            conf, e, s, pick, fflag = np.nan, np.full(4, np.nan), np.nan, -1, False
        found = bool(f0 or f1); found_fb = bool(used_fb and pick in (self.PICK['fallback'], self.PICK['fallback_fp']) and fflag)
        return dict(found=found, found_any=bool(found or found_fb), found_fallback=found_fb, found_pupil=bool(any(c[3] >= 2 for c in cands)),
                    centre=e[:2], axes=e[2:4], conf=float(conf), pick=int(pick), pick_scale=float(s), n_cand=len(cands), forwards=nf,
                    found_h0=bool(f0), pv_h0=ok0, centre_h0=e0[:2], axes_h0=e0[2:4], conf_h0=float(c0), found_h1=bool(f1), pv_h1=ok1,
                    centre_h1=e1[:2], axes_h1=e1[2:4], conf_h1=float(c1), used_fallback=used_fb)
