"""MH-Canon v1.0 (frozen 2026-11-04): multi-hypothesis pupil-scale canonicalisation
with detector-confidence arbitration.  Training-free and backbone-agnostic.

A backbone object must provide
    view_size            (VW, VH) -- the network's native input size
    run(view)    -> (found, pupilvalid, confidence, ellipse4)   on a VWxVH uint8 view, ellipse in view px
    legacy(img)  -> (found, pupilvalid, confidence, ellipse4)   the backbone's own default pipeline, native px
where ellipse4 = (cx, cy, axis_a, axis_b) and 'found' is the backbone's default acceptance flag
(for 3DeepVOG: is_valid & pupilvalid).

Rule (all parameters frozen in FROZEN below; no target data were used to set them except
that the three-candidate form was chosen on development data, see the Phase-0 report):
  H0  legacy pipeline on the native image                         -> candidate 0 (unrefined)
  H1  isotropic letterbox of the whole image (replicate border)
  A   H1 refined: isotropic crop around the H1 centre, scale chosen so that the H1 major axis
      becomes d_src view px; upsampling capped at max_up; never coarser than H1          -> candidate 1
  B   H0 refined with the same crop rule around the H0 centre                            -> candidate 2
  Arbitration: score_k = confidence_k if candidate k reports a pupil (else -1); a candidate with
      no finite in-image centre gets -inf; pick argmax, ties resolved in order (0, 1, 2).
  Acceptance:
      found       = found(H0) or found(H1)                      (backbone default semantics)
      found_pupil = refined A or refined B reports an in-image pupil (no auxiliary iris/exposure flag)
Forward passes per image: at most 4 (H0, H1, A, B).
"""
import numpy as np, cv2

FROZEN = dict(version='MH-Canon v1.0', date='2026-11-04', d_src_rule='median predicted major axis (view px) of the original 3DeepVOG weights on every 8th source-domain image, letterboxed, label-free',
              max_up=6.0, zoom_epsilon=1.0001, pre_shrink_below=0.75, border='replicate', interp='linear (INTER_AREA pre-shrink when scale<0.75)',
              candidates=['H0 legacy unrefined', 'A = letterbox -> canonical crop', 'B = legacy -> canonical crop'],
              arbitration='argmax confidence over pupil-reporting candidates with finite in-image centre; ties -> order 0,1,2',
              acceptance={'found': 'found(H0) | found(H1)', 'found_pupil': 'pupil reported in-image by refined A or refined B'})


def make_view(im, sx, sy, u0x, u0y, VW, VH, flip=False):
    """View pixel = s*(x + .5 - u0) - .5 (u0 in continuous edge coordinates)."""
    src = im; kx = ky = 1.0
    if min(sx, sy) < FROZEN['pre_shrink_below']:
        H, W = im.shape
        nw, nh = max(1, int(round(W * sx))), max(1, int(round(H * sy)))
        src = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        kx, ky = nw / W, nh / H
    ax, ay = sx / kx, sy / ky
    M = np.array([[ax, 0, ax * (.5 - u0x * kx) - .5], [0, ay, ay * (.5 - u0y * ky) - .5]], np.float64)
    v = cv2.warpAffine(src, M, (VW, VH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if flip: v = np.ascontiguousarray(v[:, ::-1])
    return v


def back(e, sx, sy, u0x, u0y, VW, flip=False):
    e = np.array(e, np.float64).copy()
    if flip: e[0] = VW - 1 - e[0]
    out = np.full(4, np.nan)
    out[0] = (e[0] + .5) / sx + u0x - .5
    out[1] = (e[1] + .5) / sy + u0y - .5
    out[2] = e[2] / np.sqrt(sx * sy); out[3] = e[3] / np.sqrt(sx * sy)
    return out


def lb_params(H, W, VW, VH):
    s = min(VW / W, VH / H)
    return s, W / 2 - VW / 2 / s, H / 2 - VH / 2 / s


def crop_params(H, W, c, s, VW, VH, clamp=True):
    cw, ch = VW / s, VH / s
    u0x, u0y = c[0] + .5 - cw / 2, c[1] + .5 - ch / 2
    if clamp:
        u0x = (W - cw) / 2 if cw >= W else min(max(u0x, 0.), W - cw)
        u0y = (H - ch) / 2 if ch >= H else min(max(u0y, 0.), H - ch)
    return u0x, u0y


def inside(xy, H, W):
    return bool(np.isfinite(xy).all() and -.5 <= xy[0] <= W - .5 and -.5 <= xy[1] <= H - .5)


class MHCanon:
    """Returns a dict per image; candidate-level fields are kept for analysis/ablation."""
    FIELDS = ['found', 'found_pupil', 'centre', 'pick', 'conf3', 'pv3', 'centre3', 'axes3', 'found_h0', 'found_h1', 'pv_h1', 'conf_h1', 'centre_h1', 'scale_a', 'scale_b', 'forwards']

    def __init__(self, backbone, d_src, max_up=FROZEN['max_up']):
        self.b = backbone; self.d_src = float(d_src); self.max_up = float(max_up)
        self.VW, self.VH = backbone.view_size

    def _view(self, im, s, ux, uy):
        prm = (s, s, ux, uy)
        f, p, c, e = self.b.run(make_view(im, *prm, self.VW, self.VH))
        return f, p, c, (back(e[:4], *prm, self.VW) if p else np.full(4, np.nan))

    def __call__(self, im):
        H, W = im.shape; VW, VH = self.VW, self.VH; nf = 0
        # H0 legacy
        f0, p0, c0, e0 = self.b.legacy(im); nf += 1
        e0 = np.asarray(e0, np.float64)[:4] if p0 else np.full(4, np.nan)
        # H1 letterbox
        s1, ux1, uy1 = lb_params(H, W, VW, VH)
        f1, p1, c1, e1 = self._view(im, s1, ux1, uy1); nf += 1
        cap = max(self.max_up, s1)
        # A: refine H1
        pA, cA, eA, sA = False, np.nan, np.full(4, np.nan), np.nan
        if p1 and np.isfinite(e1).all():
            s2 = min(self.d_src / max(float(np.max(e1[2:4])), 1e-3), cap)
            if s2 > s1 * FROZEN['zoom_epsilon']:
                ux, uy = crop_params(H, W, e1[:2], s2, VW, VH)
                _, pA, cA, eA = self._view(im, s2, ux, uy); nf += 1; sA = s2
            else:
                pA, cA, eA, sA = p1, c1, e1, s1
        # B: refine H0
        pB, cB, eB, sB = False, np.nan, np.full(4, np.nan), np.nan
        if p0 and np.isfinite(e0).all():
            s2 = min(max(self.d_src / max(float(np.max(e0[2:4])), 1e-3), s1), cap)
            ux, uy = crop_params(H, W, e0[:2], s2, VW, VH)
            _, pB, cB, eB = self._view(im, s2, ux, uy); nf += 1; sB = s2
        inA = pA and inside(eA[:2], H, W); inB = pB and inside(eB[:2], H, W)
        # candidate centres (refined view, falling back to its own pass-1 centre)
        cen = np.stack([e0[:2], eA[:2] if inA else e1[:2], eB[:2] if inB else e0[:2]])
        axes = np.stack([e0[2:4], eA[2:4] if inA else e1[2:4], eB[2:4] if inB else e0[2:4]])
        pv3 = np.array([bool(p0), bool(pA), bool(pB)])
        conf3 = np.array([c0, cA, cB], np.float64)
        score = np.where(pv3, np.nan_to_num(conf3, nan=-1.), -1.)
        score = np.where(np.isfinite(cen).all(1), score, -np.inf)
        k = int(np.argmax(score))
        centre = cen[k] if np.isfinite(score[k]) else np.full(2, np.nan)
        return dict(found=bool(f0 or f1), found_pupil=bool(inA or inB), centre=centre, pick=k, conf3=conf3, pv3=pv3, centre3=cen, axes3=axes,
                    found_h0=bool(f0), found_h1=bool(f1), pv_h1=bool(p1), conf_h1=float(c1), centre_h1=e1[:2], scale_a=sA, scale_b=sB, forwards=nf)
