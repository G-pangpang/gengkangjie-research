"""MH-Canon v1.2 (DEVELOPMENT, not frozen): fixed-zoom probes -> self-consistent view -> canonical view.

Protocol: research/v12_dev_20261124/v12_开发协议.md (written before any v1.2 result). v1.0 / v1.1 files are unchanged;
view construction, back-mapping and the one-step fixed point are reused from mh_canon_v11.

Per image:
  H0 legacy pipeline, H1 isotropic letterbox (scale s1), as v1.1.
  Seed centre c = H1 centre, else H0 centre, else image centre (as the post hoc ms_seed baseline).
  Probes: views at PROBES * s1 centred on c (no size estimate needed).
  Self-consistency of a view v with an in-image pupil: r_v = D_v * s_v / d_src in CONS_BAND (D_v native major axis;
      s_v = view scale; H0 uses s1, its input is about letterbox-scaled for both backbones).
  Canonical view from a chosen view: s* = d_src / D_v, centred on its pupil, clipped to [ZOOM_OUT_FLOOR*s1, max(MAX_UP, s1)],
      plus the v1.1 one-step fixed point (FP_BAND).
  Variants: a = canonical from the most confident self-consistent view; b = from the two most confident (merged when
      their implied sizes and centres agree, v1.1 merge rule); c = as b but H1 and the probes always compete.
      No self-consistent view: the most confident view with a pupil is used. Arbitration: argmax confidence over H0 +
      canonical candidates (a, b); H1 and probes enter only when no canonical candidate exists (v1.1b rule).
  Fallback (no in-image pupil in H0, H1 or any probe): FALLBACK_ZOOMS * s1 around the darkest point of a heavily blurred
      image, each with the fixed point (v1.1's second fallback seed; the image-centre zooms are covered by the probes).
  Acceptance unchanged: found = found(H0) | found(H1); found_fallback / found_any as v1.1.
  Also computed from the same H0/H1 passes: ms_seed (post hoc baseline: zooms MS_ZOOMS around c, H0 and H1 compete).
"""
import numpy as np, cv2
import mh_canon_v11 as V
from mh_canon import lb_params, inside

V12 = dict(version='MH-Canon v1.2-dev', probes=(0.5, 2.0, 4.0), cons_band=(0.5, 2.0), zoom_out_floor=0.35, max_up=6.0,
           fp_band=(0.8, 1.25), fallback_zooms=(2.0, 4.0), merge_centre_frac=0.25, merge_size_tol=0.25, fallback_blur_frac=0.03)
MS_ZOOMS = (0.6, 1.7, 2.9, 4.9)
VARIANTS = ('v12a', 'v12b', 'v12c')
PICK = {'H0': 0, 'H1': 1, 'canon': 2, 'canon_fp': 3, 'fallback': 4, 'fallback_fp': 5, 'probe': 6, 'ms': 7}


class _Base(V.MHCanonV11):
    PICK = PICK

    def __init__(self, backbone, d_src, **kw):
        super().__init__(backbone, d_src, fp_band=V12['fp_band'])
        self.q = dict(V12, **kw)


class MHCanonV12(_Base):
    """__call__(im) -> {method: result dict} for VARIANTS (+ 'ms_seed' when with_ms). The frozen version will expose
    one variant through `variant`; the computation is shared, forwards are counted per method."""

    def __init__(self, backbone, d_src, variant=None, with_ms=False, **kw):
        super().__init__(backbone, d_src, **kw); self.variant = variant; self.with_ms = with_ms

    def _ratio(self, e, s):
        return float(np.max(e[2:4])) * s / self.d_src

    def _canon(self, im, src, fill, lo, hi):
        """Canonical view (+ fixed point) from a source view; returns (candidates, forwards)."""
        e = src['e']; s = float(np.clip(self.d_src / max(float(np.max(e[2:4])), 1e-3), lo, hi)); cands = []
        nf = self._refine(im, s, e[:2], fill, lo, hi, cands, 'canon', 0); return cands, nf

    def all(self, im):
        H, W = im.shape; Q = self.q; fill = float(np.median(im)); ctr = np.array([(W - 1) / 2, (H - 1) / 2])
        f0, p0, c0, e0 = self.b.legacy(im)
        e0 = np.asarray(e0, np.float64)[:4] if p0 else np.full(4, np.nan); ok0 = bool(p0) and np.isfinite(e0).all() and inside(e0[:2], H, W)
        s1 = lb_params(H, W, self.VW, self.VH)[0]; self.s1 = s1
        f1, ok1, c1, e1 = self._run(im, s1, ctr, fill)
        lo, hi = Q['zoom_out_floor'] * s1, max(Q['max_up'], s1)
        seed = e1[:2] if ok1 else (e0[:2] if ok0 else ctr)
        found = bool(f0 or f1)
        views = []   # dicts: conf, e, s, tag, f
        if ok0: views.append(dict(conf=float(c0), e=e0, s=s1, tag='H0', f=bool(f0)))
        if ok1: views.append(dict(conf=float(c1), e=e1, s=s1, tag='H1', f=bool(f1)))
        nprobe = 0
        for z in Q['probes']:
            s = float(np.clip(z * s1, lo, hi)); fz, okz, cz, ez = self._run(im, s, seed, fill); nprobe += 1
            if okz: views.append(dict(conf=float(cz), e=ez, s=s, tag='probe', f=bool(fz)))
        base_fw = 2 + nprobe
        # fallback: nothing anywhere -> darkest point of a heavily blurred image
        fb_cands, fb_fw, used_fb = [], 0, False
        if not views:
            used_fb = True; sig = max(1.0, Q['fallback_blur_frac'] * max(H, W))
            blur = cv2.GaussianBlur(im, (0, 0), sig); yx = np.unravel_index(int(np.argmin(blur)), blur.shape); c = np.array([yx[1], yx[0]], np.float64)
            for z in Q['fallback_zooms']:
                fb_fw = self._refine(im, float(np.clip(z * s1, lo, hi)), c, fill, lo, hi, fb_cands, 'fallback', fb_fw)
        # choose source views for canonical rendering
        cons = [v for v in views if Q['cons_band'][0] <= self._ratio(v['e'], v['s']) <= Q['cons_band'][1]]
        pool = sorted(cons if cons else views, key=lambda v: -v['conf'])
        src = pool[:2]
        if len(src) == 2:
            a, b = src; da, db = float(np.max(a['e'][2:4])), float(np.max(b['e'][2:4]))
            near = np.linalg.norm(a['e'][:2] - b['e'][:2]) * s1 < Q['merge_centre_frac'] * self.d_src and abs(da - db) <= Q['merge_size_tol'] * max(da, db)
            if near: src = [a]
        can1, fw1 = self._canon(im, src[0], fill, lo, hi) if src else ([], 0)
        can2, fw2 = self._canon(im, src[1], fill, lo, hi) if len(src) == 2 else ([], 0)
        h0c = [(float(c0), e0, np.nan, PICK['H0'], bool(f0))] if ok0 else []
        rest = [(v['conf'], v['e'], v['s'], PICK[v['tag']], v['f']) for v in views if v['tag'] != 'H0']

        def result(cands, nf):
            if cands:
                k = int(np.argmax([c[0] for c in cands])); conf, e, s, pick, fflag = cands[k]
            else:
                conf, e, s, pick, fflag = np.nan, np.full(4, np.nan), np.nan, -1, False
            found_fb = bool(used_fb and pick in (PICK['fallback'], PICK['fallback_fp']) and fflag)
            return dict(found=found, found_any=bool(found or found_fb), found_fallback=found_fb, centre=np.asarray(e[:2], float),
                        axes=np.asarray(e[2:4], float), conf=float(conf), pick=int(pick), pick_scale=float(s) / s1, forwards=nf, used_fallback=used_fb,
                        n_cons=len(cons), src_scale=float(self.d_src / max(float(np.max(src[0]['e'][2:4])), 1e-3)) / s1 if src else np.nan)

        out = {}
        ca = h0c + can1 + fb_cands
        out['v12a'] = result(ca if (can1 or fb_cands) else h0c + rest, base_fw + fw1 + fb_fw)
        cb = h0c + can1 + can2 + fb_cands
        out['v12b'] = result(cb if (can1 or can2 or fb_cands) else h0c + rest, base_fw + fw1 + fw2 + fb_fw)
        out['v12c'] = result(h0c + rest + can1 + can2 + fb_cands, base_fw + fw1 + fw2 + fb_fw)
        if self.with_ms:
            ms = []
            for z in MS_ZOOMS:
                s = float(np.clip(z * s1, 0.5 * s1, max(6.0, s1))); fz, okz, cz, ez = self._run(im, s, seed, fill)
                if okz: ms.append((float(cz), ez, s, PICK['ms'], bool(fz)))
            base = h0c + ([(float(c1), e1, s1, PICK['H1'], bool(f1))] if ok1 else [])
            r = result(base + ms, 2 + len(MS_ZOOMS)); r.update(found_any=found, found_fallback=False, used_fallback=False)
            out['ms_seed'] = r
        return out

    def __call__(self, im):
        r = self.all(im)
        return r[self.variant] if self.variant else r
