"""POST HOC (2026-11-24, requested in review; not pre-registered): generic rescaling baselines and module ablations
against MH-Canon, at equal or larger network-pass budgets.

All wrappers use the same backbone and share MH-Canon's detection flag (found = found(H0) | found(H1)), so they differ
only in how the final estimate is chosen. Every multi-candidate wrapper arbitrates exactly as MH-Canon:
highest detector confidence among candidates that report an in-image pupil.

Generic wrappers (zoom factors are relative to the letterbox scale s1 of the whole image); H0 and H1 are always candidates:
  roi_c2        fixed central ROI: one view centred on the image centre at 2 x s1
  recrop_z2/z3  plain re-crop: one view centred on the coarse estimate (H1, else H0, else image centre) at a FIXED zoom
  ms_centre     multi-scale search centred on the image: views at ZOOMS (4 extra passes; 6 in total)
  ms_seed       multi-scale search centred on the coarse estimate: views at ZOOMS (6 passes in total)
Naive versions (suffix _naive, added 2026-11-24 after the first baseline run): the same views, but the legacy result H0
  is never a candidate and H1 only as the scale-1 member of the multi-scale pyramids; if no own view reports a pupil there
  is no estimate. They test whether a fixed zoom is safe without falling back to the original pipeline.
MH-Canon (frozen code, re-run here) and ablations:
  v10, v10_A (letterbox-seeded refinement only), v10_B (legacy-seeded only), v10_2way (A or B, no H0)
  v11 (frozen = h1_candidate False), v11_noiris (ladder (1,)), v11_nofp (no fixed-point step), v11_nozoomout (no zoom-out)
  v11_nobase: frozen v1.1 search, but only its refined (chain or fallback) views may be selected (no H0, no H1)

Suites:  base   = 3DeepVOG original weights, first run          -> research/posthoc_scale_baselines_20261124/{sweep,external}
         naive  = 3DeepVOG original weights, naive versions     -> .../naive_original/{sweep,external}
         ritnet = author RITnet, generic + naive + MH-Canon     -> .../ritnet/{sweep,external}

  python scale_baselines.py --what smoke [--suite S]
  python scale_baselines.py --what all   [--suite S]
Outputs are predictions only; labels are read by scale_baselines_eval.py.
"""
import common
import sys, json, time, argparse, hashlib
from pathlib import Path
import numpy as np, cv2, torch
import mh_canon as MH
import mh_canon_v11 as V
from mh_canon import back, lb_params, inside

OUT = common.ROOT / 'research' / 'posthoc_scale_baselines_20261124'
ZOOMS = (0.6, 1.7, 2.9, 4.9)
GENERIC = ['roi_c2', 'recrop_z2', 'recrop_z3', 'ms_centre', 'ms_seed']
NAIVE = [g + '_naive' for g in GENERIC]
NAIVE_FW = {'roi_c2': 1, 'recrop_z2': 3, 'recrop_z3': 3, 'ms_centre': 5, 'ms_seed': 6}   # passes the estimate itself needs
V11_ABL = {'v11': {}, 'v11_noiris': {'ladder': (1.0,)}, 'v11_nofp': {'fp_band': (0.0, 1e9)}, 'v11_nozoomout': {'zoom_out_floor': 1.0}}
V10_ALL = ['v10', 'v10_A', 'v10_B', 'v10_2way']
SUITES = {'base': ['H0', 'H1'] + GENERIC + V10_ALL + list(V11_ABL),
          'naive': ['H0', 'H1'] + GENERIC + NAIVE + ['v11', 'v11_nobase'],
          'ritnet': ['H0', 'H1'] + GENERIC + NAIVE + V10_ALL + ['v11', 'v11_noiris', 'v11_nobase']}
BACKBONE = {'base': 'original', 'naive': 'original', 'ritnet': 'ritnet'}
FOV_ONLY = True


def outdir(suite):
    return OUT if suite == 'base' else OUT / {'naive': 'naive_original', 'ritnet': 'ritnet'}[suite]


class Generic:
    """Shares one H0 and one H1 pass per image across all generic wrappers (pass counts still include them)."""

    def __init__(self, b, max_up=6.0):
        self.b = b; self.VW, self.VH = b.view_size; self.max_up = max_up

    def view(self, im, s, c, fill):
        """Same view construction and back-mapping as MH-Canon v1.1 (_run); returns (found, ok, conf, ellipse)."""
        H, W = im.shape; ux, uy = V.crop_origin(H, W, c, s, self.VW, self.VH)
        f, p, conf, e = self.b.run(V.make_view(im, s, ux, uy, self.VW, self.VH, fill if s < self.s1 * (1 - 1e-9) else None))
        e = back(np.asarray(e, np.float64)[:4], s, s, ux, uy, self.VW) if p and np.isfinite(np.asarray(e[:4], float)).all() else np.full(4, np.nan)
        ok = bool(p) and np.isfinite(e).all() and inside(e[:2], H, W)
        return bool(f), ok, float(conf), e

    def __call__(self, im):
        H, W = im.shape; fill = float(np.median(im)); centre = np.array([(W - 1) / 2, (H - 1) / 2])
        f0, p0, c0, e0 = self.b.legacy(im); e0 = np.asarray(e0, np.float64)[:4] if p0 else np.full(4, np.nan)
        ok0 = bool(p0) and np.isfinite(e0).all() and inside(e0[:2], H, W)
        self.s1 = s1 = lb_params(H, W, self.VW, self.VH)[0]
        f1, ok1, c1, e1 = self.view(im, s1, centre, fill)
        base = [(c0, e0)] if ok0 else []
        if ok1: base.append((c1, e1))
        seed = e1[:2] if ok1 else (e0[:2] if ok0 else centre)
        found = bool(f0 or f1); out = {}

        def pick(cands):
            if not cands: return np.full(2, np.nan), np.full(2, np.nan)
            k = int(np.argmax([c for c, _ in cands])); return cands[k][1][:2], cands[k][1][2:4]

        def zv(z, c):
            s = float(np.clip(z * s1, 0.5 * s1, max(self.max_up, s1))); _, ok, conf, e = self.view(im, s, c, fill)
            return [(conf, e)] if ok else []

        plans = {'roi_c2': [(2.0, centre)], 'recrop_z2': [(2.0, seed)], 'recrop_z3': [(3.0, seed)],
                 'ms_centre': [(z, centre) for z in ZOOMS], 'ms_seed': [(z, seed) for z in ZOOMS]}
        for name, plan in plans.items():
            own = []
            for z, c in plan: own += zv(z, c)
            ce, ax = pick(base + own); out[name] = dict(found=found, centre=ce, axes=ax, forwards=2 + len(plan))
            # naive: only the wrapper's own views; a multi-scale pyramid also contains its scale-1 view (= H1)
            ce, ax = pick(own + ([(c1, e1)] if ok1 and name.startswith('ms_') else []))
            out[name + '_naive'] = dict(found=found, centre=ce, axes=ax, forwards=NAIVE_FW[name])
        out['H0'] = dict(found=bool(f0), centre=e0[:2] if ok0 else np.full(2, np.nan), axes=e0[2:4] if ok0 else np.full(2, np.nan), forwards=1)
        out['H1'] = dict(found=bool(f1), centre=e1[:2] if ok1 else np.full(2, np.nan), axes=e1[2:4] if ok1 else np.full(2, np.nan), forwards=1)
        return out


class V11NoBase(V.MHCanonV11):
    """Frozen v1.1 search unchanged; the final estimate is chosen only among the refined (chain or fallback) views."""

    def _refine(self, im, s, c, fill, lo, hi, cands, tag, nf):
        n0 = len(cands); nf = super()._refine(im, s, c, fill, lo, hi, cands, tag, nf); self._own += cands[n0:]; return nf

    def __call__(self, im):
        self._own = []; r = super().__call__(im)
        if self._own:
            k = int(np.argmax([c[0] for c in self._own])); e = self._own[k][1]
            return dict(r, centre=e[:2], axes=e[2:4])
        return dict(r, centre=np.full(2, np.nan), axes=np.full(2, np.nan))


def make_all(b, d_src, methods):
    g = Generic(b)
    m10 = MH.MHCanon(b, d_src) if any(m in methods for m in V10_ALL) else None
    m11 = {k: V.MHCanonV11(b, d_src, h1_candidate=False, **kw) for k, kw in V11_ABL.items() if k in methods}
    if 'v11_nobase' in methods: m11['v11_nobase'] = V11NoBase(b, d_src, h1_candidate=False)

    def run(im):
        out = g(im)
        if m10 is not None:
            r = m10(im); c3, pv3, conf3 = r['centre3'], r['pv3'], r['conf3']
            sc = np.where(pv3, np.nan_to_num(conf3, nan=-1.), -1.); sc = np.where(np.isfinite(c3).all(1), sc, -np.inf)
            two = 1 + int(np.argmax(sc[1:]))
            out['v10'] = dict(found=r['found'], centre=r['centre'], axes=r['axes3'][r['pick']], forwards=r['forwards'])
            out['v10_A'] = dict(found=r['found'], centre=c3[1], axes=r['axes3'][1], forwards=r['forwards'])
            out['v10_B'] = dict(found=r['found'], centre=c3[2], axes=r['axes3'][2], forwards=r['forwards'])
            out['v10_2way'] = dict(found=r['found'], centre=c3[two], axes=r['axes3'][two], forwards=r['forwards'])
        for k, m in m11.items():
            q = m(im); out[k] = dict(found=q['found'], centre=q['centre'], axes=q['axes'], forwards=q['forwards'])
        return out
    return run


METHODS = SUITES['base']   # kept for older callers


def collect(run, images, methods):
    acc = {m: {k: [] for k in ['found', 'centre', 'axes', 'forwards']} for m in methods}
    for im in images:
        r = run(im)
        for m in methods:
            for k in acc[m]: acc[m][k].append(np.asarray(r[m][k], np.float64) if k in ('centre', 'axes') else r[m][k])
    return {f'{m}__{k}': np.array(v) for m in methods for k, v in acc[m].items()}


def backbone(suite):
    if BACKBONE[suite] == 'ritnet':
        import backbone_ritnet as BR
        b = BR.RITnet(); return b, BR.source_scale(b)['median']
    import backbones as BB, mh_run as MR
    return BB.DeepVOG('original'), MR.d_src()


def sweep(ds, suite='base', limit=None):
    import phase0_predict as PP, scale_sweep as S
    methods = SUITES[suite]; dest = outdir(suite) / 'sweep' / f'{ds}.npz'
    if dest.exists() and not limit: return str(dest)
    b, d = backbone(suite); run = make_all(b, d, methods)
    idx = S.eval_set(ds); want = set(idx.tolist()); c, _, _ = S.gt_native(ds)
    conds = [(a, k) for a, k in S.CONDS if (a == 'fov' or not FOV_ONLY)]
    if limit: idx = idx[:limit]; want = set(idx.tolist())
    ims, gts = [], []; t = time.time(); n = 0
    for i, im in enumerate(PP.frames(ds)):
        if i not in want: continue
        for kind, k in conds:
            x, g = S.transform(im, c[i], kind, k); ims.append(x); gts.append(g)
        n += 1
        if n >= len(idx): break
    arr = collect(run, ims, methods); nc = len(conds)
    arr = {k: v.reshape(len(idx), nc, *v.shape[1:]) for k, v in arr.items()}
    if limit: dest = OUT / 'smoke' / f'sweep_{ds}_{suite}.npz'
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, idx=idx, conds=np.array([f'{a}{k}' for a, k in conds]), gt=np.array(gts).reshape(len(idx), nc, 2), seconds=time.time() - t,
                        d_src=d, code_sha256=code_sha(), **arr)
    print('SWEEP_DONE', suite, ds, len(idx), round(time.time() - t), flush=True); return str(dest)


def external_images(ds):
    if ds in ('spectrosense', 'aria'):
        if ds == 'aria':
            import aria_run as AR; SR = AR.SR
        else:
            import spectrosense_run as SR
        # aria_run rewrites spectrosense_run's folder globals on import; SpectroSense must run in a process without aria_run
        assert (SR.D.name == 'v2_external3_spectrosense_20261111') == (ds == 'spectrosense'), (ds, SR.D)
        items = SR.checks(); return [SR.load(it) for it in items]
    if ds == 'pupilext':
        import pupilext_data as X
        items = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8'))['items']; ims = [None] * len(items)
        for cam in X.CAMS:
            want = {it['frame']: j for j, it in enumerate(items) if it['cam'] == cam}
            for i, _, im in X.frames(cam, only=set(want)): ims[want[i]] = im
        assert all(im is not None for im in ims); return ims
    if ds == 'apure':
        P = Path(__file__).resolve().parents[3] / '方向A_瞳孔尺度偏差' / 'research' / 'apure_protocol'
        items = json.loads((P / 'annotation_set.json').read_text(encoding='utf8'))['items']; ims = []
        for it in items:
            bts = (P / 'frames' / f"{it['item']:04d}.png").read_bytes(); assert hashlib.sha256(bts).hexdigest() == it['png_sha256'], it['item']
            ims.append(cv2.imdecode(np.frombuffer(bts, np.uint8), cv2.IMREAD_GRAYSCALE))
        return ims
    raise KeyError(ds)


def external(ds, suite='base'):
    methods = SUITES[suite]; dest = outdir(suite) / 'external' / f'{ds}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    b, d = backbone(suite); run = make_all(b, d, methods); t = time.time(); ims = external_images(ds)
    arr = collect(run, ims, methods)
    np.savez_compressed(dest, shapes=np.array([im.shape for im in ims]), seconds=time.time() - t, d_src=d, code_sha256=code_sha(), **arr)
    print('EXTERNAL_DONE', suite, ds, len(ims), round(time.time() - t), flush=True); return str(dest)


def code_sha():
    here = Path(__file__).parent
    return json.dumps({n: hashlib.sha256((here / n).read_bytes()).hexdigest()
                       for n in ['scale_baselines.py', 'mh_canon.py', 'mh_canon_v11.py', 'backbones.py', 'backbone_ritnet.py', 'scale_sweep.py']})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--what', required=True, choices=['smoke', 'sweep', 'external', 'all'])
    ap.add_argument('--suite', default='base', choices=list(SUITES))
    ap.add_argument('--datasets', nargs='*'); ap.add_argument('--threads', type=int, default=4); a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.backends.cudnn.benchmark = False
    print('TORCH', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-', 'suite', a.suite, flush=True)
    if a.what == 'smoke':
        print(sweep('openeds', a.suite, limit=3)); return
    if a.what == 'all':   # one local process, run in sequence: development sweep first, then the external sets
        for ds in ['openeds', 'excuse']: print('SAVED', sweep(ds, a.suite), flush=True)
        for ds in ['pupilext', 'spectrosense', 'aria', 'apure']: print('SAVED', external(ds, a.suite), flush=True)   # SpectroSense before Aria (see external_images)
        print('ALL_DONE', flush=True); return
    for ds in a.datasets:
        print('SAVED', (sweep(ds, a.suite) if a.what == 'sweep' else external(ds, a.suite)), flush=True)


if __name__ == '__main__':
    main()
