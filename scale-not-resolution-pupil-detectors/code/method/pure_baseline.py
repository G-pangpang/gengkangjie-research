"""Training-free classical baselines on the Phase-1 development sets (design pre-registered in
research/v2_phase1_20261104/pure_baseline/pure_protocol.json BEFORE any full baseline prediction).

Detectors (PyPupilEXT 0.0.1, see pure_env.py):
  pure       PuRe (Santini et al. 2018), author defaults: baseSize 320x240, canthi 27.6 mm, pupil 2-8 mm
  pure_wide  PuRe with the size prior widened a priori to 1-10 mm (sensitivity: is failure caused by the prior?)
  else       ElSe (Fuhl et al. 2016), defaults          (secondary)
  excuse     ExCuSe (Fuhl et al. 2015), defaults        (secondary)
PuReST is NOT run: every evaluation cohort is a sparse frame sample or a still-image set (no contiguous video).

Raw outputs (centre, size, angle, confidence) are stored in native pixels exactly as returned, plus the
detector's internal downscaling ratio s so the evaluator can apply the fixed half-pixel convention fix.
Prediction reads no labels.  The sweep reuses scale_sweep.py's frame set / transforms unchanged
(labels there only define the frame set and the mapped GT, identical for every method).
"""
import common
import pure_env as PE
import sys, json, time, argparse, hashlib
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import phase0_predict as PP
import mh_run as MR
import scale_sweep as SS
pp = PE.pp
OUT = MR.OUT1 / 'pure_baseline'
DATASETS = list(MR.DATASETS)
CONFIGS = {'pure': ('PuRe', {}), 'pure_wide': ('PuRe', dict(minPupilDiameterMM=1.0, maxPupilDiameterMM=10.0)),
           'else': ('ElSe', {}), 'excuse': ('ExCuSe', {})}
INTERNAL = {'PuRe': ('base', 320, 240), 'ElSe': ('max', 640), 'ExCuSe': ('max', 680)}   # from the C++ sources


def H(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hashes(): return {n: H(Path(__file__).parent / n) for n in ['pure_baseline.py', 'pure_env.py', 'pure_eval.py', 'phase0_predict.py', 'scale_sweep.py']}


def internal_scale(cls, h, w):
    k = INTERNAL[cls]
    return min(k[1] / w, k[2] / h, 1.0) if k[0] == 'base' else min(k[1] / w, k[1] / h, 1.0)


def make(cfg):
    cls, params = CONFIGS[cfg]; d = getattr(pp, cls)()
    for k, v in params.items():
        setattr(d, k, v); assert abs(getattr(d, k) - v) < 1e-6, (cfg, k)
    return d


def detect_all(dets, im):
    h, w = im.shape; out = {}
    for cfg, d in dets.items():
        t = time.perf_counter(); p = d.run(np.ascontiguousarray(im)); dt = 1e3 * (time.perf_counter() - t)
        out[cfg] = (list(p.center), list(p.size), p.angle, p.confidence, internal_scale(CONFIGS[cfg][0], h, w), dt)
    return out


def pack(rows, prefix_shape):
    arr = {}
    for cfg in CONFIGS:
        r = [x[cfg] for x in rows]
        arr[f'{cfg}_centre'] = np.array([q[0] for q in r], np.float64).reshape(*prefix_shape, 2)
        arr[f'{cfg}_size'] = np.array([q[1] for q in r], np.float64).reshape(*prefix_shape, 2)
        arr[f'{cfg}_angle'] = np.array([q[2] for q in r], np.float64).reshape(prefix_shape)
        arr[f'{cfg}_conf'] = np.array([q[3] for q in r], np.float64).reshape(prefix_shape)
        arr[f'{cfg}_s'] = np.array([q[4] for q in r], np.float64).reshape(prefix_shape)
        arr[f'{cfg}_ms'] = np.array([q[5] for q in r], np.float32).reshape(prefix_shape)
    return arr


def job(ds):
    dest = OUT / 'pred' / f'{ds}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dets = {c: make(c) for c in CONFIGS}; rows = []; shapes = []; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        rows.append(detect_all(dets, im)); shapes.append(im.shape)
        if (i + 1) % 2000 == 0: print('PURE', ds, i + 1, round(time.time() - t), flush=True)
    np.savez_compressed(dest, shapes=np.array(shapes), seconds=time.time() - t, code_sha256=json.dumps(code_hashes()), **pack(rows, (len(rows),)))
    print('PURE_DONE', ds, len(rows), round(time.time() - t), flush=True); return str(dest)


def sweep_job(ds):
    dest = OUT / 'sweep' / f'{ds}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    idx = SS.eval_set(ds); want = set(idx.tolist()); c, _, _ = SS.gt_native(ds)
    dets = {cf: make(cf) for cf in CONFIGS}; rows = []; gts = []; shp = []; t = time.time()
    for i, im in enumerate(PP.frames(ds)):
        if i not in want: continue
        for kind, k in SS.CONDS:
            x, g = SS.transform(im, c[i], kind, k); rows.append(detect_all(dets, x)); gts.append(g); shp.append(x.shape)
    n = len(idx); nc = len(SS.CONDS); assert len(rows) == n * nc
    np.savez_compressed(dest, idx=idx, conds=np.array([f'{a}{b}' for a, b in SS.CONDS]), gt=np.array(gts).reshape(n, nc, 2), shapes=np.array(shp).reshape(n, nc, 2),
                        code_sha256=json.dumps(code_hashes()), **pack(rows, (n, nc)))
    print('PURE_SWEEP_DONE', ds, n, round(time.time() - t), flush=True); return str(dest)


def protocol():
    spec = dict(
        date='2026-11-05', status='pre-registered before any full baseline prediction. Development data only (all sets were seen in Phase 0/1). '
        'Before registration a smoke test printed raw outputs for the first 3 frames of openeds/neepu_halves/mrl/closed/popeye/excuse; no label was scored.',
        implementation={k: PE.provenance()[k] for k in ['package', 'wheel', 'wheel_sha256', 'pyd_sha256', 'licence']},
        detectors={'pure': 'PuRe, author defaults (baseSize 320x240; meanCanthiDistanceMM 27.6; pupil 2-8 mm). PRIMARY baseline.',
                   'pure_wide': 'PuRe, minPupilDiameterMM 1.0 / maxPupilDiameterMM 10.0, all else default; fixed a priori, label-free sensitivity of the size prior.',
                   'else': 'ElSe defaults (secondary)', 'excuse': 'ExCuSe defaults (secondary)',
                   'purest': 'not run: cohorts are sparse frame samples (e.g. ExCuSe ~128 frames per video, gaps 50-250 frames) or still images; tracking assumptions do not hold'},
        input='native uint8 grayscale image exactly as given to MH-Canon (phase0_predict.frames); single image; no ROI; no per-dataset tuning',
        coordinates='primary: half-pixel convention fix c + 0.5/s - 0.5, s = detector internal downscale ratio (PuRe min(320/W,240/H,1); ElSe min(640/max side,1); ExCuSe min(680/max side,1)); secondary: raw output',
        acceptance={'any': 'outline returned: width>0, height>0, finite centre inside the image (PuRe: Pupil::valid(-1))',
                    't066': 'PuRe only: any AND confidence > 0.66 (operating threshold used by the same authors in PuReST.cpp greedyPupil.valid(0.66f))'},
        metrics='identical to mh_eval.score (Phase 1): OpenEDS C2/C5/missing over valid GT; neepu person-macro C2/C5/missing; ExCuSe/ElSe/MEYE/ITMO/PupilNet/MEYELens canonical C5, native C2, missing (person-macro), NIR5 mean; MRL per sensor native C2; PopEYE closed FA / open missing; MRL closed-eye FA per sensor (person-macro). The generic scorer must reproduce mh_results.json (model original) to 1e-12 before any baseline is scored.',
        comparators='MH-Canon v1.0 rows from mh_results.json (original; replay3) and ablation_h0flag.json (MH centre + legacy flag); not re-run',
        hypotheses={
            'B1': 'Localisation: MH-Canon (original weights, MH row) >= both PuRe rules (any, t066) on >=5 of 7 groups [openeds C5, neepu C2, nir5 C5, meyelens C5, mrl01/mrl02/mrl03 native C2].',
            'B2': 'Closed eyes (descriptive, no pass/fail): PuRe t066 closed-eye FA vs MH and MH+H0flag on PopEYE and MRL closed sensors.',
            'B3': 'Mechanism (sweep, pure with acceptance any; t066 reported alongside; both datasets): C5_orig drops by >=20pp from fov1.0 to fov0.5, while res0.5 is within 10pp of fov1.0 (classical detector with an explicit image-relative size prior is also view-scale sensitive).',
            'B4': 'Prior as cause (sweep, acceptance any): pure_wide loses less than half of pure\'s fov1.0->fov0.5 drop on both datasets.'},
        sweep='scale_sweep.py frame set, conditions and transforms unchanged; errors in original pixels (error/k)',
        latency='per-image wall time of each detector call (CPU, single thread, shared machine; indicative)')
    f = OUT / 'pure_protocol.json'; OUT.mkdir(parents=True, exist_ok=True)
    if f.exists(): assert json.loads(f.read_text(encoding='utf8')) == json.loads(json.dumps(spec)), 'baseline protocol changed'
    else:
        common.dump(f, spec); common.dump(OUT / 'protocol_time_code_sha256.json', dict(code=code_hashes(), provenance=PE.provenance()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--protocol-only', action='store_true'); a = ap.parse_args()
    protocol()
    if a.protocol_only: return
    jobs = [(sweep_job, ds) for ds in SS.DATASETS] + [(job, ds) for ds in DATASETS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(fn, ds): (fn.__name__, ds) for fn, ds in jobs}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('PURE_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
