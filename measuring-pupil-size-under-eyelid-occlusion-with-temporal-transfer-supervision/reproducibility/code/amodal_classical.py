"""Direction One: classical pupil-detector baselines (PuRe, ElSe, ExCuSe via PyPupilEXT 0.0.1; Pupil Labs Detector2D via pupil-detectors 2.0.2).
Single-frame detectors, default parameters, no training. Protocol: research/amodal_occlusion_20261104/classical_prereg.json.
Modes:
  val    VAL subset (amodal_train.val_subset), input x1 (320x240 cache) and x2 (bicubic 640x480) -> classical_val.json with the per-detector
         scale choice (max VAL score) and the best classical detector (min VAL state5 |diam|). Development split, may be rerun.
  test   needs final_freeze.json, classical_prereg.json, classical_val.json. All TEST frames as in amodal_test_eval.py + deep-occlusion frames.
         Writes test/classical_results.json + test/classical_report.json (B1, B2) once; refuses to overwrite.
  dkocc  DK-Occ frames with the IRE-VAL choices -> dkocc/classical_results.json + dkocc/classical_report.json (B3) once; refuses to overwrite.
Missing detection -> (-1000, -1000, rho=0) = failure in every metric (same as network misses); detection rates reported separately.
Torch-dependent modules are imported inside functions so that spawned detector workers stay light.
"""
import sys, json, time, math, argparse, hashlib
from pathlib import Path
import numpy as np, cv2
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = ROOT / 'research/amodal_occlusion_20261104'
sys.path.append(str(ROOT / '.venv-benchmark/Lib/site-packages'))
DETS = ['pure', 'else', 'excuse', 'pupillabs2d']; CHUNK = 250

def _work(args):
    path, idx, scale, det = args
    import pypupilext as pp
    from pupil_detectors import Detector2D
    cv2.setNumThreads(1); ims = np.load(path, mmap_mode='r'); out = np.full((len(idx), 6), np.nan, np.float32)
    obj = {'pure': pp.PuRe, 'else': pp.ElSe, 'excuse': pp.ExCuSe}.get(det, lambda: None)()
    for n, i in enumerate(idx):
        im = np.array(ims[i], dtype=np.uint8, copy=True)   # writable copy (pupil-detectors rejects read-only buffers)
        if scale == 2: im = cv2.resize(im, (im.shape[1] * 2, im.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
        k = 640.0 / im.shape[1]; H, W = im.shape
        if det == 'pupillabs2d':
            o = Detector2D().detect(im); e = o['ellipse']; (cx, cy), (w, h), ang, conf = e['center'], e['axes'], e['angle'], float(o['confidence'])
            ok = conf > 0 and min(w, h) > 0
        else:
            p = obj.runWithConfidence(im) if det == 'else' else obj.run(im)
            (cx, cy), (w, h), ang = p.center, p.size, p.angle; conf = float(p.outline_confidence if det == 'else' else p.confidence)
            ok = min(w, h) > 0 and np.isfinite([cx, cy]).all() and 0 <= cx < W and 0 <= cy < H
        if ok: out[n] = [cx * k, cy * k, w * k, h * k, ang, conf]
    return out

def detect(path, idx, scale, det, pool):
    parts = pool.map(_work, [(str(path), idx[s:s + CHUNK], scale, det) for s in range(0, len(idx), CHUNK)])
    return np.concatenate(parts) if parts else np.zeros((0, 6), np.float32)

def to_params(R):
    import amodal_train as M
    P = np.tile(np.array([-1000, -1000, 0, 0, 0], np.float32), (len(R), 1)); ok = np.isfinite(R[:, 0])
    for j in np.where(ok)[0]: cx, cy, w, h, ang, _ = R[j]; P[j] = M.to_param([cx, cy, w / 2, h / 2, math.radians(ang)])
    return P, ok

def det_rate(ok, cat):
    import amodal_train as M
    return {M.CAT_NAMES[c]: float(ok[cat == c].mean() * 100) for c in range(5) if (cat == c).any()}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def subj_rule(a, b, higher=False):   # a, b: {subject: value}; returns pass/fail of "a better than b" (macro + >= ceil(2/3) subjects)
    com = sorted(set(a) & set(b)); better = [(a[t] > b[t]) if higher else (a[t] < b[t]) for t in com]
    ma, mb = float(np.mean([a[t] for t in com])), float(np.mean([b[t] for t in com])); nb = int(sum(better))
    return dict(pass_=bool(((ma > mb) if higher else (ma < mb)) and nb >= int(np.ceil(2 * len(com) / 3))), tts=ma, classical=mb, subjects_better=f'{nb}/{len(com)}')

def run_val(pool):
    import amodal_train as M
    ds = M.Frames('val', False); idx = M.val_subset(ds); path = M.DATA / 'val_images.npy'; res = dict(n=int(len(idx)), runs={}); t0 = time.time()
    for det in DETS:
        for sc in (1, 2):
            R = detect(path, idx, sc, det, pool); P, ok = to_params(R); mt = M.metrics(dict(pupil=P, presence=ok.astype(np.float32)), ds, idx)
            res['runs'][f'{det}_x{sc}'] = dict(metrics=mt, detection_rate=det_rate(ok, ds.cat[idx]))
            print(f'{det} x{sc} score {mt["score"]:.1f} state5 C5 {mt["state5"]["macro"]["C5"]:.1f} |diam| {mt["state5"]["macro"]["absdiam"]:.1f} clean C5 {mt["clean"]["macro"]["C5"]:.1f} det {det_rate(ok, ds.cat[idx])} {time.time() - t0:.0f}s', flush=True)
    choice = {d: max((1, 2), key=lambda s: res['runs'][f'{d}_x{s}']['metrics']['score']) for d in DETS}
    best = min(DETS, key=lambda d: res['runs'][f'{d}_x{choice[d]}']['metrics']['state5']['macro']['absdiam'])
    res.update(scale_choice=choice, best_classical=best, script_sha256=sha(__file__), prereg_sha256=sha(OUT / 'classical_prereg.json'), written=time.strftime('%Y-%m-%d %H:%M:%S'))
    (OUT / 'classical_val.json').write_text(json.dumps(res, indent=1), encoding='utf8'); print('choice', choice, 'best', best)

def run_test(pool):
    import amodal_train as M, amodal_eval_deep as DE
    for f in ['final_freeze.json', 'classical_prereg.json', 'classical_val.json']: assert (OUT / f).exists(), f
    rp = OUT / 'test/classical_results.json'; assert not rp.exists(), 'classical TEST baselines already evaluated once'
    V = json.loads((OUT / 'classical_val.json').read_text(encoding='utf8')); ds = M.Frames('test', False)
    idx = np.where(((ds.cat < 4) & ds.valid & np.isfinite(ds.m['amodal_target']).all(1)) | (ds.cat == 4))[0]
    sel, ref, dist, kind = DE.build(ds); U = np.union1d(idx, sel); pos = {int(j): n for n, j in enumerate(U)}
    res = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), n=int(len(idx)), n_deep=int(len(sel)), val_choice=V['scale_choice'], best_classical=V['best_classical'], script_sha256=sha(__file__), runs={})
    for det in DETS:
        sc = V['scale_choice'][det]; R = detect(M.DATA / 'test_images.npy', U, sc, det, pool); P, ok = to_params(R)
        Pi = P[[pos[int(j)] for j in idx]]; oki = ok[[pos[int(j)] for j in idx]]; Ps = P[[pos[int(j)] for j in sel]]
        res['runs'][det] = dict(scale=sc, metrics=M.metrics(dict(pupil=Pi, presence=oki.astype(np.float32)), ds, idx), detection_rate=det_rate(oki, ds.cat[idx]),
                                metrics_detected_only=M.metrics(dict(pupil=Pi[oki], presence=oki[oki].astype(np.float32)), ds, idx[oki]), deep=DE.summarize(Ps, ds, sel, ref, dist, kind))
        print(det, 'x', sc, {c: round(res['runs'][det]['metrics'][c]['macro']['C5'], 1) for c in ['clean', 'touch', 'state5']}, 'state5 |diam|', round(res['runs'][det]['metrics']['state5']['macro']['absdiam'], 1), flush=True)
    rp.write_text(json.dumps(res, indent=1), encoding='utf8'); report_test()

def report_test():
    # 2026-11-06 fix: decisions are computed from the SAVED json (string subject keys on both sides). The first version mixed int keys
    # (in-memory classical metrics) with str keys (test_results.json) -> empty intersection. Detection results were not affected/rerun.
    res = json.loads((OUT / 'test/classical_results.json').read_text(encoding='utf8')); V = dict(best_classical=res['best_classical'])
    T = json.loads((OUT / 'test/test_results.json').read_text(encoding='utf8')); b = res['runs'][V['best_classical']]['metrics']['state5']['subjects']
    def tts(q): sub = set.intersection(*[set(T[f'tts_s{i}']['state5']['subjects']) for i in range(3)]); return {s: float(np.mean([T[f'tts_s{i}']['state5']['subjects'][s][q] for i in range(3)])) for s in sub}
    rep = dict(best_classical=V['best_classical'], B1_state5_absdiam=subj_rule(tts('absdiam'), {s: v['absdiam'] for s, v in b.items()}),
               B2_state5_C5=subj_rule(tts('C5'), {s: v['C5'] for s, v in b.items()}, higher=True))
    (OUT / 'test/classical_report.json').write_text(json.dumps(rep, indent=1), encoding='utf8'); print(json.dumps(rep, indent=1))

def run_dk(pool):
    import amodal_dik_eval as DK
    for f in ['classical_prereg.json', 'classical_val.json', 'dkocc/dkocc_results.json']: assert (OUT / f).exists(), f
    rp = OUT / 'dkocc/classical_results.json'; assert not rp.exists(), 'classical DK-Occ baselines already evaluated once'
    V = json.loads((OUT / 'classical_val.json').read_text(encoding='utf8')); mz = np.load(DK.C / 'meta.npz'); m = {k: mz[k] for k in mz.files}; idx = np.arange(len(m['rec']))
    res = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), n=int(len(idx)), val_choice=V['scale_choice'], best_classical=V['best_classical'], script_sha256=sha(__file__), runs={})
    for det in DETS:
        sc = V['scale_choice'][det]; R = detect(DK.C / 'images.npy', idx, sc, det, pool); P, ok = to_params(R)
        res['runs'][det] = dict(scale=sc, metrics=DK.score(P, m), detection_rate={k: float(ok[m['kind'] == k].mean() * 100) for k in ['occ', 'clean']})
        print(det, 'x', sc, {c: round(v['macro']['absdiam'], 1) for c, v in res['runs'][det]['metrics'].items()}, 'clean C5', round(res['runs'][det]['metrics']['clean']['macro']['C5'], 1), res['runs'][det]['detection_rate'], flush=True)
    rp.write_text(json.dumps(res, indent=1), encoding='utf8')
    R0 = json.loads((OUT / 'dkocc/dkocc_results.json').read_text(encoding='utf8'))
    sub = set.intersection(*[set(R0[f'tts_s{i}']['occ']['subjects']) for i in range(3)]); tts = {t: float(np.mean([R0[f'tts_s{i}']['occ']['subjects'][t]['absdiam'] for i in range(3)])) for t in sub}
    b = res['runs'][V['best_classical']]['metrics']['occ']['subjects']
    rep = dict(best_classical=V['best_classical'], B3_occ_absdiam=subj_rule(tts, {t: v['absdiam'] for t, v in b.items()}))
    (OUT / 'dkocc/classical_report.json').write_text(json.dumps(rep, indent=1), encoding='utf8'); print(json.dumps(rep, indent=1))

if __name__ == '__main__':
    import multiprocessing as mp
    sys.path.insert(0, str(HERE))
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['val', 'test', 'dkocc', 'report-test']); ap.add_argument('--workers', type=int, default=16); a = ap.parse_args()
    if a.mode == 'report-test': report_test(); sys.exit(0)
    with mp.get_context('spawn').Pool(a.workers) as pool:
        {'val': run_val, 'test': run_test, 'dkocc': run_dk}[a.mode](pool)
