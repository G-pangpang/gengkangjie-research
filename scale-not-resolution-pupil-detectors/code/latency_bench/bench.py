"""Latency benchmark of the frozen MH-Canon v1.0 / v1.1 / v1.1 tracking with 3DeepVOG (batch 1, end to end per image).

  python bench.py --device cuda --out <dir> [--max-images 0] [--video-frames 3000] [--threads 4] [--tag gpu]
  python bench.py --device cpu  --out <dir> --max-images 100 --video-frames 1000 --tag cpu

Timing = wall clock of one call, from the uint8 grey image in memory to the ellipse in native pixels (preprocessing,
network passes, post-processing, ellipse fitting, view warping, arbitration). Image decoding is excluded.
On CUDA, torch.cuda.synchronize() brackets every call. Methods are run in rotating order per image.
Each distinct image shape is warmed up (all methods) before timing, because the detector builds one resize
pipeline per input shape.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys, json, time, argparse, platform, hashlib
from pathlib import Path
import numpy as np, cv2, torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import det3d
import mh_canon as MH
import mh_canon_v11 as V
from track_frozen import Tracker

D_SRC = 43.925716400146484                      # frozen d_src (research/v2_phase0_20261104/source_scale.json)
SETS = ['pupilext', 'aria', 'spectrosense', 'apure']
VIDEOS = {'lpw_1': 'videos/lpw_1.avi', 'apure_10F_audio_left': 'videos/apure_10F_audio_eye_left.mp4'}


def cpu_name():
    try:
        for l in open('/proc/cpuinfo', encoding='utf8'):
            if l.startswith('model name'): return l.split(':', 1)[1].strip()
    except OSError: pass
    return platform.processor()


def load_set(name, limit):
    fs = sorted((HERE / 'images' / name).iterdir())
    if limit: fs = fs[:limit]
    return [f.name for f in fs], [cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_GRAYSCALE) for f in fs]


def video_frames(path, n):
    cap = cv2.VideoCapture(str(HERE / path)); out = []
    while len(out) < n:
        ok, fr = cap.read()
        if not ok: break
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release(); return out


def summ(ms, fw=None):
    a = np.asarray(ms, float)
    r = dict(n=int(a.size), median_ms=round(float(np.median(a)), 3), mean_ms=round(float(a.mean()), 3), p10_ms=round(float(np.percentile(a, 10)), 3),
             p90_ms=round(float(np.percentile(a, 90)), 3), fps_from_mean=round(1000 / float(a.mean()), 2))
    if fw is not None: f = np.asarray(fw, float); r.update(passes_mean=round(float(f.mean()), 3), ms_per_pass=round(float(a.sum() / f.sum()), 3))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--device', default='cuda'); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--max-images', type=int, default=0); ap.add_argument('--video-frames', type=int, default=3000)
    ap.add_argument('--out', required=True); ap.add_argument('--tag', default=None)
    ap.add_argument('--sets', default=','.join(SETS)); ap.add_argument('--no-video', action='store_true'); a = ap.parse_args()
    dev = a.device; tag = a.tag or dev; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if dev == 'cuda': assert torch.cuda.is_available(), 'CUDA not available'
    sync = (lambda: torch.cuda.synchronize()) if dev == 'cuda' else (lambda: None)
    det = det3d.Detector(dev, a.threads); b = det3d.DeepVOG(det)
    m10 = MH.MHCanon(b, D_SRC); m11 = V.MHCanonV11(b, D_SRC, h1_candidate=False)      # v11b = frozen v1.1
    meth = {'legacy': lambda im: (b.legacy(im), 1), 'v10': lambda im: (lambda r: (r, r['forwards']))(m10(im)), 'v11': lambda im: (lambda r: (r, r['forwards']))(m11(im))}
    env = dict(tag=tag, host=platform.node(), python=sys.version.split()[0], numpy=np.__version__, cv2=cv2.__version__, cpu=cpu_name(),
               gpu=torch.cuda.get_device_name(0) if dev == 'cuda' else None, detector=det.info,
               code_sha256={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ['mh_canon.py', 'mh_canon_v11.py', 'track_frozen.py', 'det3d.py', 'bench.py']})
    print('ENV', json.dumps(env), flush=True)
    res = dict(env=env, images={}, videos={}); raw = {}

    def timed(fn, im):
        sync(); t = time.perf_counter(); r, fw = fn(im); sync(); return (time.perf_counter() - t) * 1000, r, fw

    for s in a.sets.split(','):
        names, ims = load_set(s, a.max_images); shapes = sorted({im.shape for im in ims})
        for shp in shapes:                                     # warm-up per shape (untimed)
            im = next(x for x in ims if x.shape == shp)
            for _ in range(3):
                for k in meth: meth[k](im)
        T = {k: [] for k in meth}; F = {k: [] for k in meth}; C = {k: [] for k in ['v10', 'v11']}; FB = []
        order = list(meth)
        for i, im in enumerate(ims):
            for k in order[i % 3:] + order[:i % 3]:
                ms, r, fw = timed(meth[k], im); T[k].append(ms); F[k].append(fw)
                if k in C: C[k].append(np.asarray(r['centre'], float))
                if k == 'v11': FB.append(bool(r['used_fallback']))
        fb = np.array(FB); t11 = np.array(T['v11']); f11 = np.array(F['v11'])
        res['images'][s] = dict(n_images=len(ims), shapes=[list(x) for x in shapes], **{k: summ(T[k], F[k]) for k in meth},
                                v11_fallback_rate=round(float(fb.mean()), 4),
                                v11_without_fallback=summ(t11[~fb], f11[~fb]) if (~fb).any() else None, v11_with_fallback=summ(t11[fb], f11[fb]) if fb.any() else None)
        raw[f'{s}_names'] = np.array(names); raw[f'{s}_v11_fallback'] = fb
        for k in meth: raw[f'{s}_{k}_ms'] = np.array(T[k]); raw[f'{s}_{k}_passes'] = np.array(F[k])
        for k in C: raw[f'{s}_{k}_centre'] = np.array(C[k])
        print('IMAGES', s, json.dumps(res['images'][s]), flush=True)

    for vname, path in ([] if a.no_video else VIDEOS.items()):
        frames = video_frames(path, a.video_frames)
        if not frames: print('VIDEO_MISSING', vname, flush=True); continue
        for _ in range(3): b.legacy(frames[0]); m11(frames[0])
        tr = Tracker(V.MHCanonV11(b, D_SRC, h1_candidate=False), redetect_every=30, rule='c')
        tt, tf, lt, vt, vf = [], [], [], [], []
        for i, im in enumerate(frames):
            sync(); t = time.perf_counter(); r = tr(im); sync(); tt.append((time.perf_counter() - t) * 1000); tf.append(r['forwards'])
            ms, _, _ = timed(meth['legacy'], im); lt.append(ms)
            if i % 10 == 0: ms, _, fw = timed(meth['v11'], im); vt.append(ms); vf.append(fw)
        res['videos'][vname] = dict(n_frames=len(frames), shape=list(frames[0].shape), tracking=summ(tt, tf), legacy=summ(lt, [1] * len(lt)), v11_every10th=summ(vt, vf))
        raw[f'{vname}_track_ms'] = np.array(tt); raw[f'{vname}_track_passes'] = np.array(tf); raw[f'{vname}_legacy_ms'] = np.array(lt)
        print('VIDEO', vname, json.dumps(res['videos'][vname]), flush=True)

    (out / f'latency_{tag}.json').write_text(json.dumps(res, indent=1), encoding='utf8')
    np.savez_compressed(out / f'latency_{tag}_raw.npz', **raw)
    print('LATENCY_DONE', tag, flush=True)


if __name__ == '__main__':
    main()
