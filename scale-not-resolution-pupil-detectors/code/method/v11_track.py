"""V2 of the v1.1 protocol: canonical-scale tracking on development VIDEOS (labels read only for scoring at the end).

Tracker (rules fixed in v11_开发协议.md; the exact re-initialisation used is written here before any result):
  frame t with a state (centre c, major axis d, confidence q):
      one forward at view scale s = clip(d_src / d, [0.5*s1, max(6, s1)]) centred on c.
      accept if a pupil is reported in-image AND conf >= 0.5*q AND 1/1.5 <= d_new/d <= 1.5  -> 1 forward, state updated
  otherwise (no state, or the tracking step was rejected): run full MH-Canon v1.1-dev (V1) on this frame;
      if it yields an in-image pupil and found_any, the state is (re)set from it, else the state is cleared.
  found flag: backbone default flag of the accepted view (tracking) or V1 found_any (re-initialisation).

Dev videos: LPW subject 1 (1.avi, 4.avi, 9.avi; 2000 frames each, 95 fps, 640x480, per-frame GT centre), under the
scale_sweep FOV transform f in {1.0, 0.5, 2.0} applied identically to every frame of a video.
Baseline: per-frame V1 on every 5th frame (same frames used for the paired comparison).
  python v11_track.py [--backbones original ritnet] [--workers 2]
Output: research/v11_dev_20261111/track/<backbone>/<video>_f<f>.npz ; scoring: python v11_track.py --score
"""
import common
import sys, time, json, argparse
from pathlib import Path
import numpy as np, cv2, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import mh_canon_v11 as V
from mh_canon import lb_params
import scale_sweep as S
import v11_run as VR

LPW = common.ROOT / 'data' / 'raw' / 'LPW' / '1'
VIDEOS = ['1', '4', '9']
FOVS = [1.0, 0.5, 2.0]
BASE_STRIDE = 5
OUT = VR.OUT / 'track'


class Tracker:
    """redetect_every=K (added 2026-11-11 after the first LPW run, development data): every K-th frame the full V1 is
    also run; if it finds an in-image pupil that is farther than half a pupil diameter from the tracked centre and has
    higher confidence, the tracker switches to it (guards against lock-on to a wrong structure). K=0 = first version."""
    def __init__(self, canon, conf_drop=0.5, size_jump=1.5, redetect_every=30, rule='a'):
        """rule 'a' (first K>0 version): switch at a re-detection frame only if the V1 centre is > half a diameter away
        and V1 is more confident.  rule 'b' (2026-11-11, after diagnosing border-truncated large pupils on LPW f=2):
        (i) when the tracking view is a zoom-out view (s < s1) the letterbox view is also evaluated and the more
        confident acceptable result is kept; (ii) at a re-detection frame V1 replaces the track whenever it is more
        confident (no distance condition)."""
        # rule 'c' (2026-11-11, cost fix for 'b'): in the zoom-out regime only the view type that won last time is run;
        # both are compared every CHECK_EVERY frames or whenever the single view fails the acceptance tests.
        self.m = canon; self.conf_drop = conf_drop; self.size_jump = size_jump; self.K = redetect_every; self.rule = rule; self.state = None; self.t = 0
        self.CHECK_EVERY = 10; self.winner = 'zoom'

    def __call__(self, im):
        H, W = im.shape; m = self.m; m.s1 = lb_params(H, W, m.VW, m.VH)[0]; self.t += 1
        lo, hi = m.p['zoom_out_floor'] * m.s1, max(m.p['max_up'], m.s1)
        if self.state is not None:
            c, d, q = self.state; s = float(np.clip(m.d_src / max(d, 1e-3), lo, hi)); extra = 0; fill = float(np.median(im))
            centre_img = np.array([(W - 1) / 2, (H - 1) / 2])
            zoom_out = s < m.s1 * (1 - 1e-9)
            if self.rule == 'c' and zoom_out and self.winner == 'lb' and self.t % self.CHECK_EVERY:
                f, ok, conf, e = m._run(im, m.s1, centre_img, fill)
            else:
                f, ok, conf, e = m._run(im, s, c, fill)
            good = lambda ok_, conf_, e_: ok_ and conf_ >= self.conf_drop * q and 1 / self.size_jump <= float(np.max(e_[2:4])) / d <= self.size_jump
            both = zoom_out and (self.rule == 'b' or (self.rule == 'c' and (self.t % self.CHECK_EVERY == 0 or not good(ok, conf, e))))
            if both:
                if self.rule == 'c' and self.winner == 'lb' and self.t % self.CHECK_EVERY:
                    f2, ok2, conf2, e2 = m._run(im, s, c, fill); alt = 'zoom'; cur = 'lb'
                else:
                    f2, ok2, conf2, e2 = m._run(im, m.s1, centre_img, fill); alt = 'lb'; cur = 'zoom'
                extra = 1
                if ok2 and (not ok or conf2 > conf): f, ok, conf, e = f2, ok2, conf2, e2; self.winner = alt
                else: self.winner = cur
            if ok:
                dn = float(np.max(e[2:4]))
                if conf >= self.conf_drop * q and 1 / self.size_jump <= dn / d <= self.size_jump:
                    if self.K and self.t % self.K == 0:
                        r = m(im)
                        far = np.linalg.norm(r['centre'] - e[:2]) > .5 * dn if self.rule == 'a' else True   # rules b, c: no distance condition
                        if r['found_any'] and np.isfinite(r['centre']).all() and far and r['conf'] > conf:
                            self.state = (r['centre'].copy(), float(np.max(r['axes'])), r['conf'])
                            return dict(found=True, centre=r['centre'], conf=r['conf'], forwards=1 + extra + r['forwards'], mode=2)
                        self.state = (e[:2].copy(), dn, conf)
                        return dict(found=bool(f), centre=e[:2], conf=conf, forwards=1 + extra + r['forwards'], mode=1)
                    self.state = (e[:2].copy(), dn, conf)
                    return dict(found=bool(f), centre=e[:2], conf=conf, forwards=1 + extra, mode=1)
            nf0 = 1 + extra
        else:
            nf0 = 0
        r = m(im); ok = r['found_any'] and np.isfinite(r['centre']).all()
        self.state = (r['centre'].copy(), float(np.max(r['axes'])), r['conf']) if ok else None
        return dict(found=bool(r['found_any']), centre=r['centre'], conf=r['conf'], forwards=nf0 + r['forwards'], mode=0)


def frames(video):
    cap = cv2.VideoCapture(str(LPW / f'{video}.avi'))
    while True:
        ok, fr = cap.read()
        if not ok: break
        yield cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    cap.release()


def gt(video):
    return np.loadtxt(LPW / f'{video}.txt')


def job(backbone, video, fov, K=30, out=None, rule='a', variant='v11'):
    torch.set_num_threads(2)
    out = out or OUT
    dest = out / backbone / f'{video}_f{fov}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    g = gt(video); canon = VR.make(backbone, variant); tr = Tracker(VR.make(backbone, variant), redetect_every=K, rule=rule)
    T = dict(centre=[], found=[], forwards=[], mode=[], gt=[], sec=[]); B = dict(idx=[], centre=[], found=[], forwards=[], sec=[])
    for i, im in enumerate(frames(video)):
        if i >= len(g): break
        x, gi = S.transform(im, g[i], 'fov', fov)
        t0 = time.perf_counter(); r = tr(x); T['sec'].append(time.perf_counter() - t0)
        for k in ['centre', 'found', 'forwards', 'mode']: T[k].append(r[k])
        T['gt'].append(gi)
        if i % BASE_STRIDE == 0:
            t0 = time.perf_counter(); rb = canon(x); B['sec'].append(time.perf_counter() - t0)
            B['idx'].append(i); B['centre'].append(rb['centre']); B['found'].append(rb['found_any']); B['forwards'].append(rb['forwards'])
        if (i + 1) % 500 == 0: print('TRACK', backbone, video, fov, i + 1, flush=True)
    np.savez_compressed(dest, **{'t_' + k: np.array(v) for k, v in T.items()}, **{'b_' + k: np.array(v) for k, v in B.items()})
    print('TRACK_DONE', backbone, video, fov, flush=True); return str(dest)


def score(backbones, out=None):
    """Primary scoring (fixed 2026-11-11 before the K=30 re-run was scored): frames whose GT centre lies >=5% inside the
    (transformed) 640x480 frame, as in the scale-sweep eval set; all-frame numbers are reported too."""
    out = out or OUT; res = {}
    for bb in backbones:
        for f in sorted((out / bb).glob('*.npz')):
            z = dict(np.load(f)); k = float(f.stem.split('_f')[1]); g = z['t_gt']
            inn = (g[:, 0] >= 32) & (g[:, 0] <= 608) & (g[:, 1] >= 24) & (g[:, 1] <= 456)
            et = np.linalg.norm(np.where(z['t_found'][:, None], z['t_centre'], np.nan) - g, axis=1) / k; et[~np.isfinite(et)] = 1e9
            bi = z['b_idx']; eb = np.linalg.norm(np.where(z['b_found'][:, None], z['b_centre'], np.nan) - g[bi], axis=1) / k; eb[~np.isfinite(eb)] = 1e9
            sub = inn[bi]
            res[f'{bb}/{f.stem}'] = dict(in_frame=round(float(inn.mean()), 3), track_c5_in=round(float((et[bi][sub] <= 5).mean()) * 100, 2), perframe_c5_in=round(float((eb[sub] <= 5).mean()) * 100, 2),
                                         track_c5_all=round(float((et <= 5).mean()) * 100, 2), track_c5_sub=round(float((et[bi] <= 5).mean()) * 100, 2),
                                         perframe_c5_sub=round(float((eb <= 5).mean()) * 100, 2), track_forwards=round(float(z['t_forwards'].mean()), 3),
                                         perframe_forwards=round(float(z['b_forwards'].mean()), 3), track_ms=round(float(np.mean(z['t_sec'])) * 1000, 1),
                                         perframe_ms=round(float(np.mean(z['b_sec'])) * 1000, 1), reinit_rate=round(float((z['t_mode'] == 0).mean()), 4),
                                         switch_rate=round(float((z['t_mode'] == 2).mean()), 4))
    common.dump(out / 'track_results.json', res); print(json.dumps(res, indent=1)); return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--backbones', nargs='*', default=['original', 'ritnet']); ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--score', action='store_true'); ap.add_argument('--smoke', action='store_true'); ap.add_argument('--K', type=int, default=30)
    ap.add_argument('--rule', default='a', choices=['a', 'b', 'c']); ap.add_argument('--variant', default='v11'); a = ap.parse_args()
    out = OUT if a.K == 0 else VR.OUT / (f'track_K{a.K}' + ('' if a.rule == 'a' else a.rule) + ('' if a.variant == 'v11' else '_' + a.variant))
    if a.score: score(a.backbones, out); return
    if a.smoke:
        import itertools
        g = gt('1'); tr = Tracker(VR.make('original')); t = time.time(); fw = []
        for i, im in enumerate(itertools.islice(frames('1'), 200)):
            r = tr(im); fw.append(r['forwards'])
        print('smoke forwards/frame', np.mean(fw), 'sec', round(time.time() - t, 1)); return
    jobs = [(bb, v, f) for bb in a.backbones for v in VIDEOS for f in FOVS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(job, *j, a.K, out, a.rule, a.variant): j for j in jobs}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('TRACK_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
