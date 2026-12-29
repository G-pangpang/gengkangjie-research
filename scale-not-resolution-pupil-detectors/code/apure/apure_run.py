"""Run every pre-registered arm on APURE. Annotations, Pupil Labs tables and labels are never read here.

Refuses to start unless research/apure_protocol/protocol.json exists and every hash it records (this file, the decoder,
the frozen v1.0 / v1.1 code, the annotation set) still matches.

Arms (frame sets fixed in the protocol):
  static, per video
    v10:<m>   MH-Canon v1.0 (mh_canon.MHCanon, frozen 2026-11-04); m in original, replay_s0, replay_s1, replay_s2, ritnet
    v11:<m>   MH-Canon v1.1 V1 (v11_run.make(m, 'v11b'), frozen 2026-11-11); m in original, replay_s0, ritnet
    classic   PuRe, PuRe-wide, ElSe, ExCuSe (pure_baseline, PyPupilEXT 0.0.1; author defaults / fixed wide prior)
    frames: annotated frames of that video; DENSE_ARMS additionally every DENSE_STRIDE-th decodable frame.
  video, per video, every decodable frame in order (60 Hz)
    track     MH-Canon v1.1 V2 tracker (v11_track.Tracker(v11_run.make('original','v11b'), redetect_every=30, rule='c'))
    purest    PuReST (PyPupilEXT), reset at the start of each video
Decoder: apure_video.frames (v3). Each annotated frame is checked pixel-identical to the frozen PNG.
Output: research/apure_run/<arm>/<video key>.npz, resumable per (arm, video); log research/apure_run/run_log.jsonl.

  python -I apure_run.py [--workers 2] [--arms ...]      (shared venv; run from any folder)
"""
import sys, json, time, argparse, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
import acommon as C   # puts the binocular code on sys.path (read-only)
import numpy as np, cv2
import apure_video as AV

ROOT_DATA = Path(r'F:\瞳孔数据集\APURE\extracted')
PROT = C.RES / 'apure_protocol'
OUT = C.RES / 'apure_run'
DENSE_STRIDE = 4                                   # 15 Hz
STATIC_ARMS = ['v10:original', 'v10:replay_s0', 'v10:replay_s1', 'v10:replay_s2', 'v10:ritnet', 'v11:original', 'v11:replay_s0', 'v11:ritnet', 'classic']
DENSE_ARMS = ['v10:original', 'classic']
VIDEO_ARMS = ['track', 'purest']
RUN_CODE = ['apure_run.py', 'apure_video.py', 'acommon.py']


def vkey(v): return v.replace('/', '__').replace(' ', '_')


def code_hashes(): return {n: C.sha(HERE / n) for n in RUN_CODE}


def check_protocol():
    p = PROT / 'protocol.json'
    assert p.exists(), 'protocol.json missing: the APURE protocol is not frozen; nothing may run'
    proto = json.loads(p.read_text(encoding='utf8'))
    assert proto['run']['code_sha256'] == code_hashes(), 'run code changed after the freeze'
    for f, h in proto['frozen_dependencies'].items():
        assert C.sha(Path(f)) == h, f'frozen dependency changed: {f}'
    assert C.sha(PROT / 'annotation_set.json') == proto['annotation_set_sha256']
    return proto


def annotated_frames():
    aset = json.loads((PROT / 'annotation_set.json').read_text(encoding='utf8')); out = {}
    for it in aset['items']: out.setdefault(it['video'], {})[it['frame']] = it['item']
    return out


def png(item):
    return cv2.imdecode(np.fromfile(str(PROT / 'frames' / f'{item:04d}.png'), np.uint8), cv2.IMREAD_GRAYSCALE)


def build_static(arm):
    kind, _, m = arm.partition(':')
    if kind == 'v10':
        import mh_canon as MH
        if m == 'ritnet':
            import backbone_ritnet as BR
            b = BR.RITnet(); det = MH.MHCanon(b, BR.source_scale(b)['median'])
        else:
            import backbones as BB, mh_run as MR
            det = MH.MHCanon(BB.DeepVOG(m), MR.d_src())
        return (lambda im: det(im)), MH.MHCanon.FIELDS
    if kind == 'v11':
        import v11_run as VR, mh_canon_v11 as V
        det = VR.make(m, 'v11b'); return (lambda im: det(im)), V.MHCanonV11.FIELDS
    if kind == 'classic':
        import pure_env, pure_baseline as PB   # noqa: F401  (pure_env appends the PyPupilEXT site-packages)
        dets = {c: PB.make(c) for c in PB.CONFIGS}; return (lambda im: PB.detect_all(dets, np.ascontiguousarray(im))), None
    raise KeyError(arm)


def static_job(arm, video):
    import torch; torch.set_num_threads(2)
    dest = OUT / arm.replace(':', '_') / f'{vkey(video)}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ann = annotated_frames().get(video, {}); dense = arm in DENSE_ARMS
    want = (lambda i: i in ann or i % DENSE_STRIDE == 0) if dense else (lambda i: i in ann)
    fn, fields = build_static(arm); rows = []; idx = []; t = time.time(); checked = 0
    for i, im in AV.frames(ROOT_DATA / video, want):
        if i in ann: assert np.array_equal(im, png(ann[i])), f'decoded frame differs from frozen PNG: {video} {i}'; checked += 1
        rows.append(fn(im)); idx.append(i)
    sec = time.time() - t
    if fields is None:
        import pure_baseline as PB; arr = PB.pack(rows, (len(rows),))
    else:
        arr = {k: np.array([r[k] for r in rows]) for k in fields}
    _save(dest, idx=np.array(idx), seconds=sec, annotated_checked=checked, **arr)
    _log(dict(arm=arm, video=video, n=len(idx), annotated_checked=checked, seconds=round(sec, 1)))
    return str(dest)


def video_job(arm, video):
    import torch; torch.set_num_threads(2)
    dest = OUT / arm / f'{vkey(video)}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ann = annotated_frames().get(video, {}); t = time.time(); checked = 0
    if arm == 'track':
        import v11_run as VR, v11_track as VT
        tr = VT.Tracker(VR.make('original', 'v11b'), redetect_every=30, rule='c')
        acc = {k: [] for k in ('idx', 'found', 'centre', 'conf', 'forwards', 'mode', 'major')}
        for i, im in AV.frames(ROOT_DATA / video):
            if i in ann: assert np.array_equal(im, png(ann[i])); checked += 1
            r = tr(im); st = tr.state
            acc['idx'].append(i); acc['found'].append(bool(r['found'])); acc['centre'].append(np.asarray(r['centre'], float)[:2]); acc['conf'].append(float(r['conf']))
            acc['forwards'].append(int(r['forwards'])); acc['mode'].append(int(r['mode'])); acc['major'].append(float(st[1]) if st is not None else np.nan)
        arr = {k: np.array(v) for k, v in acc.items()}
    elif arm == 'purest':
        import pure_env as PE
        st = PE.pp.PuReST(); rows = []; idx = []
        for i, im in AV.frames(ROOT_DATA / video):
            if i in ann: assert np.array_equal(im, png(ann[i])); checked += 1
            t1 = time.perf_counter(); p = st.run(np.ascontiguousarray(im)); rows.append([*p.center, *p.size, p.angle, p.confidence, 1e3 * (time.perf_counter() - t1)]); idx.append(i)
        s = np.array(rows); arr = dict(idx=np.array(idx), purest_centre=s[:, 0:2], purest_size=s[:, 2:4], purest_angle=s[:, 4], purest_conf=s[:, 5], purest_ms=s[:, 6].astype(np.float32))
    else:
        raise KeyError(arm)
    sec = time.time() - t
    _save(dest, seconds=sec, annotated_checked=checked, **arr)
    _log(dict(arm=arm, video=video, n=int(len(arr['idx'])), annotated_checked=checked, seconds=round(sec, 1)))
    return str(dest)


def _save(dest, **arr):
    """Atomic write: a power loss can leave only the temporary file, never a truncated result that resume would skip."""
    import os
    tmp = dest.with_name(dest.stem + '.partial.npz'); np.savez_compressed(tmp, **arr); os.replace(tmp, dest)


def _log(rec):
    rec['utc'] = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()); OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'run_log.jsonl').open('a', encoding='utf8') as fh: fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print('DONE', json.dumps(rec, ensure_ascii=False), flush=True)


def jobs(arms):
    videos = sorted(annotated_frames()); js = []
    order = [a for a in STATIC_ARMS if a not in DENSE_ARMS] + [a for a in DENSE_ARMS] + VIDEO_ARMS   # annotated-only arms first
    for a in order:
        if arms and a not in arms: continue
        for v in videos: js.append((static_job if a not in VIDEO_ARMS else video_job, a, v))
    return js


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--arms', nargs='*'); a = ap.parse_args()
    proto = check_protocol(); print('protocol verified, frozen', proto['frozen_utc'], flush=True)
    from concurrent.futures import ProcessPoolExecutor, as_completed
    js = jobs(a.arms)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(fn, arm, v): (arm, v) for fn, arm, v in js}
        for fut in as_completed(futs):
            try: fut.result()
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('APURE_RUN_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
