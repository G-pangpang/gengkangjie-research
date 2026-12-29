"""Predict every frame of both PupilEXT cameras with all pre-registered arms (labels/annotations never read here).
Protocol: research/v2_external_20261105/pupilext/protocol.json (must exist and match before anything runs)."""
import common
import sys, json, time, argparse, hashlib
from pathlib import Path
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import pupilext_data as X
import pupilext_protocol as PR
import mh_canon as MH

MODELS = ['original', 'replay_s0', 'replay_s1', 'replay_s2']
OUTP = X.OUTX / 'pred'


def code_sha():
    here = Path(__file__).parent
    return json.dumps({n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ['pupilext_run.py', 'pupilext_data.py', 'mh_canon.py', 'backbones.py', 'backbone_ritnet.py', 'pure_baseline.py', 'pure_env.py']})


def mh_job(arm, cam):
    torch.set_num_threads(2); dest = OUTP / arm / f'{cam}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if arm == 'ritnet':
        import backbone_ritnet as BR
        b = BR.RITnet(); m = MH.MHCanon(b, BR.source_scale(b)['median'])
    else:
        import backbones as BB, mh_run as MR
        m = MH.MHCanon(BB.DeepVOG(arm), MR.d_src())
    acc = {k: [] for k in MH.MHCanon.FIELDS}; ts = []; t = time.time()
    for i, tstamp, im in X.frames(cam):
        r = m(im); ts.append(tstamp)
        for k in acc: acc[k].append(r[k])
        if (i + 1) % 500 == 0: print('PX', arm, cam, i + 1, round(time.time() - t), flush=True)
    np.savez_compressed(dest, timestamps=np.array(ts), shapes=np.tile([1536, 2048], (len(ts), 1)), seconds=time.time() - t, code_sha256=code_sha(), **{k: np.array(v) for k, v in acc.items()})
    print('PX_DONE', arm, cam, len(ts), round(time.time() - t), flush=True); return str(dest)


def classic_job(cam):
    dest = OUTP / 'classic' / f'{cam}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    import pure_baseline as PB
    dets = {c: PB.make(c) for c in PB.CONFIGS}; st = PB.pp.PuReST(); rows = []; srow = []; ts = []; t = time.time()
    for i, tstamp, im in X.frames(cam):
        im = np.ascontiguousarray(im); rows.append(PB.detect_all(dets, im)); ts.append(tstamp)
        t1 = time.perf_counter(); p = st.run(im); srow.append([*p.center, *p.size, p.angle, p.confidence, 1e3 * (time.perf_counter() - t1)])
        if (i + 1) % 500 == 0: print('PX classic', cam, i + 1, round(time.time() - t), flush=True)
    s = np.array(srow)
    np.savez_compressed(dest, timestamps=np.array(ts), shapes=np.tile([1536, 2048], (len(ts), 1)), seconds=time.time() - t, code_sha256=code_sha(),
                        purest_centre=s[:, 0:2], purest_size=s[:, 2:4], purest_angle=s[:, 4], purest_conf=s[:, 5], purest_ms=s[:, 6].astype(np.float32),
                        **PB.pack(rows, (len(rows),)))
    print('PX_DONE classic', cam, len(ts), round(time.time() - t), flush=True); return str(dest)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=3); a = ap.parse_args()
    PR.build()   # asserts the frozen protocol / annotation set are unchanged
    torch.backends.cudnn.benchmark = False
    jobs = [(classic_job, (c,)) for c in X.CAMS] + [(mh_job, (m, c)) for m in MODELS + ['ritnet'] for c in X.CAMS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(fn, *args): (fn.__name__, args) for fn, args in jobs}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('PX_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
