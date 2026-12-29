"""Predict the 300 frozen Aria (AEA) annotation items with every arm of the frozen protocol (annotations never read).

  python aria_run.py [--workers 3]

Checks the frozen protocol and annotation-set sha256 and every frame file. Arms as in spectrosense_run.py:
  <model>_v10, <model>_v11 (model in original, replay_s0..s2, ritnet), classic (PuRe, PuRe-wide, ElSe, ExCuSe),
  video: for each item, the same eye half of ET records [k-60, k] is decoded in order from the VRS file; the v1.1
  tracker (3DeepVOG original, rule c, K=30) and PuReST run on the sequence; outputs at record k are kept and the decoded
  half at k is checked to be pixel-identical to the exported annotation frame.
Outputs: research/v2_external4_aria_20261112/pred/<arm>.npz (row k = item k).
"""
import common
import json, time, argparse, hashlib
from pathlib import Path
import numpy as np, torch
from concurrent.futures import ProcessPoolExecutor, as_completed
import spectrosense_run as SR

D = common.ROOT / 'research' / 'v2_external4_aria_20261112'
ANN = D / 'annotation'; PRED = D / 'pred'; VRS = Path(r'F:\瞳孔数据集\Aria\vrs')
MODELS = SR.MODELS; WARMUP = 60
SR.D, SR.ANN, SR.PRED = D, ANN, PRED   # reuse spectrosense_run's checks/load/mh_job/classic_job on the Aria folders


def code_sha():
    here = Path(__file__).parent
    return json.dumps({n: SR.sha(here / n) for n in ['aria_run.py', 'aria_set.py', 'spectrosense_run.py', 'mh_canon.py', 'mh_canon_v11.py', 'v11_run.py', 'v11_track.py', 'backbones.py', 'backbone_ritnet.py', 'pure_baseline.py', 'pure_env.py']})


SR.code_sha = code_sha


def video_job():
    dest = PRED / 'video.npz'
    if dest.exists(): return str(dest)
    PRED.mkdir(parents=True, exist_ok=True); items = SR.checks(); torch.set_num_threads(2)
    import v11_run as VR, v11_track as VT, pure_baseline as PB, aria_set as AS
    out = dict(item=[], trk_found=[], trk_centre=[], trk_conf=[], trk_forwards_window=[], pst_centre=[], pst_size=[], pst_conf=[], identical=[]); t = time.time(); cache = {}
    for it in items:
        p = VRS / f"{it['seq']}.vrs"
        if it['seq'] not in cache: cache = {it['seq']: AS.et_index(p)}
        idx = cache[it['seq']]; k = it['record']; sl = slice(0, 320) if it['half'] == 'L' else slice(320, 640)
        tr = VT.Tracker(VR.make('original', 'v11b'), redetect_every=30, rule='c'); st = PB.pp.PuReST(); fw = []
        for j in range(max(0, k - WARMUP), k + 1):
            off, size, ts, comp, usize = idx[j]; g = np.ascontiguousarray(AS.decode(p, off, size, comp, usize)[:, sl])
            r = tr(g); fw.append(r['forwards']); q = st.run(g)
        out['item'].append(it['item']); out['identical'].append(bool(np.array_equal(g, SR.load(it))))
        out['trk_found'].append(bool(r['found'])); out['trk_centre'].append(np.asarray(r['centre'], float)); out['trk_conf'].append(float(r['conf'])); out['trk_forwards_window'].append(float(np.mean(fw)))
        out['pst_centre'].append(list(q.center)); out['pst_size'].append(list(q.size)); out['pst_conf'].append(float(q.confidence))
        if it['item'] % 25 == 0: print('ARIA_VIDEO', it['item'], it['seq'], 'identical', out['identical'][-1], round(time.time() - t), flush=True)
    np.savez_compressed(dest, seconds=time.time() - t, code_sha256=code_sha(), warmup=WARMUP, **{k: np.array(v) for k, v in out.items()})
    print('ARIA_DONE video', round(time.time() - t), flush=True); return str(dest)


def mh_job(model, version): return SR.mh_job(model, version)
def classic_job(): return SR.classic_job()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=3); a = ap.parse_args()
    SR.checks(); torch.backends.cudnn.benchmark = False
    jobs = [(video_job, ()), (classic_job, ())] + [(mh_job, (m, v)) for v in ['v11', 'v10'] for m in MODELS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(fn, *args): (fn.__name__, args) for fn, args in jobs}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('ARIA_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
