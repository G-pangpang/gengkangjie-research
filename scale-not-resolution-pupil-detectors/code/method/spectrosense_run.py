"""Predict the 332 frozen SpectroSense annotation items with every arm of the frozen protocol (annotations never read).

  python spectrosense_run.py [--workers 3]

Protocol: research/v2_external3_spectrosense_20261111/协议_冻结.md (sha256 must match 协议_冻结.sha256.txt) and the
frozen annotation set (sha256 must match annotation_set.sha256.txt); every frame file is checked against its sha256.
Arms (protocol section 3):
  <model>_v10 : MH-Canon v1.0 (mh_canon.MHCanon; includes H0, H1)      model in original, replay_s0..s2, ritnet
  <model>_v11 : MH-Canon v1.1 = v11_run.make(model, 'v11b')
  classic     : PuRe, PuRe-wide, ElSe, ExCuSe on every item (pure_baseline.detect_all)
  video       : for each video item, frames [t-600, t] of eye0.mp4 decoded in order; v1.1 tracker (3DeepVOG original,
                Tracker(rule='c', K=30)) and PuReST run on the sequence; outputs at the annotated frame t are kept, the
                decoded frame t is checked to be pixel-identical to the exported annotation frame.
Outputs: research/v2_external3_spectrosense_20261111/pred/<arm>.npz  (row k = item k)
"""
import common
import json, time, argparse, hashlib
from pathlib import Path
import numpy as np, cv2, torch
from concurrent.futures import ProcessPoolExecutor, as_completed

D = common.ROOT / 'research' / 'v2_external3_spectrosense_20261111'
ANN = D / 'annotation'; PRED = D / 'pred'
DATA = Path(r'F:\瞳孔数据集\SpectroSense\extracted\SpectroSense Dataset')
MODELS = ['original', 'replay_s0', 'replay_s1', 'replay_s2', 'ritnet']
WARMUP = 600


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def checks():
    assert sha(D / '协议_冻结.md') == (D / '协议_冻结.sha256.txt').read_text(encoding='utf-8-sig').split()[0], 'frozen protocol changed'
    assert sha(ANN / 'annotation_set.json') == (ANN / 'annotation_set.sha256.txt').read_text(encoding='utf8').split()[0], 'annotation set changed'
    return json.loads((ANN / 'annotation_set.json').read_text(encoding='utf8'))['items']


def load(it):
    b = (ANN / 'frames' / it['file']).read_bytes(); assert hashlib.sha256(b).hexdigest() == it['file_sha256'], it['file']
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)


def code_sha():
    here = Path(__file__).parent
    return json.dumps({n: sha(here / n) for n in ['spectrosense_run.py', 'mh_canon.py', 'mh_canon_v11.py', 'v11_run.py', 'v11_track.py', 'backbones.py', 'backbone_ritnet.py', 'pure_baseline.py', 'pure_env.py']})


def mh_job(model, version):
    torch.set_num_threads(2); dest = PRED / f'{model}_{version}.npz'
    if dest.exists(): return str(dest)
    PRED.mkdir(parents=True, exist_ok=True); items = checks()
    if version == 'v11':
        import v11_run as VR, mh_canon_v11 as V
        m = VR.make(model, 'v11b'); fields = V.MHCanonV11.FIELDS
    else:
        import mh_canon as MH
        if model == 'ritnet':
            import backbone_ritnet as BR
            b = BR.RITnet(); m = MH.MHCanon(b, BR.source_scale(b)['median'])
        else:
            import backbones as BB, mh_run as MR
            m = MH.MHCanon(BB.DeepVOG(model), MR.d_src())
        fields = MH.MHCanon.FIELDS
    acc = {k: [] for k in fields}; shapes = []; t = time.time()
    for it in items:
        im = load(it); r = m(im); shapes.append(im.shape)
        for k in acc: acc[k].append(r[k])
    np.savez_compressed(dest, shapes=np.array(shapes), seconds=time.time() - t, code_sha256=code_sha(), **{k: np.array(v) for k, v in acc.items()})
    print('SS_DONE', model, version, round(time.time() - t), flush=True); return str(dest)


def classic_job():
    dest = PRED / 'classic.npz'
    if dest.exists(): return str(dest)
    PRED.mkdir(parents=True, exist_ok=True); items = checks()
    import pure_baseline as PB
    dets = {c: PB.make(c) for c in PB.CONFIGS}; rows = []; t = time.time()
    for it in items: rows.append(PB.detect_all(dets, np.ascontiguousarray(load(it))))
    np.savez_compressed(dest, seconds=time.time() - t, code_sha256=code_sha(), **PB.pack(rows, (len(rows),)))
    print('SS_DONE classic', round(time.time() - t), flush=True); return str(dest)


def video_job():
    dest = PRED / 'video.npz'
    if dest.exists(): return str(dest)
    PRED.mkdir(parents=True, exist_ok=True); items = checks(); torch.set_num_threads(2)
    import v11_run as VR, v11_track as VT, pure_baseline as PB
    out = dict(item=[], trk_found=[], trk_centre=[], trk_conf=[], trk_forwards_window=[], pst_centre=[], pst_size=[], pst_conf=[], identical=[]); t = time.time()
    for it in items:
        if it['kind'] != 'video': continue
        tr = VT.Tracker(VR.make('original', 'v11b'), redetect_every=30, rule='c'); st = PB.pp.PuReST()
        cap = cv2.VideoCapture(str(DATA / it['src'])); start = it['frame'] - WARMUP; i = -1; fw = []
        while i < start - 1:
            assert cap.grab(); i += 1
        while i < it['frame']:
            ok, fr = cap.read(); assert ok; i += 1
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
            r = tr(g); fw.append(r['forwards']); p = st.run(np.ascontiguousarray(g))
        cap.release()
        out['item'].append(it['item']); out['identical'].append(bool(np.array_equal(g, load(it))))
        out['trk_found'].append(bool(r['found'])); out['trk_centre'].append(np.asarray(r['centre'], float)); out['trk_conf'].append(float(r['conf'])); out['trk_forwards_window'].append(float(np.mean(fw)))
        out['pst_centre'].append(list(p.center)); out['pst_size'].append(list(p.size)); out['pst_conf'].append(float(p.confidence))
        print('SS_VIDEO', it['item'], it['pid'], 'identical', out['identical'][-1], round(time.time() - t), flush=True)
    np.savez_compressed(dest, seconds=time.time() - t, code_sha256=code_sha(), warmup=WARMUP, **{k: np.array(v) for k, v in out.items()})
    print('SS_DONE video', round(time.time() - t), flush=True); return str(dest)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=3); a = ap.parse_args()
    checks(); torch.backends.cudnn.benchmark = False
    jobs = [(video_job, ()), (classic_job, ())] + [(mh_job, (m, v)) for v in ['v11', 'v10'] for m in MODELS]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futs = {pool.submit(fn, *args): (fn.__name__, args) for fn, args in jobs}
        for fut in as_completed(futs):
            try: print('SAVED', fut.result(), flush=True)
            except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
    print('SS_ALL_DONE', flush=True)


if __name__ == '__main__':
    main()
