"""Second Aria test (research/v2_external6_aria2_20261129): predictions on the frozen annotation set. No labels are read.

  python aria2_run.py deep original     3DeepVOG original weights: H0, v10, v11, ms_seed (exhaustive ladder), recrop_z3 (fixed 3x)
  python aria2_run.py deep ritnet       author RITnet: H0, v11, ms_seed
  python aria2_run.py pure              PuRe default, PuRe-wide, canonicalized PuRe (views of pure_canon.py)

All methods are the frozen ones (scale_baselines.make_all, pure_canon.detect); nothing is tuned here.
Outputs: pred/<name>.npz (row k = annotation item k) and pred/<name>.sha256.txt. Refuses to overwrite.
"""
import common
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, cv2

D = common.ROOT / 'research' / 'v2_external6_aria2_20261129'
ANN = D / 'annotation'; PRED = D / 'pred'
DEEP = {'original': ['H0', 'v10', 'v11', 'ms_seed', 'recrop_z3'], 'ritnet': ['H0', 'v11', 'ms_seed']}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def images():
    assert sha(D / '协议_冻结.md') == (D / '协议_冻结.sha256.txt').read_text(encoding='utf-8-sig').split()[0], 'frozen protocol changed'
    assert sha(ANN / 'annotation_set.json') == (ANN / 'annotation_set.sha256.txt').read_text(encoding='utf8').split()[0], 'annotation set changed'
    items = json.loads((ANN / 'annotation_set.json').read_text(encoding='utf8'))['items']; ims = []
    for k, it in enumerate(items):
        assert it['item'] == k; b = (ANN / 'frames' / it['file']).read_bytes(); assert hashlib.sha256(b).hexdigest() == it['file_sha256'], it['file']
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE); assert im.shape == (240, 320); ims.append(np.ascontiguousarray(im))
    return ims


def save(name, **arr):
    PRED.mkdir(parents=True, exist_ok=True); dest = PRED / f'{name}.npz'; np.savez_compressed(dest, **arr)
    (PRED / f'{name}.sha256.txt').write_text(sha(dest) + '\n', encoding='utf8'); print('SAVED', dest.name, sha(dest), flush=True)


def deep(model):
    import torch, scale_baselines as SB
    assert not (PRED / f'deep_{model}.npz').exists(); torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
    suite = 'base' if model == 'original' else 'ritnet'; b, d = SB.backbone(suite); methods = DEEP[model]; run = SB.make_all(b, d, methods)
    ims = images(); t = time.time(); acc = {m: {k: [] for k in ['found', 'centre', 'axes', 'forwards']} for m in methods}
    for j, im in enumerate(ims):
        r = run(im)
        for m in methods:
            for k in acc[m]: acc[m][k].append(np.asarray(r[m][k], np.float64) if k in ('centre', 'axes') else r[m][k])
        if (j + 1) % 25 == 0: print(f'done {j + 1}/{len(ims)}', flush=True)
    here = Path(__file__).parent; code = json.dumps(dict(json.loads(SB.code_sha()), **{'aria2_run.py': sha(here / 'aria2_run.py')}))
    save(f'deep_{model}', seconds=time.time() - t, d_src=d, methods=np.array(methods), code_sha256=code, **{f'{m}__{k}': np.array(v) for m in methods for k, v in acc[m].items()})


def pure():
    import pure_baseline as PB, pure_canon as PC
    assert not (PRED / 'pure.npz').exists(); cv2.setNumThreads(1); det = PB.make('pure'); wide = PB.make('pure_wide')
    ims = images(); t = time.time(); rows = []; w = dict(ok=[], centre=[])
    for j, im in enumerate(ims):
        rows.append(PC.detect(det, im)); ok, c, d, f = PC.h0(wide, im); w['ok'].append(ok); w['centre'].append(c)
        if (j + 1) % 25 == 0: print(f'done {j + 1}/{len(ims)}', flush=True)
    here = Path(__file__).parent; code = json.dumps(dict(PC.code_hashes(), **{'aria2_run.py': sha(here / 'aria2_run.py')}))
    save('pure', shapes=np.array([im.shape for im in ims]), views=np.array(PC.VIEWS), seconds=time.time() - t, code_sha256=code,
         wide_ok=np.array(w['ok']), wide_centre=np.array(w['centre']), **PC.pack(rows, (len(rows),)))


if __name__ == '__main__':
    deep(sys.argv[2]) if sys.argv[1] == 'deep' else pure()
