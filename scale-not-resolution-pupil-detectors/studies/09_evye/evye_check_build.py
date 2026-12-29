"""EV-Eye: 50 images for an independent check of the authors' labels by our annotator D (protocol 协议_冻结.md §标注核对).

  python -I evye_check_build.py <EV-Eye dir> <check dir>

25 images drawn at random from test images with s < 0.6 and 25 from s >= 0.6 (s from the manifest's mask major axis), seed
20261212; written as PNG with random names, in random order, in the layout of the frozen annotation tool (aria_annotate.py v4).
The annotator sees only the image.  check_key.json maps each PNG to (file, idx); the annotator must not open it.
Refuses to overwrite.
"""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np, h5py, cv2
HERE = Path(__file__).resolve().parent; src = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2]).resolve()
assert not out.exists(), 'refusing to overwrite'
SEED = 20261212; S1 = min(320 / 346, 240 / 260); DSRC = 43.9257
man = json.loads((HERE / 'evye_manifest.json').read_text(encoding='utf8'))
pool = [(r['file'], k, r['D'][k] * S1 / DSRC) for r in man['files'] if r['user'] >= 3 for k in range(r['n'])]
rng = np.random.default_rng(SEED)
lo = [p for p in pool if p[2] < .6]; hi = [p for p in pool if p[2] >= .6]
pick = [lo[i] for i in rng.choice(len(lo), 25, replace=False)] + [hi[i] for i in rng.choice(len(hi), 25, replace=False)]
pick = [pick[i] for i in rng.permutation(len(pick))]
(out / 'annotation' / 'frames').mkdir(parents=True)
rec = {r['file']: r for r in man['files']}; aitems, key = [], []
for j, (f, k, s) in enumerate(pick):
    b0 = (src / f).read_bytes(); assert hashlib.sha256(b0).hexdigest() == rec[f]['sha256'], f
    with h5py.File(src / f, 'r') as h: im = np.ascontiguousarray(h['data'][:, :, k].T)
    fn = f'{rng.integers(16 ** 8):08x}.png'; b = cv2.imencode('.png', im)[1].tobytes(); (out / 'annotation' / 'frames' / fn).write_bytes(b)
    aitems.append(dict(file=fn, file_sha256=hashlib.sha256(b).hexdigest(), seq=j, half='')); key.append(dict(item=j, file=fn, h5=f, idx=int(k)))
aset = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), seed=SEED, n=len(aitems), items=aitems, pass1_order=list(range(len(aitems))), pass2_order=[],
            note='EV-Eye check of the dataset authors\' labels: 25 + 25 test images (s < 0.6 / >= 0.6), single pass')
ab = json.dumps(aset, indent=1).encode('utf8'); (out / 'annotation' / 'annotation_set.json').write_bytes(ab)
(out / 'annotation' / 'annotation_set.sha256.txt').write_text(hashlib.sha256(ab).hexdigest() + '  annotation_set.json\n', encoding='utf8')
(out / 'check_key.json').write_text(json.dumps(key, indent=1), encoding='utf8')
print('written', len(aitems), hashlib.sha256(ab).hexdigest())
