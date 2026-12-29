"""IMVIA-NIR 检验集建帧（冻结协议 §3–§4）。不运行任何瞳孔检测器。由 MR-NIRP mrnirp_build.py 改写。

  C:\\scale_rt\\python\\python.exe -I imvia_build.py <IMVIA 根目录> <test_dir>

输入：imvia_manifest.json（核对每个检验受试者 vid.avi 的字节数与 sha256）。
输出（test_dir 不得已存在内容）：
  frames.npz            160 × 1024 × 1280 uint8（MJPG 解码后转灰度，不做其他变换）
  items_meta.json       每帧：受试者、帧号、时间块、人脸框、切分线 x
  annotation/           320 张半帧 PNG（文件名随机）、annotation_set.json（pass1/pass2 顺序）及其 sha256
  annotation_key.json   标注图 → (帧序号, 左/右半, 偏移)；标注者不需要也不应打开
随机数：一个 numpy default_rng(SEED)，依次用于 (1) 逐受试者逐块抽帧，(2) 标注图随机文件名，(3) pass1 顺序，(4) 50 张重复的抽取与顺序。
"""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np, cv2

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2]).resolve()
HERE = Path(__file__).resolve().parent
TEST = ['03', '04', '05', '06', '07', '08', '09', '10']
SEED, N_PER, N_REPEAT = 20261211, 20, 50
FACE_MN = 3          # 由试拍定（协议 §5）
assert not OUT.exists() or not any(OUT.iterdir()), 'test_dir already has content; build runs once'
OUT.mkdir(parents=True, exist_ok=True); (OUT / 'annotation' / 'frames').mkdir(parents=True)

rec = (HERE / '协议_冻结.sha256.txt').read_text(encoding='utf8')
for name in ['haarcascade_frontalface_default.xml', 'haarcascade_eye.xml']:
    h = hashlib.sha256((Path(cv2.data.haarcascades) / name).read_bytes()).hexdigest()
    assert h.upper() in rec.upper(), f'{name} sha256 {h} not in frozen record'
assert cv2.__version__.startswith('4.10'), cv2.__version__


def cc(name):
    p = Path(cv2.data.haarcascades) / name
    fs = cv2.FileStorage(p.read_text(encoding='utf8'), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    c = cv2.CascadeClassifier(); assert c.read(fs.getFirstTopLevelNode()); return c


FACE = cc('haarcascade_frontalface_default.xml')


def face(g):
    f = FACE.detectMultiScale(g, scaleFactor=1.1, minNeighbors=FACE_MN, minSize=(80, 80))
    return tuple(int(v) for v in max(f, key=lambda r: r[2] * r[3])) if len(f) else None


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


man = {r['subject']: r for r in json.loads((HERE / 'imvia_manifest.json').read_text(encoding='utf8'))['subjects']}
rng = np.random.default_rng(SEED); frames, items, log = [], [], []
t0 = time.time()
for si, s in enumerate(TEST):
    p = ROOT / 'still' / s / 'vid.avi'; m = man[s]
    assert p.stat().st_size == m['vid_bytes'] and sha(p) == m['vid_sha256'], f'{s} video differs from manifest'
    cap = cv2.VideoCapture(str(p)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); assert n == m['frames'], (s, n)
    for bi, b in enumerate(np.array_split(np.arange(n), N_PER)):
        k = int(rng.choice(b)); cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, f = cap.read(); assert ok, (s, k)
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); fb = face(g); xs = int(round(fb[0] + fb[2] / 2)) if fb else g.shape[1] // 2
        frames.append(g); items.append(dict(k=len(items), subject=s, frame=k, block=bi, median=float(np.median(g)), face=fb, split_x=xs))
    log.append(dict(subject=s, n_frames=n, faces=int(sum(it['face'] is not None for it in items[-N_PER:]))))
    print(f'done {si + 1}/{len(TEST)}', json.dumps(log[-1]), round(time.time() - t0), 's', flush=True)

ims = np.stack(frames); np.savez_compressed(OUT / 'frames.npz', frames=ims)
halves = [(it['k'], side) for it in items for side in ('L', 'R')]
names = [f'{x:08x}.png' for x in rng.choice(16 ** 8, size=len(halves), replace=False)]
aitems, key = [], []
for j, ((k, side), fn) in enumerate(zip(halves, names)):
    xs = items[k]['split_x']; img = ims[k][:, :xs] if side == 'L' else ims[k][:, xs:]
    b = cv2.imencode('.png', np.ascontiguousarray(img))[1].tobytes(); (OUT / 'annotation' / 'frames' / fn).write_bytes(b)
    aitems.append(dict(file=fn, file_sha256=hashlib.sha256(b).hexdigest(), seq=j, half=''))
    key.append(dict(item=j, file=fn, k=k, side=side, x_offset=0 if side == 'L' else xs, y_offset=0, shape=list(img.shape)))
pass1 = [int(v) for v in rng.permutation(len(aitems))]
rep = rng.choice(len(aitems), size=N_REPEAT, replace=False); pass2 = [int(v) for v in rng.permutation(rep)]
aset = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), seed=SEED, n=len(aitems), items=aitems, pass1_order=pass1, pass2_order=pass2,
            note='IMVIA-NIR still, 8 test subjects x 20 frames, each split into two halves at the face-box centre line')
ab = json.dumps(aset, indent=1, ensure_ascii=False).encode('utf8'); (OUT / 'annotation' / 'annotation_set.json').write_bytes(ab)
(OUT / 'annotation' / 'annotation_set.sha256.txt').write_text(hashlib.sha256(ab).hexdigest() + '  annotation_set.json\n', encoding='utf8')
(OUT / 'annotation_key.json').write_text(json.dumps(key, indent=1), encoding='utf8')
meta = dict(created=aset['created'], seed=SEED, n_per_subject=N_PER, subjects=TEST, items=items, subjects_log=log,
            imvia_manifest_sha256=hashlib.sha256((HERE / 'imvia_manifest.json').read_bytes()).hexdigest(), cv2=cv2.__version__)
(OUT / 'items_meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding='utf8')
print('frames', ims.shape, 'halves', len(aitems), 'repeat', len(pass2), 'no-face frames', sum(it['face'] is None for it in items), round(time.time() - t0), 's', flush=True)
