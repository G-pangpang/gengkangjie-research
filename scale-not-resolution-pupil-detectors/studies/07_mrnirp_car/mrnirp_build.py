"""MR-NIRP 检验集建帧（冻结协议 §3–§4、§11 第 5 步）。不运行任何瞳孔检测器。

  C:\\scale_rt\\python\\python.exe -I mrnirp_build.py <pkg> <test_dir>

输入：data_manifest.json（核对每个 zip 的字节数、帧清单与 CRC；不重算整包 sha256，整包哈希由清单作业记录）。
输出（test_dir 不得已存在内容）：
  frames.npz            300 × 640 × 640 uint8（§5 的 8 位转换）
  items_meta.json       每帧：受试者、帧名、时间块、亮度、人脸框、切分线 x
  annotation/           标注集：600 张半帧 PNG（文件名随机）、annotation_set.json（pass1/pass2 顺序）及其 sha256
  annotation_key.json   标注图 → (帧序号, 左/右半, 偏移)；标注者不需要也不应打开
随机数：一个 numpy default_rng(20261209)，依次用于 (1) 逐受试者逐块抽帧，(2) 标注图随机文件名，(3) pass1 顺序，(4) 50 张重复的抽取与顺序。
"""
import sys, json, zipfile, hashlib, time
from pathlib import Path
import numpy as np, cv2

pkg = Path(sys.argv[1]); OUT = Path(sys.argv[2]).resolve()
HERE = Path(__file__).resolve().parent
ROOT = Path(r'<local>\datasets\MR-NIRP\Car')
TEST = [3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18, 19]
SEED, N_PER, N_REPEAT = 20261209, 20, 50
FROZEN_SHA = ['haarcascade_frontalface_default.xml', 'haarcascade_eye.xml']   # 哈希值以 协议_冻结.sha256.txt 为准
assert not OUT.exists() or not any(OUT.iterdir()), 'test_dir already has content; build runs once'
OUT.mkdir(parents=True, exist_ok=True); (OUT / 'annotation' / 'frames').mkdir(parents=True)

# 冻结的 Haar 模型：按冻结时记录的 sha256 核对（协议_冻结.sha256.txt）
rec = (HERE / '协议_冻结.sha256.txt').read_text(encoding='utf8')
for name in FROZEN_SHA:
    h = hashlib.sha256((Path(cv2.data.haarcascades) / name).read_bytes()).hexdigest()
    assert h.upper() in rec.upper(), f'{name} sha256 {h} not in frozen record'
assert cv2.__version__.startswith('4.10'), cv2.__version__


def cc(name):
    p = Path(cv2.data.haarcascades) / name
    fs = cv2.FileStorage(p.read_text(encoding='utf8'), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    c = cv2.CascadeClassifier(); assert c.read(fs.getFirstTopLevelNode()); return c


FACE = cc('haarcascade_frontalface_default.xml')


def to8(img):   # §5：逐帧第 1 百分位 → 0、第 99.5 百分位 → 255，线性截断
    lo, hi = np.percentile(img, [1, 99.5])
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255.0, 0, 255).astype(np.uint8)


def face(u8):   # §5 第 1 步（试拍选定 minNeighbors=3）
    f = FACE.detectMultiScale(u8, scaleFactor=1.1, minNeighbors=3, minSize=(80, 80))
    return tuple(int(v) for v in max(f, key=lambda r: r[2] * r[3])) if len(f) else None


man = json.loads((HERE / 'data_manifest.json').read_text(encoding='utf8'))
mt = {r['subject']: r for r in man['test']}
rng = np.random.default_rng(SEED); frames, items, log = [], [], []
t0 = time.time()
for si, s in enumerate(TEST):
    subj = f'Subject{s}'; m = mt[subj]; p = ROOT / f'subject{s}_garage_still_940' / 'NIR.zip'
    assert p.stat().st_size == m['bytes'], f'{subj} size differs from manifest'
    z = zipfile.ZipFile(p); inf = sorted((i for i in z.infolist() if i.filename.endswith('.pgm')), key=lambda i: i.filename)
    assert [[i.filename, i.file_size, format(i.CRC, '08x')] for i in inf] == m['frames'], f'{subj} frame list differs from manifest'
    names = [i.filename for i in inf]
    load = lambda n: cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_UNCHANGED)   # zipfile 读时校验 CRC
    meds = [float(np.median(load(n))) for n in names[:6]]; ph = int(np.argmax(meds[:2]))
    ref_med = float(np.median([meds[i] for i in range(ph, 6, 2)]))
    bright = np.arange(ph, len(names), 2); blocks = np.array_split(bright, N_PER); n_dark = 0; n_fallback = 0
    for bi, b in enumerate(blocks):
        pick = None
        for i in rng.permutation(b):
            raw = load(names[i]); med = float(np.median(raw))
            if med >= 0.5 * ref_med: pick = (int(i), raw, med, 'bright_phase'); break
            n_dark += 1
        if pick is None:   # 整块都暗（帧号相位漂移）：在同一时间段的另一相位里按同样规则取；记入日志
            other = np.arange(b.min() - 1, b.max() + 2); other = other[(other >= 0) & (other < len(names)) & ((other - ph) % 2 == 1)]
            for i in rng.permutation(other):
                raw = load(names[i]); med = float(np.median(raw))
                if med >= 0.5 * ref_med: pick = (int(i), raw, med, 'other_phase'); n_fallback += 1; break
                n_dark += 1
        assert pick is not None, f'{subj} block {bi}: no bright frame'
        i, raw, med, how = pick; u8 = to8(raw); fb = face(u8)
        xs = int(round(fb[0] + fb[2] / 2)) if fb else 320
        frames.append(u8)
        items.append(dict(k=len(items), subject=subj, frame=names[i], index=i, block=bi, raw_median=med, ref_median=ref_med,
                          pick=how, raw_dtype=str(raw.dtype), raw_max=int(raw.max()), face=fb, split_x=xs))
    log.append(dict(subject=subj, n_pgm=len(names), bright_phase=ph, first6_medians=meds, n_bright=int(len(bright)), dark_rejected=n_dark,
                    other_phase_used=n_fallback, faces=int(sum(it['face'] is not None for it in items[-N_PER:]))))
    print(f'done {si + 1}/{len(TEST)}', json.dumps(log[-1], ensure_ascii=False), round(time.time() - t0), 's', flush=True)

ims = np.stack(frames); np.savez_compressed(OUT / 'frames.npz', frames=ims)

# 标注集：每帧以切分线分成左右两半（原分辨率），随机文件名，打乱顺序
halves = [(it['k'], side) for it in items for side in ('L', 'R')]
names = [f'{x:08x}.png' for x in rng.choice(16 ** 8, size=len(halves), replace=False)]
aitems, key = [], []
for j, ((k, side), fn) in enumerate(zip(halves, names)):
    xs = items[k]['split_x']; img = ims[k][:, :xs] if side == 'L' else ims[k][:, xs:]
    b = cv2.imencode('.png', np.ascontiguousarray(img))[1].tobytes(); (OUT / 'annotation' / 'frames' / fn).write_bytes(b)
    aitems.append(dict(file=fn, file_sha256=hashlib.sha256(b).hexdigest(), seq=j, half=''))   # 不给标注工具任何受试者或左右信息
    key.append(dict(item=j, file=fn, k=k, side=side, x_offset=0 if side == 'L' else xs, y_offset=0, shape=list(img.shape)))
pass1 = [int(v) for v in rng.permutation(len(aitems))]
rep = rng.choice(len(aitems), size=N_REPEAT, replace=False); pass2 = [int(v) for v in rng.permutation(rep)]
aset = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), seed=SEED, n=len(aitems), items=aitems, pass1_order=pass1, pass2_order=pass2,
            note='MR-NIRP Car garage_still_940, 15 test subjects x 20 bright frames, each split into two halves at the face-box centre line')
ab = json.dumps(aset, indent=1, ensure_ascii=False).encode('utf8'); (OUT / 'annotation' / 'annotation_set.json').write_bytes(ab)
(OUT / 'annotation' / 'annotation_set.sha256.txt').write_text(hashlib.sha256(ab).hexdigest() + '  annotation_set.json\n', encoding='utf8')
(OUT / 'annotation_key.json').write_text(json.dumps(key, indent=1), encoding='utf8')
meta = dict(created=aset['created'], seed=SEED, n_per_subject=N_PER, subjects=[f'Subject{s}' for s in TEST], items=items, subjects_log=log,
            data_manifest_sha256=hashlib.sha256((HERE / 'data_manifest.json').read_bytes()).hexdigest(), cv2=cv2.__version__)
(OUT / 'items_meta.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding='utf8')
print('frames', ims.shape, 'halves', len(aitems), 'repeat', len(pass2), 'no-face frames', sum(it['face'] is None for it in items),
      'other-phase picks', sum(it['pick'] == 'other_phase' for it in items), round(time.time() - t0), 's', flush=True)
