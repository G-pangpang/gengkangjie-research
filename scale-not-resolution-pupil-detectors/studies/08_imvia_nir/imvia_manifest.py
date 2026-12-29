"""IMVIA-NIR still 子集完整性清单（只读核对 + 解出 vid.avi；不跑任何被测检测器、不看眼部）。

用法: python -I imvia_manifest.py <IMVIA-NIR 根目录> <输出 json>
"""
import hashlib, json, os, sys, time, zipfile
try:
    import cv2, numpy as np
    cv2.setNumThreads(4)
    fc = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
except ImportError:  # 服务器系统 Python 可能没有 OpenCV：只做哈希与解压，视频检查留到本机
    cv2 = None

root, out = sys.argv[1], sys.argv[2]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


rows = []
subs = sorted(d for d in os.listdir(os.path.join(root, 'still')) if d.isdigit())
for i, s in enumerate(subs, 1):
    d = os.path.join(root, 'still', s)
    zips = [f for f in os.listdir(d) if f.endswith('.zip')]
    assert len(zips) == 1, (s, zips)
    zp = os.path.join(d, zips[0])
    z = zipfile.ZipFile(zp)
    names = [(x.filename, x.file_size) for x in z.infolist()]
    bad = [n for n, _ in names if n.startswith('/') or '..' in n or ':' in n]
    assert not bad, bad
    want = f'{s}/vid.avi'
    assert want in dict(names), names
    vid = os.path.join(d, 'vid.avi')
    if not os.path.exists(vid):
        with z.open(want) as src, open(vid + '.part', 'wb') as dst:
            while True:
                b = src.read(1 << 24)
                if not b:
                    break
                dst.write(b)
        os.replace(vid + '.part', vid)
    assert os.path.getsize(vid) == dict(names)[want]
    if cv2 is None:
        rows.append(dict(subject=s, zip=zips[0], zip_bytes=os.path.getsize(zp), zip_sha256=sha(zp), entries=names,
                         vid_bytes=os.path.getsize(vid), vid_sha256=sha(vid)))
        print(f'done {i}/{len(subs)} subject {s} (no cv2)', flush=True)
        continue
    c = cv2.VideoCapture(vid)
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    info = dict(subject=s, zip=zips[0], zip_bytes=os.path.getsize(zp), zip_sha256=sha(zp), entries=names,
                vid_bytes=os.path.getsize(vid), vid_sha256=sha(vid), frames=n, fps=round(c.get(cv2.CAP_PROP_FPS), 3),
                width=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                fourcc=int(c.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, 'little').decode('ascii', 'replace'), samples=[])
    for k in np.linspace(0, n - 1, 5).astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(k))
        ok, f = c.read()
        if not ok:
            info['samples'].append(dict(frame=int(k), ok=False)); continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        faces = fc.detectMultiScale(g, 1.1, 3, minSize=(150, 150))
        fw = int(max(faces, key=lambda r: r[2])[2]) if len(faces) else None
        info['samples'].append(dict(frame=int(k), ok=True, median=float(np.median(g)),
                                    sat_pct=round(float((g >= 250).mean() * 100), 3), face_w=fw))
    rows.append(info)
    print(f'done {i}/{len(subs)} subject {s} frames {n} face_w {[x.get("face_w") for x in info["samples"]]}', flush=True)

res = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), root=root, cv2=cv2.__version__ if cv2 else None, subjects=rows,
           note='只做完整性核对与人脸框宽度；未运行任何被测瞳孔检测器，未查看眼部（01、02 号此前已目测，作试点）。')
with open(out, 'w', encoding='utf8') as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print('wrote', out, flush=True)
