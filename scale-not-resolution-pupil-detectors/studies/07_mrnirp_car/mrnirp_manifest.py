"""MR-NIRP 检验集数据清单（冻结协议 §3、§11 第 4 步）：只读元数据，不解码任何画面。
对 15 名检验受试者的 garage_still_940/NIR.zip 记录：字节数、sha256、压缩包内 .pgm 帧清单（文件名、原始大小、CRC）。
另把 3 个试拍文件的 sha256 与核实记录对照（只算哈希）。

  python3 -I mrnirp_manifest.py <car_root> <out_json>
"""
import sys, json, hashlib, zipfile, time
from pathlib import Path
from multiprocessing import Pool

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2])
TEST = [3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18, 19]
PILOT = ['subject1_garage_still_940', 'subject10_garage_still_940', 'subject16_driving_still_940']
# Drive 页面显示的大小（GB，两位小数，按 2^30 换算）；下载由用户完成，按用户的命名对应受试者
DRIVE_GB = {3: 2.8, 4: 2.71, 5: 2.74, 6: 2.66, 7: 3.42, 8: 2.76, 9: 2.69, 11: 2.62, 12: 2.47, 13: 2.66, 14: 2.65, 15: 2.56, 17: 2.65, 18: 2.65, 19: 2.63}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def one(rel):
    p = ROOT / rel; t = time.time(); d = dict(path=rel, bytes=p.stat().st_size, sha256=sha(p))
    if 'garage_still_940' in rel and not any(rel.startswith(x) for x in PILOT):
        z = zipfile.ZipFile(p); inf = sorted((i for i in z.infolist() if i.filename.endswith('.pgm')), key=lambda i: i.filename)
        d.update(n_pgm=len(inf), n_other=len(z.infolist()) - len(inf), first=inf[0].filename, last=inf[-1].filename,
                 frames=[[i.filename, i.file_size, format(i.CRC, '08x')] for i in inf])
    print('done', rel, round(time.time() - t), 's', flush=True)
    return d


if __name__ == '__main__':
    rels = [f'subject{s}_garage_still_940/NIR.zip' for s in TEST] + [f'{x}/NIR.zip' for x in PILOT]
    with Pool(8) as pool: res = pool.map(one, rels, chunksize=1)
    test = [r for r in res if 'frames' in r]
    for s, r in zip(TEST, test):
        r['subject'] = f'Subject{s}'; r['drive_gb'] = DRIVE_GB[s]; r['size_matches_drive'] = abs(r['bytes'] / 2 ** 30 - DRIVE_GB[s]) < 0.006
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), root='<local>\\datasets\\MR-NIRP\\Car',
               note=('只读元数据（字节数、sha256、zip 目录），未解码任何画面。压缩包内只有 NIR/FrameXXXXX.pgm，不含受试者编号；'
                     '受试者对应关系来自用户下载时的命名。Subject14、17、18 在 Drive 上都显示 2.65 GB，大小无法区分，身份只依赖命名。'
                     '这三人都是同一条件（garage_still_940），互换编号不影响任何合并结果，只影响逐受试者表的标签。'),
               test=test, pilot=[r for r in res if 'frames' not in r])
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf8')
    print('test subjects', len(test), 'all sizes match', all(r['size_matches_drive'] for r in test),
          'frames', sum(r['n_pgm'] for r in test), flush=True)
