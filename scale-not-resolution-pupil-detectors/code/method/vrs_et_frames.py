"""Extract eye-tracking camera frames (stream 211-1, data records) from an Aria VRS file without projectaria-tools.

  python -I vrs_et_frames.py <file.vrs> <out_dir> [--every N] [--limit K] [--info]

Each ET data record (uncompressed in AEA) carries a DataLayout block followed by the image content block; the image is
located by its JPEG SOI/EOI markers (FFD8 ... FFD9) and decoded with OpenCV (grayscale). Writes PNG files named
<record_index>_<timestamp>.png (lossless). --info only prints the decoded shape of the first frames.
"""
import struct, sys
from pathlib import Path
import numpy as np, cv2

RH = '<IIiIdHBBI'


def et_records(p):
    f = open(p, 'rb'); hdr = f.read(80); fhs = struct.unpack('<I', hdr[16:20])[0]
    f.seek(0, 2); end = f.tell(); off = fhs; k = 0
    while off + 32 <= end:
        f.seek(off); size, _, tid, _, ts, inst, rtype, comp, _ = struct.unpack(RH, f.read(32))
        if size < 32: break
        if tid == 211 and inst == 1 and rtype == 3:
            assert comp == 0, 'compressed ET record not supported'
            yield k, ts, f.read(size - 32); k += 1
        off += size


def decode(body):
    a = body.find(b'\xff\xd8\xff'); b = body.rfind(b'\xff\xd9')
    if a < 0 or b < 0: return None, a
    return cv2.imdecode(np.frombuffer(body[a:b + 2], np.uint8), cv2.IMREAD_GRAYSCALE), a


def main(p, out, every=1, limit=None, info=False):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); n = 0
    for k, ts, body in et_records(p):
        if k % every: continue
        img, a = decode(body)
        if info:
            print('record', k, 'ts', round(ts, 3), 'body', len(body), 'jpeg at', a, 'shape', None if img is None else img.shape); n += 1
            if n >= 3: return
            continue
        if img is None: print('no jpeg in record', k); continue
        (out / f'{k:05d}_{ts:.3f}.png').write_bytes(cv2.imencode('.png', img)[1].tobytes()); n += 1
        if limit and n >= limit: break
    print('frames written', n)


if __name__ == '__main__':
    a = sys.argv[1:]; ev = int(a[a.index('--every') + 1]) if '--every' in a else 1; lim = int(a[a.index('--limit') + 1]) if '--limit' in a else None
    main(a[0], a[1], ev, lim, '--info' in a)
