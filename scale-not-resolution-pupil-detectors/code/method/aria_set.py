"""Build and freeze the Aria (AEA, Gen 1) blind-annotation set (external validation 4).

  python -I aria_set.py <vrs_dir> <selection.json> <out_dir>

Content-blind sampling: for each selected sequence, the eye-tracking stream (VRS stream 211-1) records are counted
from record headers only; the record-index range is split into 6 equal bins and one record per bin is drawn uniformly
(seed 20261113). Each drawn 640x240 frame gives TWO eye images (left half x<320, right half x>=320), so 25 sequences x
6 frames x 2 halves = 300 items. 50 repeat items are drawn for pass 2; pass orders are shuffled.
Frames are decoded once (JPEG inside the record) and each half is written as lossless PNG; sha256 recorded.
The two pilot sequences that were viewed (loc2_script5_seq4_rec1, loc4_script2_seq6_rec1) are not in the selection.
"""
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np, cv2
sys.path.append(str(Path(__file__).resolve().parents[2] / 'envs' / 'aria' / 'Lib' / 'site-packages'))   # zstandard / lz4 (cp39) live in the dedicated env
import zstandard, lz4.frame

RH = '<IIiIdHBBI'; SEED = 20261113; BINS = 6; REPEAT = 50   # SEED is an arbitrary fixed integer


def et_index(p):
    f = open(p, 'rb'); hdr = f.read(80); fhs = struct.unpack('<I', hdr[16:20])[0]; f.seek(0, 2); end = f.tell(); off = fhs; idx = []
    while off + 32 <= end:
        f.seek(off); size, _, tid, _, ts, inst, rtype, comp, usize = struct.unpack(RH, f.read(32))
        if size < 32: break
        if tid == 211 and inst == 1 and rtype == 3: idx.append((off, size, ts, comp, usize))
        off += size
    return idx


def record_body(p, off, size, comp, usize):
    """Record payload after the 32-byte header; VRS compression 1 = lz4 (frame), 2 = zstd."""
    with open(p, 'rb') as f: f.seek(off + 32); body = f.read(size - 32)
    if comp == 2: body = zstandard.ZstdDecompressor().decompressobj().decompress(body)
    elif comp == 1: body = lz4.frame.decompress(body)
    if comp: assert len(body) == usize, (len(body), usize)
    return body


def decode(p, off, size, comp=0, usize=0):
    body = record_body(p, off, size, comp, usize)
    a = body.find(b'\xff\xd8\xff'); b = body.rfind(b'\xff\xd9')
    return cv2.imdecode(np.frombuffer(body[a:b + 2], np.uint8), cv2.IMREAD_GRAYSCALE)


def main(vrs_dir, sel, out):
    vrs_dir, out = Path(vrs_dir), Path(out); rng = np.random.default_rng(SEED)
    names = [r['name'] for r in json.load(open(sel, encoding='utf8'))['selected']]
    fr = out / 'frames'; fr.mkdir(parents=True, exist_ok=True); items = []
    for n in names:
        p = vrs_dir / f'{n}.vrs'; idx = et_index(p)
        for b in np.array_split(np.arange(len(idx)), BINS):
            k = int(rng.choice(b)); off, size, ts, comp, usize = idx[k]
            img = decode(p, off, size, comp, usize); assert img is not None and img.shape == (240, 640), (n, k)
            for half, sl in [('L', slice(0, 320)), ('R', slice(320, 640))]:
                it = dict(item=len(items), seq=n, loc=n.split('_')[0], record=k, n_records=len(idx), timestamp=ts, half=half)
                fn = f"{it['item']:04d}.png"; (fr / fn).write_bytes(cv2.imencode('.png', np.ascontiguousarray(img[:, sl]))[1].tobytes())
                it['file'] = fn; it['file_sha256'] = hashlib.sha256((fr / fn).read_bytes()).hexdigest(); items.append(it)
        print('sequence', n, 'ET records', len(idx), flush=True)
    rep = sorted(rng.choice(len(items), REPEAT, replace=False).tolist())
    spec = dict(dataset='Aria Everyday Activities 1.0.0 (Project Aria Gen 1), eye-tracking stream 211-1', date='2026-11-12', seed=SEED, n_sequences=len(names),
                n_items=len(items), rule=__doc__, items=items, repeat_items=rep, pass1_order=rng.permutation(len(items)).tolist(), pass2_order=rng.permutation(rep).tolist())
    (out / 'annotation_set.json').write_text(json.dumps(spec, indent=1, ensure_ascii=False), encoding='utf8')
    h = hashlib.sha256((out / 'annotation_set.json').read_bytes()).hexdigest(); (out / 'annotation_set.sha256.txt').write_text(h + '\n', encoding='utf8'); print('annotation_set sha256', h)


if __name__ == '__main__':
    main(*sys.argv[1:4])
