"""Direction One: read-only streaming peek into the TEyeD archive downloaded by the Binocular-NIR line (shared raw data, READ-ONLY).
Streams the single raw-LZMA2 stream of F:\\瞳孔数据集\\TEyeD\\TEyeDS_7z from its start, parses ZIP local headers on the fly
and saves only wanted entries to data/cache/teyed_peek/ (Direction One). Never writes to F: or to the sibling project.
  python teyed_peek.py --limit-mb 400                          (annotation .txt of the first recordings)
  python teyed_peek.py --videos dikablisR_1_1 DikablisSA_10_1  (also those videos; streams until both are saved)
"""
import argparse, json, lzma, struct, zlib, time
from pathlib import Path
SRC = Path(r'F:\瞳孔数据集\TEyeD\TEyeDS_7z'); VOL = 4290772992; PACK0 = 32
DST = Path(__file__).resolve().parents[1] / 'data/cache/teyed_peek'
TXT = ('pupil_eli.txt', 'pupil_lm_2D.txt', 'lid_lm_2D.txt', 'iris_eli.txt', 'validity_pupil.txt', 'validity_lid.txt', 'validity_iris.txt', 'eye_movements.txt', 'pupil_in_iris_eli.txt', 'eye_ball.txt')

def packed():
    v, off = 1, PACK0
    while True:
        p = SRC / f'TEyeDSComplete.7z.{v:03d}'
        if not p.exists(): raise FileNotFoundError(p)
        with open(p, 'rb') as f:
            f.seek(off)
            while True:
                b = f.read(16 << 20)
                if not b: break
                yield b
        v += 1; off = 0

def main(a):
    DST.mkdir(parents=True, exist_ok=True); limit = a.limit_mb << 20 if a.limit_mb else None; vids = set(a.videos or [])
    want = lambda n: (n.endswith(TXT) and (not vids or any(f'/{v}.mp4' in n for v in vids)) and (limit is None or True)) or (n.endswith('.mp4') and '/VIDEOS/' in n and n.split('/')[-1][:-4] in vids)
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'dict_size': 64 << 20}])
    pend = bytearray(); state = 'hdr'; z = 0; cur = None; saved = []; t0 = time.time(); left_vids = set(vids)
    def done(): return (limit is not None and z >= limit) or (vids and not left_vids)
    for blk in packed():
        out = dec.decompress(blk); mv = memoryview(out); i = 0
        while i < len(mv):
            if state == 'data':
                k = min(cur['rem'], len(mv) - i)
                if cur['fh'] is not None:
                    chunk = mv[i:i + k]; cur['fh'].write(cur['dec'].decompress(chunk) if cur['dec'] else bytes(chunk))
                i += k; z += k; cur['rem'] -= k
                if cur['rem'] == 0:
                    if cur['fh'] is not None:
                        if cur['dec']: cur['fh'].write(cur['dec'].flush())
                        cur['fh'].close(); saved.append(cur['name']); left_vids.discard(cur['name'].split('/')[-1][:-4]) if cur['name'].endswith('.mp4') else None
                    state = 'hdr'; cur = None
            else:
                need = 30 if len(pend) < 30 else 30 + struct.unpack('<H', pend[26:28])[0] + struct.unpack('<H', pend[28:30])[0]
                k = min(need - len(pend), len(mv) - i); pend += mv[i:i + k]; i += k; z += k
                if len(pend) >= 4 and bytes(pend[:4]) != b'PK\x03\x04': print('end of local entries at', z); return finish(saved)
                if len(pend) >= 30 and len(pend) == 30 + struct.unpack('<H', pend[26:28])[0] + struct.unpack('<H', pend[28:30])[0]:
                    flags, method = struct.unpack('<HH', pend[6:10]); crc, cs, us, nl, xl = struct.unpack('<IIIHH', pend[14:30])
                    name = bytes(pend[30:30 + nl]).decode('utf8', 'replace'); x = bytes(pend[30 + nl:]); q = 0
                    while q + 4 <= len(x):
                        hid, hl = struct.unpack('<HH', x[q:q + 4])
                        if hid == 1 and hl >= 16 and (us == 0xFFFFFFFF or cs == 0xFFFFFFFF): us, cs = struct.unpack('<QQ', x[q + 4:q + 20])
                        q += 4 + hl
                    fh = None
                    if want(name) and not name.endswith('/'):
                        p = DST / name; p.parent.mkdir(parents=True, exist_ok=True); fh = open(p, 'wb')
                    cur = dict(name=name, rem=cs, fh=fh, dec=zlib.decompressobj(-15) if method == 8 else None); pend = bytearray(); state = 'data'
                    if cs == 0:
                        if fh: fh.close()
                        state = 'hdr'; cur = None
        if z and int(z / 2**30) != int((z - len(out)) / 2**30): print(f'{z / 2**30:.1f} GiB {time.time() - t0:.0f}s saved {len(saved)}', flush=True)
        if done() and state == 'hdr': break
    finish(saved)

def finish(saved):
    (DST / 'peek_manifest.json').write_text(json.dumps(dict(saved=saved), indent=1), encoding='utf8'); print('saved', len(saved))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--limit-mb', type=int, default=0); ap.add_argument('--videos', nargs='*'); main(ap.parse_args())
