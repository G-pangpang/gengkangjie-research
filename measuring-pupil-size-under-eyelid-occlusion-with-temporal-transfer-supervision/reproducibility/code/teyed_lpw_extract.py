"""Direction One: extract TEyeD's LPW annotations (text files only) for the external occlusion benchmark.

The TEyeD 7z volumes on F:\\瞳孔数据集\\TEyeD\\TEyeDS_7z belong to the Binocular-NIR line (shared raw data, READ-ONLY here).
Its download stopped with one missing 64 MiB piece in volumes 053 and 054 (see the sibling sidecars *.parts.json).
  python teyed_lpw_extract.py --fetch-missing   # (needs user approval) Range-download ONLY the missing pieces of vols 53/54
                                                 #  into data/cache/teyed_patch/ (never writes to F: or the sibling project)
  python teyed_lpw_extract.py                    # stream-decode vols 1..55 (+patch pieces) and save LPW/ANNOTATIONS/*.txt
Integrity: every saved ZIP entry is CRC-32 checked; patch pieces are sha256-logged.
Output: data/cache/teyed_lpw/LPW/ANNOTATIONS/*.txt + manifest.json
"""
import argparse, hashlib, json, lzma, struct, time, urllib.request, zlib
from pathlib import Path
SRC = Path(r'F:\瞳孔数据集\TEyeD\TEyeDS_7z'); VOL = 4290772992; PIECE = 64 << 20; PACK0 = 32
BASE = 'https://es-cloud.cs.uni-tuebingen.de/d/8e2ab8c3fdd444e1a135/files/?p=%%2FTEyeDS%%2FTEyeDSComplete.7z.%03d&dl=1'
ROOT = Path(__file__).resolve().parents[1]; PATCH = ROOT / 'data/cache/teyed_patch'; DST = ROOT / 'data/cache/teyed_lpw'
TXT = ('pupil_eli.txt', 'pupil_lm_2D.txt', 'lid_lm_2D.txt', 'iris_eli.txt', 'validity_pupil.txt', 'validity_lid.txt', 'validity_iris.txt', 'eye_movements.txt', 'eye_ball.txt', 'pupil_in_iris_eli.txt')

def missing(v):
    side = SRC / f'TEyeDSComplete.7z.{v:03d}.parts.json'
    if (SRC / f'TEyeDSComplete.7z.{v:03d}').exists(): return []
    done = set(json.loads(side.read_text(encoding='utf8'))); return sorted(set(range(0, VOL, PIECE)) - done)

def fetch_missing():
    PATCH.mkdir(parents=True, exist_ok=True); log = []
    for v in (53, 54):
        for off in missing(v):
            out = PATCH / f'vol{v:03d}_{off}.bin'
            if out.exists() and out.stat().st_size == PIECE: continue
            for k in range(20):
                try:
                    req = urllib.request.Request(BASE % v, headers={'Range': f'bytes={off}-{off + PIECE - 1}', 'User-Agent': 'research-download/1.0'})
                    with urllib.request.urlopen(req, timeout=180) as r:
                        assert r.status == 206; data = r.read()
                    assert len(data) == PIECE; out.write_bytes(data); break
                except Exception as e:
                    print('retry', v, off, k, repr(e), flush=True); time.sleep(min(120, 5 * 2 ** k))
            log.append(dict(volume=v, offset=off, bytes=PIECE, sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
    (PATCH / 'patch_manifest.json').write_text(json.dumps(log, indent=1), encoding='utf8'); print(log)

def packed(last_vol):
    for v in range(1, last_vol + 1):
        f = SRC / f'TEyeDSComplete.7z.{v:03d}'; f = f if f.exists() else Path(str(f) + '.part'); miss = set(missing(v))
        with open(f, 'rb') as fh:
            pos = PACK0 if v == 1 else 0
            while pos < VOL:
                piece = pos - pos % PIECE; n = min(PIECE - pos % PIECE, VOL - pos)
                if piece in miss:
                    b = (PATCH / f'vol{v:03d}_{piece}.bin').read_bytes()[pos % PIECE:pos % PIECE + n]
                else:
                    fh.seek(pos); b = fh.read(n)
                if not b: break
                yield b; pos += len(b)

def extract():
    for v in (53, 54):
        for off in missing(v): assert (PATCH / f'vol{v:03d}_{off}.bin').exists(), f'missing piece vol {v} @ {off}: run --fetch-missing (needs approval)'
    DST.mkdir(parents=True, exist_ok=True)
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'dict_size': 64 << 20}])
    pend = bytearray(); state = 'hdr'; cur = None; saved = []; seen_lpw = False; t0 = time.time(); z = 0; bad = 0
    for blk in packed(55):
        out = dec.decompress(blk); mv = memoryview(out); i = 0
        while i < len(mv):
            if state == 'data':
                k = min(cur['rem'], len(mv) - i); chunk = mv[i:i + k]
                if cur['keep'] is not None: cur['keep'] += cur['dec'].decompress(chunk) if cur['dec'] else bytes(chunk)
                i += k; z += k; cur['rem'] -= k
                if cur['rem'] == 0:
                    if cur['keep'] is not None:
                        if cur['dec']: cur['keep'] += cur['dec'].flush()
                        ok = zlib.crc32(cur['keep']) & 0xFFFFFFFF == cur['crc']; bad += not ok
                        if ok: p = DST / cur['name']; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(bytes(cur['keep'])); saved.append(cur['name'])
                    state = 'hdr'; cur = None
            else:
                need = 30 if len(pend) < 30 else 30 + struct.unpack('<H', pend[26:28])[0] + struct.unpack('<H', pend[28:30])[0]
                k = min(need - len(pend), len(mv) - i); pend += mv[i:i + k]; i += k; z += k
                if len(pend) >= 4 and bytes(pend[:4]) != b'PK\x03\x04': return finish(saved, bad, z)
                if len(pend) >= 30 and len(pend) == 30 + struct.unpack('<H', pend[26:28])[0] + struct.unpack('<H', pend[28:30])[0]:
                    method = struct.unpack('<H', pend[8:10])[0]; crc, cs, us, nl, xl = struct.unpack('<IIIHH', pend[14:30])
                    name = bytes(pend[30:30 + nl]).decode('utf8', 'replace'); x = bytes(pend[30 + nl:]); q = 0
                    while q + 4 <= len(x):
                        hid, hl = struct.unpack('<HH', x[q:q + 4])
                        if hid == 1 and hl >= 16 and (us == 0xFFFFFFFF or cs == 0xFFFFFFFF): us, cs = struct.unpack('<QQ', x[q + 4:q + 20])
                        q += 4 + hl
                    lpw = name.startswith('LPW/'); seen_lpw |= lpw
                    if seen_lpw and not lpw and not name.endswith('/'): return finish(saved, bad, z)   # past the LPW block
                    keep = bytearray() if (lpw and name.endswith(TXT)) else None
                    cur = dict(name=name, rem=cs, crc=crc, keep=keep, dec=zlib.decompressobj(-15) if method == 8 else None); pend = bytearray(); state = 'data'
                    if cs == 0: state = 'hdr'; cur = None
        if int(z / 2**34) != int((z - len(out)) / 2**34): print(f'{z / 2**30:.0f} GiB {time.time() - t0:.0f}s saved {len(saved)}', flush=True)
    finish(saved, bad, z)

def finish(saved, bad, z):
    (DST / 'manifest.json').write_text(json.dumps(dict(saved=len(saved), crc_fail=bad, stopped_at_unpacked=z, files=saved), indent=1), encoding='utf8')
    print('saved', len(saved), 'crc_fail', bad)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--fetch-missing', action='store_true'); a = ap.parse_args()
    fetch_missing() if a.fetch_missing else extract()
