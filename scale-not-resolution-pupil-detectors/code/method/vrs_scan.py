"""Minimal, read-only VRS scanner (no projectaria-tools on Windows). Prints the file header and a per-stream summary.

  python -I vrs_scan.py <file.vrs>

Layout assumed from the open-source VRS format (FileFormat.h): little-endian FileHeader; records each start with a
32-byte RecordHeader {u32 recordSize (incl. header), u32 previousRecordSize, i32 recordableTypeId, u32 formatVersion,
f64 timestamp, u16 instanceId, u8 recordType (1 state, 2 configuration, 3 data, 4 tags), u8 compression (0 none,
1 lz4, 2 zstd), u32 uncompressedSize}. The scan validates the assumption by checking that consecutive records chain
(previousRecordSize == size of the record before).
"""
import struct, sys, collections

FH = '<IIQIIqqqQQQII'   # magic1, magic2, creationId, fileHeaderSize, recordHeaderSize, indexOff, descOff, firstUserOff, f2, f3, f4, magic3, version
RH = '<IIiIdHBBI'


def main(p):
    f = open(p, 'rb'); hdr = f.read(struct.calcsize(FH)); v = struct.unpack(FH, hdr)
    names = ['magic1', 'magic2', 'creationId', 'fileHeaderSize', 'recordHeaderSize', 'indexRecordOffset', 'descriptionRecordOffset', 'firstUserRecordOffset', 'f2', 'f3', 'f4', 'magic3', 'fileFormatVersion']
    H = dict(zip(names, v)); print({k: (hex(x) if k.startswith('magic') else x) for k, x in H.items()})
    assert H['recordHeaderSize'] == struct.calcsize(RH), ('record header size', H['recordHeaderSize'])
    off = H['fileHeaderSize']; prev = None; n = 0
    stats = collections.defaultdict(lambda: [0, 0, set(), set(), None])
    f.seek(0, 2); end = f.tell()
    while off + 32 <= end:
        f.seek(off); rh = f.read(32)
        size, psize, tid, fver, ts, inst, rtype, comp, usize = struct.unpack(RH, rh)
        if size < 32 or off + size > end: print('stop at', off, 'size', size); break
        if prev is not None and psize != prev and n < 5: print('chain mismatch at record', n, psize, prev)
        k = (tid, inst, rtype); s = stats[k]; s[0] += 1; s[1] += size; s[2].add(comp); s[3].add(fver)
        if s[4] is None: s[4] = (off, size, usize)
        prev = size; off += size; n += 1
    print('records', n, 'scanned to', off, 'of', end)
    for (tid, inst, rtype), s in sorted(stats.items()):
        print(f'stream {tid}-{inst} type {rtype}: n={s[0]} MB={s[1] / 1e6:.1f} comp={sorted(s[2])} fver={sorted(s[3])} first(off,size,usize)={s[4]}')


if __name__ == '__main__':
    main(sys.argv[1])
