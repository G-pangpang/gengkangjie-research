"""Minimal, dependency-free 7z extractor (Python stdlib lzma/zlib/bz2) with full CRC verification.

  python -I sevenzip_extract.py <archive.7z> <empty_output_dir> <manifest.json> [--list]

Written because no 7z command-line tool is installed and installs need approval. Supports the common cases:
coders Copy, LZMA, LZMA2, Deflate, BZip2, optionally preceded by BCJ-x86 / Delta filters (single linear chain per
folder); plain or LZMA-encoded headers. Unsupported (raises): AES encryption, PPMd, BCJ2, multi-volume.
Self-contained on purpose (no project imports) so it can run with -I on untrusted data.
Checks: start-header CRC, next-header CRC, every file's CRC-32 (when stored) and size; refuses unsafe paths.
"""
import bz2, json, lzma, os, struct, sys, zlib
from pathlib import Path, PurePosixPath

CHUNK = 16 << 20


class R:
    def __init__(self, b): self.b = b; self.i = 0
    def byte(self): x = self.b[self.i]; self.i += 1; return x
    def take(self, n): x = self.b[self.i:self.i + n]; self.i += n; return bytes(x)
    def u32(self): return struct.unpack('<I', self.take(4))[0]

    def num(self):
        first = self.byte(); mask = 0x80; value = 0
        for n in range(8):
            if first & mask == 0: return value | ((first & (mask - 1)) << (8 * n))
            value |= self.byte() << (8 * n); mask >>= 1
        return value

    def bits(self, n):
        out = []; b = 0; m = 0
        for _ in range(n):
            if m == 0: b = self.byte(); m = 0x80
            out.append(bool(b & m)); m >>= 1
        return out

    def digests(self, n):
        d = [True] * n if self.byte() else self.bits(n)
        return [self.u32() if x else None for x in d]


def pack_info(r):
    p = dict(pos=r.num(), n=0, sizes=[]); p['n'] = r.num()
    while True:
        t = r.byte()
        if t == 0: return p
        if t == 0x09: p['sizes'] = [r.num() for _ in range(p['n'])]
        elif t == 0x0A: r.digests(p['n'])
        else: raise ValueError(f'PackInfo property {t}')


def folder(r):
    coders = []; tin = tout = 0
    for _ in range(r.num()):
        f = r.byte()
        if f & 0x80: raise ValueError('alternative coder methods unsupported')
        cid = r.take(f & 0x0F).hex(); ci = co = 1
        if f & 0x10: ci, co = r.num(), r.num()
        props = r.take(r.num()) if f & 0x20 else b''
        coders.append(dict(id=cid, nin=ci, nout=co, props=props, in0=tin, out0=tout)); tin += ci; tout += co
    bind = [(r.num(), r.num()) for _ in range(tout - 1)]
    npk = tin - len(bind)
    packed = [r.num() for _ in range(npk)] if npk > 1 else [next(i for i in range(tin) if i not in {b[0] for b in bind})]
    return dict(coders=coders, bind=bind, packed=packed, tin=tin, tout=tout)


def unpack_info(r):
    if r.byte() != 0x0B: raise ValueError('expected kFolder')
    nf = r.num()
    if r.byte() != 0: raise ValueError('external folders unsupported')
    fs = [folder(r) for _ in range(nf)]
    if r.byte() != 0x0C: raise ValueError('expected kCodersUnPackSize')
    for f in fs: f['usizes'] = [r.num() for _ in range(f['tout'])]
    for f in fs:
        bound_outs = {b[1] for b in f['bind']}; main = [o for o in range(f['tout']) if o not in bound_outs]
        assert len(main) == 1; f['main_out'] = main[0]; f['usize'] = f['usizes'][main[0]]; f['crc'] = None
    while True:
        t = r.byte()
        if t == 0: return fs
        if t == 0x0A:
            for f, d in zip(fs, r.digests(nf)): f['crc'] = d
        else: raise ValueError(f'UnPackInfo property {t}')


def substreams(r, fs):
    nun = [1] * len(fs); t = r.byte()
    if t == 0x0D: nun = [r.num() for _ in fs]; t = r.byte()
    sizes = []
    for f, k in zip(fs, nun):
        if k == 0: sizes.append([]); continue
        if t == 0x09: s = [r.num() for _ in range(k - 1)]; sizes.append(s + [f['usize'] - sum(s)])
        else: sizes.append([f['usize']])
    if t == 0x09: t = r.byte()
    crcs = [[None] * k for k in nun]
    for j, (f, k) in enumerate(zip(fs, nun)):
        if k == 1 and f['crc'] is not None: crcs[j] = [f['crc']]
    while t != 0:
        if t == 0x0A:
            need = [(j, s) for j, (f, k) in enumerate(zip(fs, nun)) if not (k == 1 and f['crc'] is not None) for s in range(k)]
            for (j, s), d in zip(need, r.digests(len(need))): crcs[j][s] = d
        else: raise ValueError(f'SubStreamsInfo property {t}')
        t = r.byte()
    return nun, sizes, crcs


def streams_info(r):
    s = {}
    while True:
        t = r.byte()
        if t == 0: break
        if t == 0x06: s['pack'] = pack_info(r)
        elif t == 0x07: s['folders'] = unpack_info(r)
        elif t == 0x08: s['nun'], s['sizes'], s['crcs'] = substreams(r, s['folders'])
        else: raise ValueError(f'StreamsInfo property {t}')
    if 'folders' in s and 'nun' not in s:
        s['nun'] = [1] * len(s['folders']); s['sizes'] = [[f['usize']] for f in s['folders']]; s['crcs'] = [[f['crc']] for f in s['folders']]
    return s


def files_info(r):
    n = r.num(); empty = [False] * n; empty_file = None; names = None; attrs = None
    while True:
        t = r.byte()
        if t == 0: break
        size = r.num(); end = r.i + size
        if t == 0x0E: empty = r.bits(n)
        elif t == 0x0F: empty_file = r.bits(sum(empty))
        elif t == 0x11:
            if r.byte() != 0: raise ValueError('external names unsupported')
            names = bytes(r.b[r.i:end]).decode('utf-16-le').split('\x00')[:n]
        r.i = end
    ne = sum(empty); empty_file = empty_file or [False] * ne
    kinds = []; k = 0
    for e in empty:
        if not e: kinds.append('file')
        else: kinds.append('emptyfile' if empty_file[k] else 'dir'); k += 1
    return names, kinds


def chain_filters(f):
    """Linear coder chain -> lzma filter list (outermost first), or a single non-lzma coder."""
    if len(f['coders']) == 1 and f['coders'][0]['id'] in ('00', '040108', '040202'): return f['coders'][0]['id']
    order = []; out = f['main_out']
    while True:
        c = next(c for c in f['coders'] if c['out0'] <= out < c['out0'] + c['nout'])
        if c['nin'] != 1 or c['nout'] != 1: raise ValueError(f'complex coder {c["id"]} (e.g. BCJ2) unsupported')
        order.append(c); inp = c['in0']
        b = [o for (i, o) in f['bind'] if i == inp]
        if not b: assert f['packed'] == [inp]; break
        out = b[0]
    flt = []
    for c in order:
        p = c['props']
        if c['id'] == '030101':
            d = p[0]; lc = d % 9; d //= 9; lp = d % 5; pb = d // 5
            flt.append({'id': lzma.FILTER_LZMA1, 'dict_size': struct.unpack('<I', p[1:5])[0], 'lc': lc, 'lp': lp, 'pb': pb})
        elif c['id'] == '21':
            b0 = p[0]; flt.append({'id': lzma.FILTER_LZMA2, 'dict_size': (2 | (b0 & 1)) << (b0 // 2 + 11) if b0 < 40 else 0xFFFFFFFF})
        elif c['id'] == '03030103': flt.append({'id': lzma.FILTER_X86})
        elif c['id'] == '03': flt.append({'id': lzma.FILTER_DELTA, 'dist': p[0] + 1})
        else: raise ValueError(f'coder {c["id"]} unsupported (06f10701 = AES, 030401 = PPMd)')
    return flt


def decoder(f):
    kind = chain_filters(f)
    if kind == '00': return None
    if kind == '040108': return zlib.decompressobj(-15)
    if kind == '040202': return bz2.BZ2Decompressor()
    return lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=kind)


def folder_stream(fh, start, psize, f):
    """Yield the unpacked bytes of one folder, in bounded chunks."""
    dec = decoder(f); fh.seek(start); left = psize; produced = 0; total = f['usize']
    while produced < total:
        data = fh.read(min(CHUNK, left)) if left else b''; left -= len(data)
        if dec is None:
            if not data: raise IOError('truncated copy stream')
            out = data
        elif isinstance(dec, lzma.LZMADecompressor):
            out = dec.decompress(data, max_length=CHUNK)
            while not dec.needs_input and not dec.eof and produced + len(out) < total:
                more = dec.decompress(b'', max_length=CHUNK)
                if not more: break
                out += more
        else:
            out = dec.decompress(data)
        if not out and not data: raise IOError('decoder stalled / truncated packed stream')
        out = out[:total - produced]; produced += len(out)
        if out: yield out


def safe_rel(name):
    parts = [p for p in name.replace('\\', '/').split('/') if p not in ('', '.')]
    if not parts or any(p == '..' or ':' in p for p in parts): raise ValueError(f'unsafe path in archive: {name!r}')
    return PurePosixPath(*parts)


def read_headers(fh):
    sh = fh.read(32)
    if sh[:6] != b'7z\xbc\xaf\x27\x1c': raise ValueError('not a 7z archive')
    if zlib.crc32(sh[12:32]) != struct.unpack('<I', sh[8:12])[0]: raise ValueError('start header CRC mismatch')
    nho, nhs, nhc = struct.unpack('<QQI', sh[12:32]); fh.seek(32 + nho); hdr = fh.read(nhs)
    if zlib.crc32(hdr) != nhc: raise ValueError('next header CRC mismatch')
    r = R(hdr); t = r.byte(); encoded = t == 0x17
    if encoded:
        si = streams_info(r); f = si['folders'][0]; start = 32 + si['pack']['pos']
        hdr = b''.join(folder_stream(fh, start, sum(si['pack']['sizes'][:len(f['packed'])]), f))
        if f['crc'] is not None and zlib.crc32(hdr) != f['crc']: raise ValueError('encoded header CRC mismatch')
        r = R(hdr); t = r.byte()
    if t != 0x01: raise ValueError(f'unexpected header type {t}')
    main = None; files = None
    while True:
        t = r.byte()
        if t == 0: break
        if t == 0x02:
            while r.byte() != 0: r.take(r.num())
        elif t == 0x03: streams_info(r)
        elif t == 0x04: main = streams_info(r)
        elif t == 0x05: files = files_info(r)
        else: raise ValueError(f'Header property {t}')
    return encoded, main, files


def main(archive, outdir, manifest, list_only=False):
    archive = Path(archive); outdir = Path(outdir)
    with open(archive, 'rb') as fh:
        encoded, ms, (names, kinds) = read_headers(fh)
        folders = ms['folders'] if ms else []
        coders = sorted({'+'.join(c['id'] for c in f['coders']) for f in folders})
        # file -> (folder, substream) mapping
        stream_files = [i for i, k in enumerate(kinds) if k == 'file']; plan = []; it = iter(stream_files)
        for j, f in enumerate(folders):
            for s in range(ms['nun'][j]): plan.append((next(it), j, s))
        rows = {i: dict(name=names[i], kind=kinds[i]) for i in range(len(names))}
        for i, j, s in plan: rows[i].update(size=ms['sizes'][j][s], crc=ms['crcs'][j][s], folder=j)
        if list_only:
            print(json.dumps(dict(encoded_header=encoded, coders=coders, n_entries=len(names), n_folders=len(folders),
                                  entries=[rows[i] for i in range(len(names))]), indent=1, ensure_ascii=False)); return
        if outdir.exists() and any(outdir.iterdir()): raise SystemExit(f'output dir not empty: {outdir}')
        outdir.mkdir(parents=True, exist_ok=True)
        for i, k in enumerate(kinds):
            rel = safe_rel(names[i])
            if k == 'dir': (outdir / rel).mkdir(parents=True, exist_ok=True)
            elif k == 'emptyfile': (outdir / rel).parent.mkdir(parents=True, exist_ok=True); (outdir / rel).write_bytes(b''); rows[i].update(size=0, crc_ok=True)
        pos = 32 + ms['pack']['pos'] if folders else 0; pi = 0
        for j, f in enumerate(folders):
            npk = len(f['packed']); psize = sum(ms['pack']['sizes'][pi:pi + npk]); pi += npk
            members = [(i, s) for (i, jj, s) in plan if jj == j]; mi = 0; cur = None
            def open_next():
                i, s = members[mi]; rel = safe_rel(names[i]); p = outdir / rel; p.parent.mkdir(parents=True, exist_ok=True)
                return dict(i=i, left=ms['sizes'][j][s], crc=0, fh=open(str(p) + '.part', 'wb'), path=p)
            def close(c):
                c['fh'].close(); rr = rows[c['i']]; ok = rr['crc'] is None or (c['crc'] & 0xFFFFFFFF) == rr['crc']
                rr['crc_ok'] = ok if rr['crc'] is not None else None
                if ok: os.replace(str(c['path']) + '.part', c['path'])
                else: print('CRC FAIL', rr['name'], flush=True)
            if members: cur = open_next()
            for out in folder_stream(fh, pos, psize, f):
                mv = memoryview(out)
                while len(mv):
                    while cur is not None and cur['left'] == 0:
                        close(cur); mi += 1; cur = open_next() if mi < len(members) else None
                    if cur is None: raise IOError('more data than declared substreams')
                    k = min(cur['left'], len(mv)); cur['fh'].write(mv[:k]); cur['crc'] = zlib.crc32(mv[:k], cur['crc']); cur['left'] -= k; mv = mv[k:]
            while cur is not None:
                if cur['left'] != 0: raise IOError(f'short folder {j}')
                close(cur); mi += 1; cur = open_next() if mi < len(members) else None
            pos += psize
            print(f'folder {j + 1}/{len(folders)} done', flush=True)
    ent = [rows[i] for i in range(len(names))]
    files = [e for e in ent if e['kind'] != 'dir']
    summary = dict(archive=str(archive), archive_bytes=archive.stat().st_size, outdir=str(outdir), encoded_header=encoded, coders=coders,
                   n_entries=len(ent), n_files=len(files), n_dirs=sum(e['kind'] == 'dir' for e in ent),
                   bytes_out=int(sum(e.get('size', 0) for e in files)),
                   crc_checked=sum(e.get('crc_ok') is not None for e in files), crc_failed=sum(e.get('crc_ok') is False for e in files),
                   all_ok=all(e.get('crc_ok') is not False for e in files), entries=ent)
    Path(manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(manifest).write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'entries'}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    main(a[0], a[1] if len(a) > 1 else '.', a[2] if len(a) > 2 else 'manifest.json', '--list' in sys.argv)
