"""Safe ZIP extraction + detector-free inventory for downloaded datasets (used for SpectroSense, external validation 2).

  python -I zip_extract_inventory.py <archive.zip> <empty_output_dir> <manifest.json> [--list-only]

- Refuses unsafe member paths (absolute, drive letters, '..'); every member is fully read and its CRC-32 checked by
  zipfile while being written (.part then rename).
- Inventory: per-member name, size, CRC status; per top-level folder counts by extension; image dimensions read from the
  PNG IHDR / JPEG SOF / BMP header only (no pixel decoding). CSV/TXT/PDF/XLSX contents are NOT opened.
Self-contained (no project imports) so it runs with -I on untrusted data.
"""
import json, os, struct, sys, zipfile
from pathlib import Path, PurePosixPath

IMG = {'.png', '.jpg', '.jpeg', '.bmp'}


def safe_rel(name):
    parts = [p for p in name.replace('\\', '/').split('/') if p not in ('', '.')]
    if not parts or any(p == '..' or ':' in p for p in parts): raise ValueError(f'unsafe path: {name!r}')
    return PurePosixPath(*parts)


def img_dims(head, ext):
    try:
        if ext == '.png' and head[:8] == b'\x89PNG\r\n\x1a\n': return struct.unpack('>II', head[16:24])
        if ext == '.bmp' and head[:2] == b'BM': w, h = struct.unpack('<ii', head[18:26]); return w, abs(h)
        if ext in ('.jpg', '.jpeg') and head[:2] == b'\xff\xd8':
            i = 2
            while i + 9 < len(head):
                if head[i] != 0xFF: i += 1; continue
                m = head[i + 1]; L = struct.unpack('>H', head[i + 2:i + 4])[0]
                if m in (0xC0, 0xC1, 0xC2): h, w = struct.unpack('>HH', head[i + 5:i + 9]); return w, h
                i += 2 + L
    except Exception: pass
    return None


def main(arc, out, manifest, list_only):
    arc = Path(arc); out = Path(out); rows = []
    with zipfile.ZipFile(arc) as z:
        infos = z.infolist()
        if not list_only:
            if out.exists() and any(out.iterdir()): raise SystemExit(f'output dir not empty: {out}')
            out.mkdir(parents=True, exist_ok=True)
        for k, zi in enumerate(infos):
            rel = safe_rel(zi.filename); ext = rel.suffix.lower()
            r = dict(name=str(rel), dir=zi.is_dir(), size=zi.file_size, csize=zi.compress_size, crc=f'{zi.CRC:08x}')
            if zi.is_dir():
                if not list_only: (out / rel).mkdir(parents=True, exist_ok=True)
                rows.append(r); continue
            if not list_only:
                p = out / rel; p.parent.mkdir(parents=True, exist_ok=True); head = b''
                try:
                    with z.open(zi) as src, open(str(p) + '.part', 'wb') as dst:
                        while True:
                            b = src.read(16 << 20)
                            if not b: break
                            if len(head) < 65536: head += b[:65536 - len(head)]
                            dst.write(b)
                    os.replace(str(p) + '.part', p); r['crc_ok'] = True
                except zipfile.BadZipFile as e:
                    r['crc_ok'] = False; r['error'] = str(e); print('CRC FAIL', rel, flush=True)
                if ext in IMG: r['dims'] = img_dims(head, ext)
            rows.append(r)
            if (k + 1) % 5000 == 0: print(f'{k + 1}/{len(infos)}', flush=True)
    files = [r for r in rows if not r['dir']]
    by_top = {}
    for r in files:
        top = r['name'].split('/')[0] if '/' in r['name'] else '(root)'
        ext = Path(r['name']).suffix.lower() or '(none)'
        d = by_top.setdefault(top, {}); d.setdefault(ext, [0, 0]); d[ext][0] += 1; d[ext][1] += r['size']
    ext_tot = {}
    for r in files:
        e = Path(r['name']).suffix.lower() or '(none)'; ext_tot.setdefault(e, [0, 0]); ext_tot[e][0] += 1; ext_tot[e][1] += r['size']
    dims = {}
    for r in files:
        if r.get('dims'): key = 'x'.join(map(str, r['dims'])); dims[key] = dims.get(key, 0) + 1
    summ = dict(archive=str(arc), archive_bytes=arc.stat().st_size, outdir=None if list_only else str(out), list_only=list_only,
                n_members=len(rows), n_files=len(files), bytes_out=sum(r['size'] for r in files),
                crc_failed=sum(r.get('crc_ok') is False for r in files), by_extension={k: dict(n=v[0], bytes=v[1]) for k, v in sorted(ext_tot.items())},
                image_dims=dims, n_top_folders=len(by_top), members=rows)
    Path(manifest).parent.mkdir(parents=True, exist_ok=True); Path(manifest).write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps({k: v for k, v in summ.items() if k != 'members'}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    main(a[0], a[1], a[2], '--list-only' in sys.argv)
