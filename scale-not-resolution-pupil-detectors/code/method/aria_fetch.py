"""Download selected AEA main_vrs files listed in the user's download-URL JSON (URLs are never printed or stored).

  python -I aria_fetch.py <urls.json> <out_dir> --smallest 2         (pilot: the 2 smallest, from different locations)
  python -I aria_fetch.py <urls.json> <out_dir> --names a,b,...
Each file is downloaded to <name>.part, sha1-checked against the JSON, then renamed. Resumable (HTTP Range).
"""
import hashlib, json, sys, time, urllib.request
from pathlib import Path


def sha1(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()


PIECE = 64 << 20   # bounded Range pieces: an open-ended 'bytes=N-' request on multi-GB files stalled on this CDN


def fetch(url, dest, size):
    part = Path(str(dest) + '.part'); got = part.stat().st_size if part.exists() else 0; t0 = time.time(); last = 0
    while got < size:
        end = min(size, got + PIECE) - 1
        req = urllib.request.Request(url, headers={'Range': f'bytes={got}-{end}', 'User-Agent': 'research-download/1.0'})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != end - got + 1: raise IOError(f'short piece {len(data)}')
            with open(part, 'ab') as f: f.write(data)
        except Exception as e:
            print('retry after error:', type(e).__name__, flush=True); time.sleep(10)
        got = part.stat().st_size if part.exists() else 0   # a failure before the first piece leaves no .part file
        if got - last >= 512 << 20: last = got; print(f'  {got / 1e9:.2f}/{size / 1e9:.2f} GB, {got / 1e6 / max(time.time() - t0, 1):.1f} MB/s', flush=True)
    return part


def main(js, out, mode, arg):
    seqs = json.load(open(js, encoding='utf8'))['sequences']; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = [(n, s['main_vrs']) for n, s in seqs.items() if 'main_vrs' in s]
    if mode == '--smallest':
        pick = []; locs = set()
        for n, v in sorted(rows, key=lambda r: r[1]['file_size_bytes']):
            loc = n.split('_')[0]
            if loc not in locs: pick.append((n, v)); locs.add(loc)
            if len(pick) >= int(arg): break
    else:
        want = set(arg.split(',')); pick = [(n, v) for n, v in rows if n in want]
    for n, v in pick:
        dest = out / f'{n}.vrs'
        if dest.exists(): print('have', n); continue
        print('downloading', n, round(v['file_size_bytes'] / 1e6), 'MB', flush=True)
        part = fetch(v['download_url'], dest, v['file_size_bytes'])
        ok = sha1(part) == v['sha1sum']; print('sha1', 'OK' if ok else 'MISMATCH', n, flush=True)
        if ok: part.rename(dest)


if __name__ == '__main__':
    main(*sys.argv[1:5])
