"""Read-only extraction from the archive zip of what frozen-weight inference needs, into <out>/project/... (same relative layout, so the
original modules find ROOT). The archive is not modified. Usage: python rev6_extract.py <archive.zip> <out dir>"""
import zipfile, sys, os, json, time
zp, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zp); names = z.namelist(); S = set(names)
R = 'project/research/amodal_occlusion_20261104/'
F = json.loads(z.read(R + 'final_freeze.json')); runs = list(F['runs']) + ['paste_s0', 'paste_s1', 'paste_s2']
want = [n for n in names if n.startswith('project/experiments/') and n.count('/') == 2 and (n.split('/')[-1].startswith('amodal_') or n.endswith('rev_common.py')) and n.endswith('.py')]
want += [R + 'final_freeze.json', R + 'classical_val.json', 'project/third_party/downloads/resnet34-b627a593.pth']
want += [n for n in names if n.startswith('project/third_party/ellseg_source/EllSeg-master/') and not n.endswith('/') and (n.endswith('.py') or n.endswith('all.git_ok'))]
for r in runs: want += [R + f'runs/{r}/best.pt', R + f'runs/{r}/complete.json']
want += ['project/data/cache/swifteye/images.npy', 'project/data/cache/swifteye/meta.npz', 'project/data/cache/swifteye/manifest.json']
want += [n for n in names if n.startswith(R + 'swifteye/preds/') and n.endswith('.npy')]
miss = [w for w in want if w not in S]; print('runs', len(runs), 'files', len(want), 'missing', miss, flush=True)
tot = sum(z.getinfo(w).file_size for w in want if w in S); print(f'total {tot / 1e9:.2f} GB', flush=True); t0 = time.time(); done = 0
for k, w in enumerate([w for w in want if w in S]):
    dst = os.path.join(out, w.replace('/', os.sep)); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not (os.path.exists(dst) and os.path.getsize(dst) == z.getinfo(w).file_size):
        with z.open(w) as src, open(dst + '.part', 'wb') as f:
            while True:
                b = src.read(1 << 24)
                if not b: break
                f.write(b)
        os.replace(dst + '.part', dst)
    done += 1
    if done % 10 == 0: print(f'done {done}/{len(want)} {time.time() - t0:.0f}s', flush=True)
json.dump(dict(runs=runs, files=len(want), missing=miss, bytes=tot), open(os.path.join(out, 'extract_manifest.json'), 'w'), indent=1)
print(f'done {done}/{len(want)} finished', flush=True)
