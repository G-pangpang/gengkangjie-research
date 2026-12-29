"""Read-only extraction from the archive zip of the inputs of revision8_plan.md into rev6/project (same relative layout).
Usage: python rev8_extract.py <archive.zip> <out dir>"""
import zipfile, sys, os, time
zp, out = sys.argv[1], sys.argv[2]
z = zipfile.ZipFile(zp); R = 'project/research/amodal_occlusion_20261104/'; C = 'project/data/cache/'
want = [C + f'amodal_blink/{s}_{k}' for s in ('val', 'test') for k in ('meta.npz', 'episodes.npy', 'images.npy')]
want += [R + f'blink/{s}/preds/tts_s{k}.npy' for s in ('val', 'test') for k in range(3)]
VID = {3: 'eye0', 6: 'eye1', 9: 'eye0', 12: 'eye0', 16: 'eye0', 19: 'eye0'}
for s, e in VID.items():
    want += [C + f'IREye4Task_labels/{e}_sub{s}.txt', C + f'IREye4Task_labels/tasks_sub{s}.csv', C + f'IREye4Task/{e}_sub{s}.mp4',
             R + f'revision_20261107/downstream/sub{s}_pred.npz', R + f'revision3_20261108/downstream/sub{s}_pred3.npz']
want += ['project/experiments/rev_downstream.py', 'project/experiments/rev3_downstream.py', R + 'revision_20261107/downstream/episodes.csv']
t0 = time.time()
for k, w in enumerate(want):
    dst = os.path.join(out, *w.split('/')); os.makedirs(os.path.dirname(dst), exist_ok=True); size = z.getinfo(w).file_size
    if not (os.path.exists(dst) and os.path.getsize(dst) == size):
        with z.open(w) as src, open(dst + '.part', 'wb') as f:
            while True:
                b = src.read(1 << 24)
                if not b: break
                f.write(b)
        os.replace(dst + '.part', dst)      # zipfile checks the CRC while reading
    print(f'done {k + 1}/{len(want)} {w} {time.time() - t0:.0f}s', flush=True)
