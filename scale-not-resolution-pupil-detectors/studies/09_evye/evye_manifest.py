"""EV-Eye: integrity manifest and label-only pupil-size statistics (no detector is run, no image content is analysed).

  python -I evye_manifest.py <EV-Eye dir containing left/ and right/> <out.json>

For every h5 file: byte size, sha256, number of images, and from /label only (the authors' ellipse masks) the pupil major axis D
of each image (cv2.fitEllipse on the outer contour of the largest mask component).  footprint = D * min(320/346, 240/260); s =
footprint / 43.9257 (3DeepVOG source scale).  The /data arrays (images) are not read except for their shape.
Refuses to overwrite.
"""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np, h5py, cv2
src = Path(sys.argv[1]); outf = Path(sys.argv[2]); assert not outf.exists(), 'refusing to overwrite'
S1 = min(320 / 346, 240 / 260); DSRC = 43.9257
files = sorted(src.glob('*/*.h5')); assert len(files) == 288, len(files)
rows = []; t0 = time.time()
for i, p in enumerate(files):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    with h5py.File(p, 'r') as f:
        shp = f['data'].shape; lab = f['label'][...]
    assert lab.shape == shp and shp[:2] == (346, 260), (p, shp)
    D = []
    for k in range(shp[2]):
        m = (lab[:, :, k].T > .5).astype(np.uint8)           # -> 260 x 346
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs: D.append(None); continue
        c = max(cs, key=cv2.contourArea)
        D.append(round(float(max(cv2.fitEllipse(c)[1])), 2) if len(c) >= 5 else None)
    eye = p.parent.name; user = int(p.name.split('_')[0][4:]); sess = p.stem.split('_', 1)[1]
    rows.append(dict(file=f'{eye}/{p.name}', bytes=p.stat().st_size, sha256=h.hexdigest(), eye=eye, user=user, session=sess, n=int(shp[2]), D=D))
    print(f'done {i + 1}/{len(files)}', round(time.time() - t0), flush=True)
allD = np.array([d for r in rows for d in r['D'] if d is not None])
fp = allD * S1
per_user = {}
for u in sorted({r['user'] for r in rows}):
    d = np.array([x for r in rows if r['user'] == u for x in r['D'] if x is not None]) * S1
    per_user[u] = dict(n=int(len(d)), footprint_median=round(float(np.median(d)), 1), s_median=round(float(np.median(d) / DSRC), 3))
summary = dict(n_files=len(rows), n_images=int(sum(r['n'] for r in rows)), n_with_mask=int(len(allD)),
               D_p5_50_95=np.round(np.percentile(allD, [5, 50, 95]), 1).tolist(), footprint_p5_50_95=np.round(np.percentile(fp, [5, 50, 95]), 1).tolist(),
               s_p5_50_95=np.round(np.percentile(fp / DSRC, [5, 50, 95]), 3).tolist(), share_s_below_0p6=round(float(np.mean(fp / DSRC < .6) * 100), 1),
               user_s_median_range=[min(v['s_median'] for v in per_user.values()), max(v['s_median'] for v in per_user.values())])
outf.parent.mkdir(parents=True, exist_ok=True)
outf.write_text(json.dumps(dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), letterbox=S1, d_src=DSRC, summary=summary, per_user=per_user, files=rows), indent=1), encoding='utf8')
print(json.dumps(summary), flush=True)
