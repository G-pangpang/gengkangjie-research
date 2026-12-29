"""SE-Occ (swifteye/swifteye_hypotheses.json): build the frame cache of the Swift-Eye test data. Labels and images only, NO models.
Reads data/external/swifteye_test/test_data.zip without extracting it. Every annotated frame: grayscale, full frame 346x260 -> 320x240
(INTER_AREA). Reference = annotated oriented box of the full pupil ellipse (centre = corner mean, semi-axes = half edges, angle = long edge).
Writes data/cache/swifteye/{images.npy, meta.npz, manifest.json}. Also checks that the reference passed through the scoring path gives zero error."""
import sys, json, zipfile, hashlib
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M

ZIP = M.ROOT / 'data/external/swifteye_test/test_data.zip'; DST = M.ROOT / 'data/cache/swifteye'
SHA = '1352BB06F9F71CC18787D02EB4D6F9272478430DEEAE0451C0107AA06A6CC304'

def ellipse(p):
    p = p.reshape(4, 2); e1, e2 = p[1] - p[0], p[2] - p[1]; l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2); v = e1 if l1 >= l2 else e2
    return np.array([*p.mean(0), max(l1, l2) / 2, min(l1, l2) / 2, np.degrees(np.arctan2(v[1], v[0]))], np.float64)

def main():
    h = hashlib.sha256(ZIP.read_bytes()).hexdigest().upper(); assert h == SHA, h
    z = zipfile.ZipFile(ZIP); names = sorted(n for n in z.namelist() if '/annotations/' in n and n.endswith('.txt'))
    rows = []
    for n in names:
        t = z.read(n).decode().split('\n'); p = np.array([float(x) for x in t[0].split(':')[1].split()]); occ = float(t[1].split(':')[1])
        _, user, eye, sess, seq, _, f = n.split('/'); rows.append(dict(user=int(user), eye=eye, seq=f'{user}/{eye}/{sess}/{seq}', frame=int(f.split('_')[0]), occ=occ, ref=ellipse(p),
                                                                    img=n.replace('/annotations/', '/images/')[:-4] + '.png'))
    by_seq = {}
    for r in rows: by_seq.setdefault(r['seq'], []).append(r)
    for r in rows:   # axes identical to an open frame (< 0.25) of the same sequence = copied annotation
        r['copied'] = bool(r['occ'] >= 0.25 and any(o['occ'] < 0.25 and abs(o['ref'][2] - r['ref'][2]) + abs(o['ref'][3] - r['ref'][3]) < 1e-3 for o in by_seq[r['seq']]))
    ims, hw = [], []
    for r in rows:
        im = cv2.imdecode(np.frombuffer(z.read(r['img']), np.uint8), cv2.IMREAD_GRAYSCALE); hw.append([im.shape[1], im.shape[0]])
        ims.append(cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA))
    DST.mkdir(parents=True, exist_ok=True); np.save(DST / 'images.npy', np.stack(ims))
    m = dict(user=np.array([r['user'] for r in rows]), eye=np.array([r['eye'] for r in rows]), seq=np.array([r['seq'] for r in rows]), frame=np.array([r['frame'] for r in rows]),
             occ=np.array([r['occ'] for r in rows], np.float32), ref=np.stack([r['ref'] for r in rows]).astype(np.float32), hw=np.array(hw), copied=np.array([r['copied'] for r in rows]))
    np.savez(DST / 'meta.npz', **m)
    # scoring-path check: reference -> 640-frame params -> back; errors must be ~0
    s = 640 / m['hw'][:, 0]; ref = m['ref'].astype(np.float64)
    P = np.stack([M.to_param(np.array([r[0] * si, r[1] * si, r[2] * si, r[3] * si, np.radians(r[4])])) for r, si in zip(ref, s)])
    r_back = np.exp(P[:, 2]) / s; de = r_back / np.sqrt(ref[:, 2] * ref[:, 3]) - 1; ce = np.linalg.norm(P[:, :2] / s[:, None] - ref[:, :2], axis=1) * s
    man = dict(n=len(rows), users=int(len(set(m['user']))), hw=sorted({tuple(x) for x in m['hw'].tolist()}), heavy=int((m['occ'] >= 0.5).sum()), partial=int(((m['occ'] >= 0.25) & (m['occ'] < 0.5)).sum()),
               open=int((m['occ'] < 0.25).sum()), heavy_copied=int((m['copied'] & (m['occ'] >= 0.5)).sum()), zip_sha256=SHA,
               check_max_abs_diam_err=float(np.abs(de).max()), check_max_centre_err_px640=float(ce.max()))
    (DST / 'manifest.json').write_text(json.dumps(man, indent=1), encoding='utf8'); print(json.dumps(man))

if __name__ == '__main__':
    main()
