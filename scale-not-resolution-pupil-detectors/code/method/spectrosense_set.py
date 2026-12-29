"""Build and freeze the SpectroSense blind-annotation set (external validation 2 of the monocular paper).

  python -I spectrosense_set.py <dataset_root> <out_dir> <demographic_csv>

Sampling uses ONLY file names (timestamps), video container metadata (frame count, fps) and the demographic table;
no pixel is inspected for sampling, no detector is run, no Pupil Labs output (*.pldata, gazecalibration csv,
*_PLsettings.png, sum_tab.pdf, sample_phase_tab.pdf) is opened.
  stills : per participant, the time-ordered spectra/*.jpg list is split into 3 equal-count bins; one image per bin
           drawn uniformly at random                                        -> 3 x 83 = 249
  video  : per participant, one frame of gazecalibration/000/eye0.mp4 drawn uniformly in [10 s, end - 5 s]  -> 83
  repeat : 50 items (40 stills + 10 video frames) drawn at random for pass 2 (>= 12 h after pass 1)
  order  : pass-1 and pass-2 orders shuffled.  seed 20261111.
Frames are exported for the annotation tool: stills copied byte-for-byte; video frames decoded sequentially
(exact index) and written as lossless PNG. sha256 of every exported file is recorded.
Self-contained (no project imports) so it runs with -I on downloaded data.
"""
import csv, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np, cv2

SEED = 20261111; N_STILL = 3; REPEAT = (40, 10)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(root, out, demo_csv):
    root, out = Path(root), Path(out); rng = np.random.default_rng(SEED)
    demo = {r['id']: r for r in csv.DictReader(open(demo_csv, encoding='utf8'))}
    pids = sorted(p.name for p in root.iterdir() if p.is_dir())
    items = []
    for pid in pids:
        d = demo.get(pid, {}); meta = {k: d.get(k) for k in ['age', 'age_group', 'sex', 'visual_aid', 'contact_lenses', 'iris_colour']}
        stills = sorted((root / pid / 'spectra').glob('*.jpg'), key=lambda p: p.stem)
        for b in np.array_split(np.arange(len(stills)), N_STILL):
            f = stills[int(rng.choice(b))]
            items.append(dict(kind='still', pid=pid, src=f.relative_to(root).as_posix(), stamp=f.stem, **meta))
        v = root / pid / 'gazecalibration' / '000' / 'eye0.mp4'
        cap = cv2.VideoCapture(str(v)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
        lo, hi = int(10 * fps), int(n - 5 * fps); fr = int(rng.integers(lo, hi))
        items.append(dict(kind='video', pid=pid, src=v.relative_to(root).as_posix(), frame=fr, fps=fps, n_frames=n, **meta))
    for k, it in enumerate(items): it['item'] = k
    st = [k for k, it in enumerate(items) if it['kind'] == 'still']; vi = [k for k, it in enumerate(items) if it['kind'] == 'video']
    rep = sorted(rng.choice(st, REPEAT[0], replace=False).tolist() + rng.choice(vi, REPEAT[1], replace=False).tolist())
    p1 = rng.permutation(len(items)).tolist(); p2 = rng.permutation(rep).tolist()
    fr_dir = out / 'frames'; fr_dir.mkdir(parents=True, exist_ok=True)
    for it in items:
        if it['kind'] == 'still':
            dst = fr_dir / f"{it['item']:04d}.jpg"; shutil.copyfile(root / it['src'], dst)
        else:
            cap = cv2.VideoCapture(str(root / it['src'])); i = -1; img = None
            while i < it['frame']:
                ok = cap.grab(); i += 1
                if not ok: raise IOError(f"video ended before frame {it['frame']}: {it['src']}")
            ok, img = cap.retrieve(); cap.release()
            dst = fr_dir / f"{it['item']:04d}.png"   # cv2.imwrite cannot handle non-ASCII paths on Windows -> encode in memory
            dst.write_bytes(cv2.imencode('.png', cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img)[1].tobytes())
        it['file'] = dst.name; it['file_sha256'] = sha(dst)
        print('exported', it['item'], it['kind'], it['pid'], flush=True)
    spec = dict(dataset='SpectroSense (figshare 28176839, CC BY 4.0)', date='2026-11-11', seed=SEED, n_participants=len(pids), n_items=len(items),
                n_still=len(st), n_video=len(vi), rule=__doc__, items=items, repeat_items=rep, pass1_order=p1, pass2_order=p2)
    (out / 'annotation_set.json').write_text(json.dumps(spec, indent=1, ensure_ascii=False), encoding='utf8')
    h = sha(out / 'annotation_set.json'); (out / 'annotation_set.sha256.txt').write_text(h + '\n', encoding='utf8'); print('annotation_set sha256', h)


if __name__ == '__main__':
    main(*sys.argv[1:4])
