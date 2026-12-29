"""Build the self-contained latency bundle (reads project files only; writes only into --dest).

  python build_bundle.py --dest "T:\\瞳孔检测\\latency_bench\\bundle" [--pupilext 50]

Contents: frozen method files copied verbatim (sha256 recorded and compared with the freeze records), the Tracker class
extracted verbatim from v11_track.py, the pinned 3DeepVOG files and weights, vendored MONAI 1.5.1, unlabeled test
images (frames already exported for the four external annotation sets; PupilEXT frames decoded from the original zips)
and two short videos (LPW 1.avi, development; APURE 10F/audio/eye_left.mp4). No labels are copied.
"""
import sys, ast, json, shutil, hashlib, argparse
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MHDIR = ROOT / 'experiments' / 'v2_geometry_consistency'
E0 = ROOT / 'research' / 'uda_e0_final_20261101'
R = ROOT / 'research'
APURE_FRAMES = ROOT.parent / '方向A_瞳孔尺度偏差' / 'research' / 'apure_protocol' / 'frames'
APURE_VIDEO = Path(r'F:\瞳孔数据集\APURE\extracted\10F\audio\eye_left.mp4')
LPW_VIDEO = ROOT / 'data' / 'raw' / 'LPW' / '1' / '1.avi'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pupilext_even(D, step=6):
    """Every 6th annotated PupilEXT item (50 of 300, spread over the whole recording). Added 2026-11-18 after the first
    latency run: the first 50 items lie mostly in the dark phase at the start of the recording and over-represent
    images without a pupil, which trigger the v1.1 fallback search."""
    sys.path.insert(0, str(MHDIR)); import pupilext_data as X
    aset = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8')); out = D / 'images' / 'pupilext_even'; out.mkdir(parents=True, exist_ok=True)
    for k, it in enumerate(aset['items'][::step]):
        im = X.image(it['cam'], it['frame']); im = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        (out / f'{k:04d}.png').write_bytes(cv2.imencode('.png', im)[1].tobytes())
    shutil.copy2(HERE / 'bench.py', D / 'bench.py'); print('pupilext_even', len(aset['items'][::step]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dest', required=True); ap.add_argument('--pupilext', type=int, default=50)
    ap.add_argument('--only-pupilext-even', action='store_true'); a = ap.parse_args()
    D = Path(a.dest); D.mkdir(parents=True, exist_ok=True); manifest = dict(files={}, notes=[])
    if a.only_pupilext_even: pupilext_even(D); return
    # 1. code
    for f in ['mh_canon.py', 'mh_canon_v11.py']: shutil.copy2(MHDIR / f, D / f)
    for f in ['det3d.py', 'bench.py']: shutil.copy2(HERE / f, D / f)
    src = (MHDIR / 'v11_track.py').read_text(encoding='utf8'); tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Tracker')
    (D / 'track_frozen.py').write_text('"""Tracker class extracted verbatim from experiments/v2_geometry_consistency/v11_track.py (frozen v1.1 V2)."""\n'
                                      'import numpy as np\nfrom mh_canon import lb_params\n\n\n' + ast.get_source_segment(src, cls) + '\n', encoding='utf8')
    manifest['source_sha256'] = {'mh_canon.py': sha(MHDIR / 'mh_canon.py'), 'mh_canon_v11.py': sha(MHDIR / 'mh_canon_v11.py'), 'v11_track.py': sha(MHDIR / 'v11_track.py')}
    fz10 = json.loads((R / 'v2_phase1_20261104' / 'mh_canon_freeze.json').read_text(encoding='utf-8-sig'))
    fz11 = json.loads((R / 'v11_dev_20261111' / 'mh_canon_v11_freeze.json').read_text(encoding='utf-8-sig'))
    manifest['freeze_records_mention'] = {k: (v in json.dumps(fz10) or v in json.dumps(fz11)) for k, v in manifest['source_sha256'].items()}
    # 2. 3DeepVOG pinned files + vendored MONAI
    T = D / 'third_party' / '3DeepVOG'
    for rel in ['LICENSE.txt', 'threedeepvog/models/deepvog3d_model.py', 'threedeepvog/models/segmentation_model.py', 'threedeepvog/models/SegResNet_weights.pth',
                'threedeepvog/module/PostProcessing.py', 'threedeepvog/module/EllipseFitting.py']:
        (T / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(E0 / 'third_party' / '3DeepVOG' / rel, T / rel)
    if not (D / 'vendor' / 'monai').exists():
        shutil.copytree(E0 / 'vendor' / 'monai', D / 'vendor' / 'monai', ignore=shutil.ignore_patterns('__pycache__'))
    # 3. images (unlabeled)
    I = D / 'images'
    for name, srcdir in [('spectrosense', R / 'v2_external3_spectrosense_20261111' / 'annotation' / 'frames'),
                         ('aria', R / 'v2_external4_aria_20261112' / 'annotation' / 'frames'), ('apure', APURE_FRAMES)]:
        (I / name).mkdir(parents=True, exist_ok=True); n = 0
        for f in sorted(srcdir.iterdir()):
            if f.suffix.lower() in ('.png', '.jpg', '.jpeg'): shutil.copy2(f, I / name / f.name); n += 1
        manifest['files'][name] = n
    sys.path.insert(0, str(MHDIR)); import pupilext_data as X
    aset = json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8')); (I / 'pupilext').mkdir(parents=True, exist_ok=True)
    for k, it in enumerate(aset['items'][:a.pupilext]):
        im = X.image(it['cam'], it['frame']); im = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        (I / 'pupilext' / f'{k:04d}.png').write_bytes(cv2.imencode('.png', im)[1].tobytes())
    manifest['files']['pupilext'] = a.pupilext
    # 4. videos
    (D / 'videos').mkdir(exist_ok=True)
    shutil.copy2(LPW_VIDEO, D / 'videos' / 'lpw_1.avi'); shutil.copy2(APURE_VIDEO, D / 'videos' / 'apure_10F_audio_eye_left.mp4')
    manifest['notes'].append('LPW 1.avi = development video (640x480, 95 fps); APURE 10F audio eye_left = external video (400x400, 60 fps), timing only.')
    (D / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps(manifest, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
