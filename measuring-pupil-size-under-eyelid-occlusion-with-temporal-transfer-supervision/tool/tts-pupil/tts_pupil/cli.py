"""Command line: tts-pupil INPUT -o result.csv [options]; tts-pupil --selftest"""
import argparse
import csv
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from .core import COLUMNS, PRESENCE_THRESHOLD, PupilEstimator, usable

IMAGE_EXT = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


def frames(path):
    """Yields (name, image). Images are read through numpy so that non-ASCII paths work on Windows."""
    if path.is_dir():
        for f in sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXT):
            im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                raise OSError(f'cannot read {f}')
            yield f.name, im
    else:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise OSError(f'cannot open {path}')
        while True:
            ok, im = cap.read()
            if not ok:
                break
            yield '', im
        cap.release()


def video_info(path):
    if path.is_dir():
        return 0.0, sum(p.suffix.lower() in IMAGE_EXT for p in path.iterdir())
    cap = cv2.VideoCapture(str(path))
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n


def draw(im, r, i):
    if r['pupil_found'][i]:
        box = ((r['center_x'][i], r['center_y'][i]), (r['major_px'][i], r['minor_px'][i]), r['angle_deg'][i])
        cv2.ellipse(im, box, (0, 200, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(im, 'no pupil', (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return im


def selftest():
    """Runs both models on drawn eye images and compares with stored values."""
    import json
    ref = json.loads((Path(__file__).parent / 'selftest.json').read_text(encoding='utf8'))
    ok = True
    for m in ('ellseg', 'unet'):
        r = PupilEstimator(m).predict(selftest_images())
        dev = float(np.max(np.abs(r['diameter_px'] / np.array(ref[m]) - 1)) * 100)
        ok &= dev < 1.0
        print(f"{m}: diameters {np.round(r['diameter_px'], 1).tolist()}, stored {ref[m]}, largest deviation {dev:.2f}%")
    print('selftest passed' if ok else 'selftest FAILED')
    return 0 if ok else 1


def selftest_images():
    out = []
    for lid in (0, 40):                                        # open eye; upper lid drawn over part of the pupil
        im = np.full((480, 640), 150, np.uint8)
        cv2.ellipse(im, (320, 250), (230, 130), 0, 0, 360, 205, -1)
        cv2.circle(im, (320, 245), 105, 110, -1)
        cv2.circle(im, (320, 245), 45, 25, -1)
        cv2.circle(im, (340, 230), 6, 250, -1)
        if lid:
            cv2.rectangle(im, (0, 0), (639, 200 + lid), 150, -1)
        out.append(cv2.GaussianBlur(im, (0, 0), 1.5))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='tts-pupil', description='Full-pupil diameter and centre from near-infrared eye video, also under partial eyelid occlusion.')
    ap.add_argument('input', nargs='?', type=Path, help='video file or folder of images')
    ap.add_argument('-o', '--output', type=Path, help='CSV file (default: <input>_pupil.csv)')
    ap.add_argument('--model', choices=['ellseg', 'unet'], default='ellseg', help='ellseg: size and centre (default); unet: faster, size and uncertainty')
    ap.add_argument('--device', help='cuda or cpu (default: cuda if available)')
    ap.add_argument('--batch-size', type=int)
    ap.add_argument('--fps', type=float, help='frame rate; needed for image folders, otherwise read from the video')
    ap.add_argument('--padding-ms', type=float, default=17.0, help='samples this close to a frame without pupil are marked unusable (default 17)')
    ap.add_argument('--closure-threshold', type=float, default=PRESENCE_THRESHOLD, help='presence below this value counts as a closed eye (default %(default)s)')
    ap.add_argument('--no-closure', action='store_true', help='switch the closed-eye detection off; give your own signal with --closed-column')
    ap.add_argument('--closed-column', nargs=2, metavar=('CSV', 'COLUMN'), help='your own eye-state signal: one row per frame, non-zero = closed; used in addition to the model')
    ap.add_argument('--flip', choices=['vertical', 'horizontal', 'rotate180'], help='apply before the model so that the upper eyelid is at the top')
    ap.add_argument('--overlay', type=Path, help='write a video with the estimated ellipse (.mp4)')
    ap.add_argument('--selftest', action='store_true', help='check the installation')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.input is None:
        ap.error('an input video or folder is required')
    if not a.input.exists():
        ap.error(f'{a.input} does not exist')
    fps, total = video_info(a.input)
    fps = a.fps or fps
    if not fps or not np.isfinite(fps):
        ap.error('the frame rate is unknown: pass --fps')
    out = a.output or a.input.with_name(a.input.stem + '_pupil.csv')
    if out.resolve() == a.input.resolve():
        ap.error('output would overwrite the input')
    if a.no_closure and not a.closed_column:
        print('WARNING: without closed-eye detection or --closed-column, values from closed eyes are marked usable', file=sys.stderr)
    est = PupilEstimator(a.model, a.device, batch_size=a.batch_size, closure=not a.no_closure, closure_threshold=a.closure_threshold)
    code = {'vertical': 0, 'horizontal': 1, 'rotate180': -1}.get(a.flip)
    names, parts, writer, buf = [], [], None, []
    t0 = time.time()

    def flush():
        nonlocal writer
        if not buf:
            return
        r = est.predict(buf)
        parts.append(r)
        if a.overlay:
            for i, im in enumerate(buf):
                if writer is None:
                    writer = cv2.VideoWriter(str(a.overlay), cv2.VideoWriter_fourcc(*'mp4v'), fps, (im.shape[1], im.shape[0]))
                    if not writer.isOpened():
                        raise OSError(f'cannot write {a.overlay}')
                writer.write(draw(im.copy(), r, i))
        buf.clear()
        print(f'\rframe {len(names)}/{total}  {len(names) / (time.time() - t0):.0f} frames/s', end='', file=sys.stderr, flush=True)

    for name, im in frames(a.input):
        names.append(name)
        buf.append(im if code is None else cv2.flip(im, code))
        if len(buf) >= 256:
            flush()
    flush()
    print(file=sys.stderr)
    if writer is not None:
        writer.release()
    if not names:
        print('no frames were read', file=sys.stderr)
        return 1
    r = {c: np.concatenate([p[c] for p in parts]) for c in COLUMNS}
    closed = None
    if a.closed_column:
        with open(a.closed_column[0], newline='', encoding='utf-8-sig') as f:
            closed = np.array([float(row[a.closed_column[1]]) != 0 for row in csv.DictReader(f)])
        if len(closed) != len(names):
            print(f'eye-state file has {len(closed)} rows, the input has {len(names)} frames', file=sys.stderr)
            return 1
    keep = usable(r['pupil_found'], fps, a.padding_ms, closed)
    with open(out, 'w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'time_s'] + (['file'] if a.input.is_dir() else []) + COLUMNS + ['usable'])
        for i, name in enumerate(names):
            v = [int(r[c][i]) if r[c].dtype == bool else ('' if not np.isfinite(r[c][i]) else f'{r[c][i]:.4f}') for c in COLUMNS]
            w.writerow([i, f'{i / fps:.6f}'] + ([name] if a.input.is_dir() else []) + v + [int(keep[i])])
    small = r['small_pupil_warning'].mean() * 100
    print(f'{out}: {len(names)} frames, pupil found in {r["pupil_found"].mean() * 100:.1f}%, usable {keep.mean() * 100:.1f}%')
    if small > 10:
        print(f'WARNING: in {small:.0f}% of frames the pupil is smaller than the training data covered; diameters of occluded frames may be too large. '
              'If the eye fills only part of the image, crop the video around the eye.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
