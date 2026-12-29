"""Detector-free inventory of the extracted APURE archive (external validation 2, before any protocol freeze).

  python -I apure_inventory.py <extracted_dir> <out_json>

Lists every file with size; for videos also container metadata read through OpenCV (fourcc, width, height, fps,
frame count, duration). No frame content is analysed, no detector is run, and no tabular data (e.g. Pupil Labs
diameters, which are algorithm outputs) is opened: only names and sizes are recorded for non-video files.
Self-contained (no project imports) so it runs with -I on untrusted data.
"""
import json, sys
from pathlib import Path
import cv2

VIDEO = {'.mp4', '.avi', '.mkv', '.mov', '.mjpeg', '.h264', '.webm'}


def main(root, out):
    root = Path(root); rows = []
    for p in sorted(root.rglob('*')):
        if not p.is_file(): continue
        r = dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, ext=p.suffix.lower())
        if r['ext'] in VIDEO:
            cap = cv2.VideoCapture(str(p))
            if cap.isOpened():
                fcc = int(cap.get(cv2.CAP_PROP_FOURCC)); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                r.update(fourcc=''.join(chr((fcc >> 8 * k) & 0xFF) for k in range(4)), width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), fps=round(fps, 3), frames=n, seconds=round(n / fps, 2) if fps else None)
            else: r['open_error'] = True
            cap.release()
        rows.append(r)
    vids = [r for r in rows if r['ext'] in VIDEO]
    by_ext = {}
    for r in rows: by_ext.setdefault(r['ext'], [0, 0]); by_ext[r['ext']][0] += 1; by_ext[r['ext']][1] += r['bytes']
    summ = dict(root=str(root), n_files=len(rows), by_ext={k: dict(n=v[0], bytes=v[1]) for k, v in sorted(by_ext.items())},
                video_sizes=sorted({(r.get('width'), r.get('height'), r.get('fps')) for r in vids if 'width' in r}, key=str),
                video_frames_total=sum(r.get('frames', 0) for r in vids), video_seconds_total=round(sum(r.get('seconds') or 0 for r in vids), 1),
                files=rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(summ, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps({k: v for k, v in summ.items() if k != 'files'}, indent=1, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
