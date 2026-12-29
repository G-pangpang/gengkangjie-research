"""Decodability probe for APURE videos (no pixel content is analysed). Run with -I; paths as arguments.

  python -I apure_decode_probe.py <APURE root> <out.json> <video relpath> [<video relpath> ...]

Reads each video with OpenCV; after a failed read it keeps trying (up to MAXFAIL consecutive failures) so that FFmpeg can
resynchronise after a corrupted packet. For every successful read it records the decoder's own timestamp (CAP_PROP_POS_MSEC)
and frame position; the container frame index of a decoded frame is round(pts_ms * 60 / 1000) (constant 60 fps, stts check).
Output: per video, the decodable container-index ranges and whether pts-derived indices are consecutive with the read count.
"""
import sys, json
from pathlib import Path
import cv2

MAXFAIL = 3000


def probe(path):
    cap = cv2.VideoCapture(str(path)); n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok_idx = []; fails = 0; reads = 0; first_fail = None; pts_mismatch = 0
    while fails < MAXFAIL:
        ok = cap.grab()
        if ok: ok, _ = cap.retrieve()
        reads += 1
        if not ok:
            if first_fail is None: first_fail = len(ok_idx)
            fails += 1; continue
        fails = 0; ms = cap.get(cv2.CAP_PROP_POS_MSEC); idx = int(round(ms * 60 / 1000))
        if first_fail is None and idx != len(ok_idx): pts_mismatch += 1
        ok_idx.append(idx)
    cap.release()
    runs = []
    for i in ok_idx:
        if runs and i == runs[-1][1] + 1: runs[-1][1] = i
        else: runs.append([i, i])
    return dict(container=n_meta, decoded=len(ok_idx), first_failure_after=first_fail, pts_index_mismatch_before_failure=pts_mismatch,
                runs=runs[:50], n_runs=len(runs), unique=len(set(ok_idx)))


if __name__ == '__main__':
    root = Path(sys.argv[1]); out = {v: probe(root / v) for v in sys.argv[3:]}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding='utf8')
    for v, r in out.items(): print(v, {k: r[k] for k in ('container', 'decoded', 'first_failure_after', 'pts_index_mismatch_before_failure', 'n_runs', 'unique')}, 'runs', r['runs'][:8])
