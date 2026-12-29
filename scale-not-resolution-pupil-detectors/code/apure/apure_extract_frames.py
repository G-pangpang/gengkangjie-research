"""Extract the frozen APURE annotation frames (no detector, no image statistics). Run with -I; paths as arguments.

  python -I apure_extract_frames.py <APURE extracted root> <annotation_set_core.json> <frames out dir>

Decoder (v3, 2026-11-11; also the decoder every detector must use on APURE, see apure_video.py logic copied here):
  OpenCV VideoCapture, grab()+retrieve(); after a failed read keep reading (up to MAXFAIL consecutive failures) so FFmpeg
  resynchronises after a corrupted packet (4 of 80 videos contain corrupted h264 packets, CRC of the archive is fine).
  Container frame index of a decoded frame = round(CAP_PROP_POS_MSEC * 60 / 1000) (constant 60 fps per the stts table).
  The log records, per video, decoded / failed reads and whether the pts index equals the running read count before the
  first failure (it must, for the two indexings to agree on undamaged videos).
Each needed frame is converted BGR -> grey and written losslessly as <item:04d>.png (cv2.imencode + Path.write_bytes; cv2.imwrite
cannot handle the non-ASCII project path). Resumable per video via <out>/extract_log.jsonl. Nothing about pixel content is
computed or printed.
"""
import sys, json, hashlib, time
from pathlib import Path
import cv2

MAXFAIL = 3000


def main(root, aset_path, out):
    root = Path(root); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    aset = json.loads(Path(aset_path).read_text(encoding='utf8'))
    by_video = {}
    for it in aset['items']: by_video.setdefault(it['video'], []).append(it)
    log = out / 'extract_log.jsonl'
    done = {json.loads(l)['video'] for l in log.read_text(encoding='utf8').splitlines() if l.strip()} if log.exists() else set()
    t0 = time.time()
    for v, its in sorted(by_video.items()):
        if v in done: continue
        want = {}
        for it in its: want.setdefault(it['frame'], []).append(it['item'])
        cap = cv2.VideoCapture(str(root / v)); n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        written = {}; n_ok = 0; n_fail = 0; consec = 0; first_fail = None; mismatch = 0; seen = set(); dup = 0
        while consec < MAXFAIL:
            ok = cap.grab()
            if ok: ok, fr = cap.retrieve()
            if not ok:
                n_fail += 1; consec += 1
                if first_fail is None: first_fail = n_ok
                continue
            consec = 0; idx = int(round(cap.get(cv2.CAP_PROP_POS_MSEC) * 60 / 1000))
            if first_fail is None and idx != n_ok: mismatch += 1
            if idx in seen: dup += 1
            seen.add(idx); n_ok += 1
            if idx in want and idx not in {w['frame'] for w in written.values()}:
                g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
                ok_enc, buf = cv2.imencode('.png', g, [cv2.IMWRITE_PNG_COMPRESSION, 3]); assert ok_enc
                for k in want[idx]:
                    p = out / f'{k:04d}.png'; p.write_bytes(buf.tobytes())
                    written[k] = dict(frame=idx, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), shape=list(g.shape), after_first_failure=first_fail is not None)
        cap.release()
        n_fail -= consec                     # the final run of failures is end of stream, not corruption
        if n_fail == 0: first_fail = None
        missing = [k for f, ks in want.items() for k in ks if k not in written]
        rec = dict(video=v, container=n_meta, decoded=n_ok, unique_indices=len(seen), duplicate_indices=dup, failed_reads=n_fail, first_failure_after=first_fail,
                   pts_index_mismatch_before_failure=mismatch, written=written, missing=missing, decoder='v3 pts-indexed with resync',
                   utc=time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()))
        with log.open('a', encoding='utf8') as fh: fh.write(json.dumps(rec) + '\n')
        print(f'{v}: decoded {n_ok} (unique {len(seen)}) / container {n_meta}, failed reads {n_fail}, mismatch {mismatch}, wrote {len(written)}, missing {len(missing)}  ({time.time() - t0:.0f}s)', flush=True)
    print('EXTRACT_DONE', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:4])
