"""APURE video decoder v3 (the only decoder allowed on APURE; identical logic to apure_extract_frames.py v3).

OpenCV VideoCapture grab()+retrieve(); after a failed read keep reading (up to MAXFAIL consecutive failures) so FFmpeg
resynchronises after a corrupted h264 packet. Container frame index = round(CAP_PROP_POS_MSEC * 60 / 1000).
Yields (index, grey uint8 image). A frame index is yielded at most once (first decode wins).
"""
from pathlib import Path
import cv2

MAXFAIL = 3000
FPS = 60.0


def frames(path, want=None, fps=None):
    """want: optional callable idx -> bool; frames not wanted are still decoded (sequential) but not converted/yielded.
    fps: frame rate for the pts -> index conversion; default = the container's rate (60.0 for every APURE video, so the
    indices are identical to the frozen extraction)."""
    cap = cv2.VideoCapture(str(path)); consec = 0; seen = set()
    rate = float(fps or cap.get(cv2.CAP_PROP_FPS) or FPS)
    try:
        while consec < MAXFAIL:
            ok = cap.grab()
            if ok: ok, fr = cap.retrieve()
            if not ok: consec += 1; continue
            consec = 0; idx = int(round(cap.get(cv2.CAP_PROP_POS_MSEC) * rate / 1000))
            if idx in seen: continue
            seen.add(idx)
            if want is not None and not want(idx): continue
            yield idx, (cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr)
    finally:
        cap.release()


def container_frames(path):
    cap = cv2.VideoCapture(str(path)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release(); return n
