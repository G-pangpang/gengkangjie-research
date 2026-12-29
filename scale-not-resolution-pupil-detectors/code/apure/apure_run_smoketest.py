"""Smoke test of apure_run.py on a DEVELOPMENT video (LPW subject 1, 1.avi; never APURE). Writes only to the given scratch dir.
  python apure_run_smoketest.py <scratch dir> [--arms ...]
Monkeypatches the data root, the output folder and the annotated-frame map; the PNG check compares against frames decoded
once beforehand, so a decoder/indexing inconsistency would still raise.
"""
import sys, json, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import apure_run as R
import apure_video as AV

LPW = Path(r'<workstation>\双目近红外\data\raw\LPW\1')


def main():
    out = Path(sys.argv[1]); arms = sys.argv[sys.argv.index('--arms') + 1:] if '--arms' in sys.argv else ['v10:original', 'v11:original', 'classic', 'track', 'purest']
    n_c = AV.container_frames(LPW / '1.avi'); ann = {10: 0, 501: 1, n_c - 1: 2}; cache = {}
    for i, im in AV.frames(LPW / '1.avi', lambda i: i in ann): cache[ann[i]] = im
    assert len(cache) == 3, cache.keys()
    R.ROOT_DATA = LPW; R.OUT = out; R.annotated_frames = lambda: {'1.avi': ann}; R.png = lambda item: cache[item]
    n_all = sum(1 for _ in AV.frames(LPW / '1.avi', lambda i: False)); print('decodable frames', n_all, 'container', AV.container_frames(LPW / '1.avi'))
    for arm in arms:
        t = time.time(); fn = R.video_job if arm in R.VIDEO_ARMS else R.static_job
        p = fn(arm, '1.avi'); z = np.load(p, allow_pickle=False)
        print(arm, 'n', len(z['idx']), 'checked', int(z['annotated_checked']), 'sec', round(time.time() - t, 1), 'keys', sorted(z.files)[:12])
        t = time.time(); fn(arm, '1.avi'); print('   resume skip took', round(time.time() - t, 2), 's')


if __name__ == '__main__':
    main()
