"""PupilEXT stereo demo recording (Zandi et al. 2021): external test data for the v2 line.

Downloaded 2026-11-01, never scored by any method of this project before 2026-11-05 (evidence_ledger
alternative_data: images + calibration, no manual GT). Read-only access to the original zips.
Two Basler acA2040-120um cameras, 2048x1536 8-bit, ~30 fps, one participant, synchronised file names (ms).
"""
import common
import zipfile, hashlib, json
from pathlib import Path
import numpy as np, cv2

DATA = common.ROOT / 'data' / 'PupilEXT'
ZIPS = {'cam0': DATA / 'Stereo_camera_recording_Part_2_CAM0.zip', 'cam1': DATA / 'Stereo_camera_recording_Part_3_CAM1.zip'}
CALIB_ZIP = DATA / 'Stereo_camera_recording_Part_1.zip'
CALIB_NAME = 'Stereo_camera_recording_Part_1/Calibration_Files/BasleracA2040-120um(23132421)_BasleracA2040-120um(23119712)_stereo_calibration_0_3_11x8.xml'
OUTX = common.ROOT / 'research' / 'v2_external_20261105' / 'pupilext'
CAMS = ['cam0', 'cam1']


def entries(cam):
    with zipfile.ZipFile(ZIPS[cam]) as z:
        e = [n for n in z.namelist() if n.lower().endswith('.bmp')]
    e.sort(key=lambda n: int(Path(n).stem)); return e


def timestamps():
    t = {c: [int(Path(n).stem) for n in entries(c)] for c in CAMS}
    assert t['cam0'] == t['cam1'], 'cameras not synchronised by file name'
    return np.array(t['cam0'], np.int64)


def decode(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)


def frames(cam, only=None):
    """Yield (index, timestamp, uint8 image) in timestamp order; `only` = optional set of indices."""
    names = entries(cam)
    with zipfile.ZipFile(ZIPS[cam]) as z:
        for i, n in enumerate(names):
            if only is not None and i not in only: continue
            yield i, int(Path(n).stem), decode(z.read(n))


def image(cam, i):
    n = entries(cam)[i]
    with zipfile.ZipFile(ZIPS[cam]) as z: return decode(z.read(n))


def calibration():
    with zipfile.ZipFile(CALIB_ZIP) as z: s = z.read(CALIB_NAME).decode('utf8')
    fs = cv2.FileStorage(s, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    g = lambda k: fs.getNode(k).mat()
    c = dict(K1=g('cameraMatrix'), D1=g('distCoeffs'), K2=g('cameraMatrixSecondary'), D2=g('distCoeffsSecondary'), R=g('rotationMatrix'), T=g('translationMatrix'),
             E=g('essentialMatrix'), F=g('fundamentalMatrix'), stereo_rmse=fs.getNode('stereoRMSE').real(), epipolar_mae=fs.getNode('avgEpipolarMAE').real())
    fs.release(); return c


def sha256(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''): h.update(b)
    return h.hexdigest()


def undistort(pts, K, D):
    """Pixel points (N,2) -> ideal pinhole pixel coordinates in the same camera matrix."""
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(p, K, D, P=K).reshape(-1, 2)


def sampson(x1, x2, F):
    """Sampson distance (px) of correspondences x1 (primary camera) <-> x2 (secondary), x2^T F x1 = 0."""
    a = np.c_[x1, np.ones(len(x1))]; b = np.c_[x2, np.ones(len(x2))]
    Fx1 = a @ F.T; Ftx2 = b @ F; num = np.sum(b * Fx1, 1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return np.sqrt(num / den)
