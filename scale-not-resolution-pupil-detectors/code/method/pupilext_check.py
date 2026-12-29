"""Label-free, detector-free data checks for the PupilEXT external set (run before the protocol is frozen):
file hashes, synchronisation, and which zip camera is the calibration's primary camera.
The camera assignment is decided from SIFT skin-texture correspondences only (no pupil detector, no labels)."""
import common
import json, time
import numpy as np, cv2
import pupilext_data as X


def mapping(idx=(150, 500, 900, 1300, 1700, 2100)):
    c = X.calibration(); sift = cv2.SIFT_create(4000); out = []
    for i in idx:
        a = X.image('cam0', i); b = X.image('cam1', i)
        s = .5; a2 = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); b2 = cv2.resize(b, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ka, da = sift.detectAndCompute(a2, None); kb, db = sift.detectAndCompute(b2, None)
        if da is None or db is None or len(ka) < 20 or len(kb) < 20: out.append(dict(frame=i, matches=0)); continue
        m = cv2.BFMatcher().knnMatch(da, db, k=2); good = [p[0] for p in m if len(p) == 2 and p[0].distance < .7 * p[1].distance]
        if len(good) < 20: out.append(dict(frame=i, matches=len(good))); continue
        pa = (np.array([ka[g.queryIdx].pt for g in good]) + .5) / s - .5; pb = (np.array([kb[g.trainIdx].pt for g in good]) + .5) / s - .5
        Fr, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 3.0, .999); inl = inl.ravel().astype(bool)
        A = X.sampson(X.undistort(pa[inl], c['K1'], c['D1']), X.undistort(pb[inl], c['K2'], c['D2']), c['F'])   # cam0 = primary
        B = X.sampson(X.undistort(pb[inl], c['K1'], c['D1']), X.undistort(pa[inl], c['K2'], c['D2']), c['F'])   # cam1 = primary
        out.append(dict(frame=i, matches=len(good), ransac_inliers=int(inl.sum()), median_sampson_cam0_primary=float(np.median(A)), median_sampson_cam1_primary=float(np.median(B))))
    ok = [r for r in out if 'median_sampson_cam0_primary' in r]
    a = np.median([r['median_sampson_cam0_primary'] for r in ok]); b = np.median([r['median_sampson_cam1_primary'] for r in ok])
    return dict(per_frame=out, cam0_primary_median=float(a), cam1_primary_median=float(b), decision='cam0' if a < b else 'cam1',
                margin=float(max(a, b) / max(min(a, b), 1e-9)), calibration_stereo_rmse=c['stereo_rmse'], calibration_epipolar_mae=c['epipolar_mae'])


def intensity_profile(step=1):
    """Mean grey level per frame (label-free) -- documents dark (lights-off) periods."""
    return {cam: [float(im[::8, ::8].mean()) for i, t, im in X.frames(cam)] for cam in X.CAMS}


if __name__ == '__main__':
    t0 = time.time(); X.OUTX.mkdir(parents=True, exist_ok=True)
    ts = X.timestamps(); dt = np.diff(ts)
    res = dict(date='2026-11-05', frames_per_camera=len(ts), synchronised_by_filename=True, first_ms=int(ts[0]), last_ms=int(ts[-1]),
               frame_interval_ms=dict(median=float(np.median(dt)), min=int(dt.min()), max=int(dt.max()), gaps_over_50ms=int((dt > 50).sum())),
               zip_sha256={k: X.sha256(v) for k, v in list(X.ZIPS.items()) + [('calib', X.CALIB_ZIP)]})
    res['camera_mapping'] = mapping()
    prof = intensity_profile(); res['mean_grey'] = {c: dict(min=min(v), median=float(np.median(v)), max=max(v), frames_below_20=int(sum(x < 20 for x in v))) for c, v in prof.items()}
    np.save(X.OUTX / 'mean_grey.npy', np.array([prof['cam0'], prof['cam1']]))
    res['seconds'] = time.time() - t0
    common.dump(X.OUTX / 'data_check.json', res); print(json.dumps(res, indent=1))
