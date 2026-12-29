"""Pre-registration of the PupilEXT external validation (written BEFORE any pupil detector is run on this data).

Creates, once, and asserts unchanged afterwards:
  protocol.json          arms, annotation rules, metrics, hypotheses, statistics, disclosures
  annotation_set.json    150 time bins x 2 cameras = 300 images, presentation order, 50-image repeat subset
  F_self.npy / stereo_geometry.json   detector-free fundamental matrix from skin SIFT matches (label-free)
  ANNOTATION_GUIDE.md    instructions for the human annotator
"""
import common
import json, hashlib
from pathlib import Path
import numpy as np, cv2
import pupilext_data as X

SEED = 20261105
N_BINS = 150
N_REPEAT = 50
TAU = [5, 10, 20]


def H(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stereo_geometry():
    """Pooled RANSAC F on SIFT skin correspondences (raw pixels, cam0 -> cam1), fit frames 100,200,...; held-out 150,250,..."""
    grey = np.load(X.OUTX / 'mean_grey.npy'); bright = (grey >= 50).all(0)
    fit = [i for i in range(100, len(bright), 100) if bright[i]]; held = [i for i in range(150, len(bright), 100) if bright[i]]
    sift = cv2.SIFT_create(6000); bf = cv2.BFMatcher()

    def match(i):
        a = X.image('cam0', i); b = X.image('cam1', i); ka, da = sift.detectAndCompute(a, None); kb, db = sift.detectAndCompute(b, None)
        g = [p[0] for p in bf.knnMatch(da, db, k=2) if len(p) == 2 and p[0].distance < .7 * p[1].distance]
        return np.array([ka[m.queryIdx].pt for m in g]), np.array([kb[m.trainIdx].pt for m in g])
    pa, pb = zip(*[match(i) for i in fit]); pa = np.vstack(pa); pb = np.vstack(pb)
    F, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, 2.0, .9999, 20000)
    ha, hb = zip(*[match(i) for i in held]); d = X.sampson(np.vstack(ha), np.vstack(hb), F)
    c = X.calibration(); dc = X.sampson(X.undistort(np.vstack(ha), c['K1'], c['D1']), X.undistort(np.vstack(hb), c['K2'], c['D2']), c['F'])
    info = dict(method='SIFT (6000 features, ratio 0.7) on full-resolution cam0/cam1 frames, pooled RANSAC fundamental matrix (2 px, 0.9999, 20000 it); no pupil detector, no labels',
                fit_frames=fit, heldout_frames=held, fit_matches=int(len(pa)), fit_inliers=int(inl.sum()),
                heldout_matches=int(len(d)), heldout_median_sampson_px=float(np.median(d)), heldout_frac_le_2px=float((d <= 2).mean()),
                calibration_F_heldout_median_sampson_px=float(np.median(dc)),
                note='The shipped stereo calibration shows a ~4.7 px systematic epipolar offset on this recording (rig likely moved after calibration); F_self is primary, calibration F secondary.')
    assert info['heldout_median_sampson_px'] <= 1.5, info
    return F, info


def annotation_set():
    rng = np.random.default_rng(SEED); n = len(X.timestamps()); edges = np.linspace(0, n, N_BINS + 1).round().astype(int)
    frames = [int(rng.integers(edges[b], edges[b + 1])) for b in range(N_BINS)]
    items = [dict(frame=f, bin=b, cam=c) for b, f in enumerate(frames) for c in X.CAMS]
    order = rng.permutation(len(items)); repeat = sorted(rng.choice(len(items), N_REPEAT, replace=False).tolist())
    rep_order = rng.permutation(repeat).tolist()
    ts = X.timestamps()
    for k, it in enumerate(items): it['item'] = k; it['timestamp_ms'] = int(ts[it['frame']])
    return dict(seed=SEED, bins=N_BINS, items=items, pass1_order=order.tolist(), repeat_items=repeat, pass2_order=rep_order)


GUIDE = """# PupilEXT 瞳孔盲标注说明（v1，2026-11-05）

工具：`pupilext_annotate.py`。界面只显示原图，不显示任何算法输出。请不要在标注期间查看任何预测文件。

每张图先判断状态：
- **可见（visible）**：瞳孔边界至少一部分可见，能确定瞳孔中心。
- **无瞳孔（none）**：闭眼、画面全黑，或瞳孔完全不可见。
- **无法判断（unusable）**：图像有问题，或者你拿不准。

对"可见"的图：
1. 先在总览图上点一下瞳孔的大致位置，进入放大视图（瞳孔太大时按 W 切换成更宽的视野）。
2. 沿"瞳孔-虹膜"交界点 **至少 6 个点**，尽量绕一圈均匀分布。
   - 被眼睑或睫毛挡住的部分不要猜，只点看得见的边界，并按 O 标记"部分遮挡"。
   - 角膜反光点落在边界上时，点在反光两侧的真实边界上。
3. 按 Enter 拟合椭圆，检查叠加的轮廓：满意就再按 Enter 确认，不满意按 R 重点。

键位：
- 总览界面：左键 = 点大致位置；N = 无瞳孔；U = 无法判断；Q = 保存并退出（可以随时中断，下次接着标）。
- 放大界面：左键 = 加点；Z = 撤销上一个点；W = 切换视野；O = 切换遮挡标记；Enter = 拟合/确认；R = 重来；Esc = 回到总览。

第 2 轮（重复标注 50 张）：请在第 1 轮全部完成至少 12 小时后进行。如果有第二位标注者，优先由第二位来标。
"""


def build():
    out = X.OUTX; out.mkdir(parents=True, exist_ok=True)
    proto = out / 'protocol.json'
    F, geo = (np.load(out / 'F_self.npy'), json.loads((out / 'stereo_geometry.json').read_text(encoding='utf8'))) if (out / 'F_self.npy').exists() else stereo_geometry()
    aset = annotation_set()
    spec = dict(
        date='2026-11-05', stage='external validation 1 (first untouched device for the v2 line)',
        data=dict(source='PupilEXT stereo demo recording (Zandi et al. 2021, Front. Neurosci.); two Basler acA2040-120um, 2048x1536, ~30 fps, 2236 synchronised pairs, one participant, one session',
                  zip_sha256=json.loads((out / 'data_check.json').read_text(encoding='utf8'))['zip_sha256'], camera_mapping='cam0 = calibration primary (detector-free SIFT check, data_check.json)',
                  status='never scored by any method of this project before this protocol'),
        disclosures=['Feasibility look (downscaled, no detector): cam0 frames 100, 600, 1000, 1600, 2100 and cam1 frame 1000. Visual estimate: pupil ~64-107 px native, i.e. ~0.23-0.38x the source view scale after letterbox.',
                     'SIFT correspondences on skin texture (no pupil information) for camera mapping and F_self.',
                     'Mean grey per frame computed (label-free); ~175 frames per camera are dark (lights-off periods).'],
        arms=dict(primary='MH-Canon v1.0 frozen (mh_canon_freeze.json), 3DeepVOG original weights; methods H0, H1, MH, MH_pupil, MH_centre_H0flag',
                  secondary=['same methods with replay_s0/s1/s2 (mean of 3)', 'RITnet author weights: H0 and MH', 'PuRe any/t066 (primary classical baseline)', 'PuRe-wide any/t066', 'ElSe any', 'ExCuSe any',
                             'PuReST any/t066: each camera run as one sequence in time order (contiguous 30 fps video), reset at start'],
                  not_included='No v1.1 variant (none is developed). v1.1 must be validated on a different untouched set.'),
        input='each full native 2048x1536 frame, single image (PuReST: sequence), no ROI, no per-device tuning; all frames of both cameras are predicted',
        annotation=dict(set='150 equal index bins over 2236 frames, one random frame per bin (seed 20261105), both cameras -> 300 images, shuffled order; 50-image repeat subset re-annotated in pass 2 (>=12 h later or by a second annotator)',
                        rules='ANNOTATION_GUIDE.md; states visible / none / unusable; >=6 boundary clicks; ellipse = cv2.fitEllipse; pixel-centre convention; annotator blind to all method outputs',
                        reference='annotated ellipse centre c and major axis D (native px)'),
        metrics=dict(primary='M1 rel10: accepted and |c_hat - c| <= 0.1*D, over pass-1 visible images (both cameras pooled; misses count as failures)',
                     secondary=['native C5 / C10 / C20 px', 'detection rate on visible', 'false accepts on none images', 'median error of accepted visible', 'per-camera results',
                                'stereo (all 2236 pairs, F_self): SC(tau) = both accepted and Sampson distance <= tau, tau in {5,10,20} px (10 primary); IA(tau) = both accepted and > tau; ONE = exactly one camera accepted',
                                'proxy validity on annotated pairs with both views visible: precision = P(both rel10-correct | SC(10)), recall = P(SC(10) | both rel10-correct)',
                                'annotation repeatability: centre difference and relative diameter difference on the repeat subset']),
        acceptance='each arm uses its own flag as in Phase 1 (MH found = H0|H1; MH_pupil; MH_centre_H0flag; classical any/t066 as in pure_protocol.json). Coordinates: PuRe/ElSe/ExCuSe half-pixel convention fix c + 0.5/s - 0.5 primary, raw secondary; PuReST raw only (its per-frame tracking scale is not exposed).',
        statistics='paired moving-block bootstrap over the 150 bins (block 10 bins, 5000 reps, seed 20261105) for annotated metrics; stereo metrics: moving-block bootstrap over frames (block 150 frames, 5000 reps)',
        hypotheses={'X1': 'M1: MH(original) - H0(original) >= 10 pp and 95% CI lower bound > 0',
                    'X2': 'M1: MH(original) >= PuRe any and >= PuRe t066 (point estimates)',
                    'X2b': 'M1: MH(original) >= PuReST any and >= PuReST t066 (point estimates)',
                    'X3': 'SC(10): MH(original) - H0(original) > 0 with 95% CI lower bound > 0',
                    'X4': 'Stereo proxy validity: precision(SC(10) -> both rel10-correct) >= 0.90 for MH(original)',
                    'X5': 'Mechanism prediction: PuRe default minimum pupil size (~124 native px here) exceeds the pupil, so PuRe-wide any M1 > PuRe any M1'},
        limitations='one participant, one session, one rig, temporally correlated frames: a device-level case study, not a population estimate. Same author (research team) designs and scores; annotator is human and blind.',
        stereo_geometry=geo, annotation_set_sha256=hashlib.sha256(json.dumps(aset, sort_keys=True).encode()).hexdigest())
    if proto.exists():
        assert json.loads(proto.read_text(encoding='utf8')) == json.loads(json.dumps(spec)), 'PupilEXT protocol changed'
        assert json.loads((out / 'annotation_set.json').read_text(encoding='utf8')) == aset
    else:
        np.save(out / 'F_self.npy', F); common.dump(out / 'stereo_geometry.json', geo); common.dump(out / 'annotation_set.json', aset)
        (out / 'ANNOTATION_GUIDE.md').write_text(GUIDE, encoding='utf8'); common.dump(proto, spec)
        here = Path(__file__).parent
        common.dump(out / 'protocol_time_code_sha256.json', {n: H(here / n) for n in ['pupilext_protocol.py', 'pupilext_data.py', 'pupilext_check.py', 'mh_canon.py', 'backbones.py', 'backbone_ritnet.py', 'pure_baseline.py']})
    return spec


if __name__ == '__main__':
    s = build(); print(json.dumps(s['stereo_geometry'], indent=1)); print('items', len(json.loads((X.OUTX / 'annotation_set.json').read_text(encoding='utf8'))['items']))
