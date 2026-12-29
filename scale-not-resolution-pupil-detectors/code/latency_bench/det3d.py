"""3DeepVOG detector for the latency bundle.

Same code path as research/uda_e0_final_20261101 e0_final_backbone.Detector (pinned author source executed via AST,
vendored MONAI 1.5.1, author weights, frozen post-processing and ellipse fitting, batch 1, deterministic settings),
with two changes needed for benchmarking only: the device is a parameter (cuda or cpu) and the heavy unrelated
imports of the original module are not loaded. The DeepVOG adapter is identical to backbones.DeepVOG.
"""
import sys, ast, hashlib
from pathlib import Path
import numpy as np, cv2, torch

HERE = Path(__file__).resolve().parent
OFF = HERE / 'third_party' / '3DeepVOG'
COMMIT = 'ef9581bb212070a85a688682c44c9dd4a6bd04ea'


def source_code(path, keep=None, skip=()):
    p = OFF / path; tree = ast.parse(p.read_text(encoding='utf8'))
    if keep is not None: tree.body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in keep]
    else: tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.level) and not (isinstance(n, ast.Import) and any(a.name in skip for a in n.names))]
    return compile(tree, str(p), 'exec')


class Detector:
    def __init__(self, device='cuda', threads=4):
        sys.path.insert(0, str(HERE / 'vendor')); import monai
        cv2.setNumThreads(1); torch.set_num_threads(threads)
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False; torch.use_deterministic_algorithms(True)
        self.device = device
        ns = dict(torch=torch, monai=monai)
        exec(source_code('threedeepvog/models/segmentation_model.py', {'SegResNet_3in3out_model'}), ns)
        net = ns['SegResNet_3in3out_model'](); wp = OFF / 'threedeepvog/models/SegResNet_weights.pth'
        net.load_state_dict(torch.load(wp, map_location='cpu', weights_only=True), strict=True)
        ns['__file__'] = str(OFF / 'threedeepvog/models/deepvog3d_model.py')
        exec(source_code('threedeepvog/models/deepvog3d_model.py'), ns)
        self.wrapper = ns['Model_3DeepVOG'](device=device, model=None, ff_model_weights=str(wp), video_width=640, video_height=480)
        self.wrappers = {(480, 640): self.wrapper}; self.wrapper_class = ns['Model_3DeepVOG']; self.wp = wp
        ns2 = {}; exec(source_code('threedeepvog/module/PostProcessing.py', skip=('kornia',)), ns2)
        ns3 = {}; exec(source_code('threedeepvog/module/EllipseFitting.py'), ns3)
        args = dict(device=torch.device(device), threshold_pupil=.5, threshold_iris=.5, threshold_sclera=.5, th_under_exposure=.1, th_over_exposure=.9,
                    connected_components=True, is_parallel=False, blink_threshold=.735)
        self.post = ns2['PostProcessing']({}, args, use_queue=False)
        self.ellipse = ns3['EllipseFitting']({}, args, use_queue=False)
        self.info = dict(commit=COMMIT, weight_sha256=hashlib.sha256(wp.read_bytes()).hexdigest(), parameters=sum(p.numel() for p in net.parameters()),
                         monai=monai.__version__, torch=torch.__version__, device=device, torch_threads=threads, batch=1)

    def detect(self, im):
        shape = im.shape
        if shape not in self.wrappers: self.wrappers[shape] = self.wrapper_class(device=self.device, model=None, ff_model_weights=str(self.wp), video_width=shape[1], video_height=shape[0])
        with torch.inference_mode():
            inp = torch.tensor(im[None], device=self.device, dtype=torch.float32) / 255
            seg = self.wrappers[shape].predict(inp)
            batch = self.post.post_processing(dict(imgs=inp, segs=seg, idxs=np.array([0])))
            el, gb, tb = self.ellipse.ellipse_fitting(batch)
            row = {k: v.detach().cpu().numpy()[0].item() for k, v in el.items()}
        e = np.array([row['pupil_center_x'], row['pupil_center_y'], 2 * row['pupil_w'], 2 * row['pupil_h'], np.degrees(row['pupil_radian'])])
        pupilvalid = np.isfinite(e).all() and min(e[2:4]) > 0
        return dict(ellipse=e, confidence=row['pupil_confidence'], found=bool(row['is_valid']) and pupilvalid, pupilvalid=pupilvalid, blink=bool(row['blink']))


class DeepVOG:
    """Identical to backbones.DeepVOG: found = is_valid & pupilvalid."""
    view_size = (320, 240)

    def __init__(self, det):
        self.de = det

    def _r(self, x):
        r = self.de.detect(x)
        return bool(r['found']), bool(r['pupilvalid']), float(r['confidence']), np.asarray(r['ellipse'], np.float64)[:4]

    def run(self, view):
        return self._r(view)

    def legacy(self, im):
        return self._r(im)
