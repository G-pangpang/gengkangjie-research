"""PupilEstimator: full-pupil size and centre, frame by frame, from near-infrared eye images."""
import math
from pathlib import Path
import cv2
import numpy as np
import torch

WEIGHTS = Path(__file__).resolve().parent / 'weights'
COLUMNS = ['diameter_px', 'center_x', 'center_y', 'major_px', 'minor_px', 'angle_deg', 'pupil_found', 'presence',
           'diameter_uncertainty_pct', 'center_uncertainty_px', 'small_pupil_warning']
# 5th percentile of the pupil radii in the training data (26 px in a 640 px wide image). Below it, diameters
# of occluded pupils were overestimated on two devices (paper, DK-Occ and SE-Occ results).
MIN_TRAINED_RADIUS = 26.0
# Presence below this value = closed eye. Fixed on validation subjects (paper, Supplementary Note S13).
PRESENCE_THRESHOLD = 0.95


class PupilEstimator:
    """model: 'ellseg' (EllSeg fine-tuned with TTS; size and centre) or 'unet' (U-Net trained with TTS; size and
    uncertainty; its centre can lie below the pupil centre on unfamiliar cameras).
    closure: True takes closed eyes from the presence output of the U-Net, with either model. False switches this off;
    EllSeg reports a pupil on most closed-eye frames, so pass your own eye-state signal to `usable` in that case."""

    def __init__(self, model='ellseg', device=None, weights=None, batch_size=None, closure=True, closure_threshold=PRESENCE_THRESHOLD):
        if model not in ('ellseg', 'unet'):
            raise ValueError("model must be 'ellseg' or 'unet'")
        self.model = model
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.batch_size = batch_size or (16 if model == 'ellseg' else 32)
        self.closure, self.closure_threshold = closure, closure_threshold
        self.net = self._load(model, weights)
        self.presence_net = self._load('unet') if model == 'ellseg' and closure else None

    def _load(self, model, weights=None):
        if model == 'ellseg':
            from .ellseg_net import EllSegSegmenter as Net
        else:
            from .unet import PupilUNet as Net
        path = Path(weights or WEIGHTS / f'{model}_tts.pt')
        if not path.exists():
            raise FileNotFoundError(f'{path} is missing: copy the weight file there (see README.md)')
        net = Net()
        net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        return net.eval().to(self.device)

    # ---------------------------------------------------------------- geometry
    @staticmethod
    def _prepare(im):
        """Grey, edge-replicated to 4:3, 320x240. Returns the image, the scale and the left/top padding."""
        im = np.asarray(im)
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.shape[2] == 3 else im[:, :, 0]
        if im.dtype != np.uint8:
            raise TypeError('images must be uint8')
        h, w = im.shape
        k = max(math.ceil(w / 4), math.ceil(h / 3))            # smallest 4k x 3k frame that contains the image
        px, py = 4 * k - w, 3 * k - h
        left, top = px // 2, py // 2
        if px or py:
            im = cv2.copyMakeBorder(im, top, py - top, left, px - left, cv2.BORDER_REPLICATE)
        inter = cv2.INTER_AREA if 4 * k >= 320 else cv2.INTER_LINEAR
        return cv2.resize(im, (320, 240), interpolation=inter), k / 80.0, left, top

    @staticmethod
    def _ellipses(logits):
        """Largest pupil component -> ellipse as (cx, cy, log radius, ex, ey) in 640x480 px; NaN if there is none."""
        seg = logits.argmax(1).cpu().numpy()
        out = np.full((len(seg), 5), np.nan)
        for i, s in enumerate(seg):
            n, lab, st, _ = cv2.connectedComponentsWithStats((s == 2).astype(np.uint8), connectivity=8)
            if n < 2:
                continue
            mask = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
            c = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
            if len(c) < 5:
                continue
            (x, y), (w, h), a = cv2.fitEllipse(c)
            t = math.radians(a)
            if w < h:
                w, h, t = h, w, t + math.pi / 2
            eps = 1 - h / max(w, 1e-6)
            out[i] = 2 * x + 0.5, 2 * y + 0.5, math.log(math.sqrt(max(w * h, 1e-6))), eps * math.cos(2 * t), eps * math.sin(2 * t)
        return out

    @torch.inference_mode()
    def _forward(self, batch):
        x = torch.from_numpy(batch.astype(np.float32) / 255)[:, None].to(self.device)
        # full precision (no autocast, no TF32), so that results do not depend on batch size or device
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=False):
            out = self.net(x)
            q = self.presence_net(x)[2].double().cpu().numpy() if self.presence_net is not None else None
        if self.model == 'ellseg':
            p = self._ellipses(out.float())
            nan = np.full(len(p), np.nan)
            return p, np.stack([nan, nan], 1), nan if q is None else q
        p, u, q = out
        return p.double().cpu().numpy(), u.double().cpu().numpy(), q.double().cpu().numpy()

    # ---------------------------------------------------------------- public
    def predict(self, images):
        """images: list or array of uint8 images (H x W grey or H x W x 3 BGR; upper eyelid at the top).
        Returns a dict of arrays, one value per image, in pixels of the input image (see COLUMNS)."""
        prep = [self._prepare(im) for im in images]
        if not prep:
            return {c: np.empty(0) for c in COLUMNS}
        x = np.stack([p[0] for p in prep])
        res = [self._forward(x[i:i + self.batch_size]) for i in range(0, len(x), self.batch_size)]
        P, U, q = (np.concatenate([r[k] for r in res]) for k in range(3))
        s = np.array([p[1] for p in prep])                       # input px per network-input px
        left, top = np.array([p[2] for p in prep]), np.array([p[3] for p in prep])
        eps = np.clip(np.hypot(P[:, 3], P[:, 4]), 0, 0.95)
        r = np.exp(P[:, 2]) / 2 * s
        found = np.isfinite(P).all(1)
        if self.closure:
            found &= ~(q < self.closure_threshold)
        width = np.array([np.asarray(p[0]).shape[1] for p in prep]) * s
        out = dict(diameter_px=2 * r,
                   center_x=((P[:, 0] - 0.5) / 2 + 0.5) * s - 0.5 - left, center_y=((P[:, 1] - 0.5) / 2 + 0.5) * s - 0.5 - top,
                   major_px=2 * r / np.sqrt(1 - eps), minor_px=2 * r * np.sqrt(1 - eps),
                   angle_deg=np.degrees(np.arctan2(P[:, 4], P[:, 3]) / 2) % 180, pupil_found=found, presence=q,
                   diameter_uncertainty_pct=100 * np.exp(U[:, 1]), center_uncertainty_px=np.exp(U[:, 0]) / 2 * s,
                   small_pupil_warning=r / width * 640 < MIN_TRAINED_RADIUS)
        out['small_pupil_warning'] &= found
        return out


def usable(pupil_found, fps, padding_ms=17.0, closed=None):
    """True for samples outside closures and their padding. A closure is a frame without a pupil, or `closed` if an
    eye-state signal is available. The padding is rounded to whole frames (at least one frame if padding_ms > 0)."""
    bad = ~np.asarray(pupil_found, bool)
    if closed is not None:
        bad |= np.asarray(closed, bool)
    k = 0 if padding_ms <= 0 else max(1, math.ceil(padding_ms * fps / 1000 - 0.05))
    out = ~bad
    for i in np.flatnonzero(bad):
        out[max(0, i - k):i + k + 1] = False
    return out
