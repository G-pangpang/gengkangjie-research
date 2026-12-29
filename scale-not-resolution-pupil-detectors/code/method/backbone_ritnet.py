"""Second backbone for MH-Canon: author RITnet (OpenEDS-2019 trained), frozen.

Loading and preprocessing reuse the shared FrozenDetector (read-only runtime dependency):
gamma 0.8 LUT -> CLAHE(1.5, 8x8) -> /255 -> (x-.5)/.5; pupil class 3; largest connected
component of argmax==3, cv2.fitEllipse; confidence = mean pupil softmax probability inside
that component (the project's historical 'mean_pupil_probability' feature).
The network is fully convolutional; inputs only need sides divisible by 16.

legacy(): the project's historical rit640 mapping = isotropic fit into a 640x480 canvas with
zero padding (identical to the old mapping for 4:3 and square images).
d_src: same label-free rule as for 3DeepVOG, on the backbone's OWN source domain: median
predicted major axis on every 8th OpenEDS-2019 validation image at native resolution
(OpenEDS is in-domain for RITnet and is therefore NOT used as cross-device evidence for it).
"""
import common
import json, time, sys
import numpy as np, cv2, torch
import mh_canon as MH
import mh_run as MR


class RITnet:
    view_size = (640, 480)

    def __init__(self):
        from deep_pupil_probe import FrozenDetector
        self.fd = FrozenDetector('ritnet'); self.net = self.fd.net
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True

    @torch.inference_mode()
    def infer(self, img):
        H, W = img.shape; assert H % 16 == 0 and W % 16 == 0, img.shape
        x = self.fd.clahe.apply(cv2.LUT(img, self.fd.gamma)).astype(np.float32) / 255
        x = torch.from_numpy((x - .5) / .5)[None, None].to('cuda')
        logits = self.net(x); p = logits.softmax(1)[0, 3].cpu().numpy(); seg = logits.argmax(1)[0].to(torch.uint8).cpu().numpy()
        binary = (seg == 3).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(binary, 8)
        none = (False, False, 0., np.full(4, np.nan))
        if n < 2: return none
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); mask = (lab == k).astype(np.uint8)
        conf = float(p[mask > 0].mean())
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea)
        if len(c) < 5: return (False, False, conf, np.full(4, np.nan))
        (cx, cy), (a, b), _ = cv2.fitEllipse(c)
        ok = np.isfinite([cx, cy, a, b]).all() and 0 <= cx < W and 0 <= cy < H and 2 < min(a, b) <= max(a, b) < max(W, H)
        return (bool(ok), bool(ok), conf, np.array([cx, cy, a, b], np.float64) if ok else np.full(4, np.nan))

    def run(self, view):
        return self.infer(view)

    def legacy(self, im):
        H, W = im.shape; VW, VH = self.view_size; s = min(VW / W, VH / H)
        w, h = max(1, round(W * s)), max(1, round(H * s)); x0, y0 = (VW - w) // 2, (VH - h) // 2
        canvas = np.zeros((VH, VW), np.uint8)
        canvas[y0:y0 + h, x0:x0 + w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
        f, p, c, e = self.infer(canvas)
        if p:
            e = e.copy(); e[0] = (e[0] - x0 + .5) * W / w - .5; e[1] = (e[1] - y0 + .5) * H / h - .5; e[2:4] = e[2:4] * np.sqrt(W / w * H / h)
        return f, p, c, e


def source_scale(b=None):
    f = MR.OUT1 / 'ritnet_source_scale.json'
    if f.exists(): return json.loads(f.read_text(encoding='utf8'))
    import phase0_predict as PP
    b = b or RITnet(); majors = []
    for i, im in enumerate(PP.frames('openeds')):
        if i % 8: continue
        fnd, p, c, e = b.infer(im)
        if fnd: majors.append(float(max(e[2:4])))
    out = dict(rule='median predicted pupil major axis (native px) of author RITnet on every 8th OpenEDS-2019 validation image at native resolution 400x640; label-free; RITnet source domain',
               n=len(majors), median=float(np.median(majors)), q25=float(np.percentile(majors, 25)), q75=float(np.percentile(majors, 75)))
    common.dump(f, out); return out
