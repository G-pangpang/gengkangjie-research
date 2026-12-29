"""Backbone adapters for MH-Canon (see mh_canon.py for the interface)."""
import common
import numpy as np
import phase0_predict as PP


class DeepVOG:
    """3DeepVOG SegResNet with the frozen detect() post-processing; found = is_valid & pupilvalid."""
    view_size = (320, 240)

    def __init__(self, model):
        self.name = model; self.de = PP.A.load(PP.model_path(model))

    def _r(self, x):
        r = self.de.detect(x)
        return bool(r['found']), bool(r['pupilvalid']), float(r['confidence']), np.asarray(r['ellipse'], np.float64)[:4]

    def run(self, view):
        return self._r(view)

    def legacy(self, im):
        return self._r(im)
