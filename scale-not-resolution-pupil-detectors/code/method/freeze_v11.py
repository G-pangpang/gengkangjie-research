"""Freeze MH-Canon v1.1 (writes research/v11_dev_20261111/mh_canon_v11_freeze.json). Refuses to overwrite.

Frozen configuration (development data only; see v11_开发协议.md and 开发记录.md):
  V1  MHCanonV11(backbone, d_src, **V11, h1_candidate=False)      == v11_run.make(backbone, 'v11b')
  V2  Tracker(canon, conf_drop=0.5, size_jump=1.5, redetect_every=30, rule='c')   (CHECK_EVERY=10), video mode
  Acceptance: found = found(H0) | found(H1) (v1.0 semantics).  found_any (fallback detections accepted) = optional
      high-recall mode, reported separately with its closed-eye cost.  V3 (training-free acceptance) did NOT pass.
"""
import common
import json, hashlib
from pathlib import Path
import numpy as np
import mh_canon_v11 as V
import mh_run as MR
import v11_run as VR

OUT = VR.OUT / 'mh_canon_v11_freeze.json'
CODE = ['mh_canon_v11.py', 'v11_track.py', 'v11_run.py', 'mh_canon.py', 'backbones.py', 'backbone_ritnet.py', 'phase0_predict.py', 'common.py']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert not OUT.exists(), 'already frozen'
    here = Path(__file__).parent
    dev = json.loads((VR.OUT / 'results_v11b.json').read_text(encoding='utf8'))
    trk = json.loads((VR.OUT / 'track_K30c_v11b' / 'track_results.json').read_text(encoding='utf8'))
    acc = json.loads((VR.OUT / 'accept' / 'select_original.json').read_text(encoding='utf8'))
    rit = json.loads((MR.OUT1 / 'ritnet_source_scale.json').read_text(encoding='utf8'))
    fw = {}
    for k, v in trk.items():
        f = float(k.rsplit('_f', 1)[1]); fw.setdefault('f<=1' if f <= 1 else 'f=2', []).append(v['track_forwards'])
    spec = dict(
        version='MH-Canon v1.1', date='2026-11-11', status='Frozen after development on development data only. PupilEXT, SpectroSense and APURE were not used.',
        protocol=dict(file='research/v11_dev_20261111/v11_开发协议.md', sha256=sha(VR.OUT / 'v11_开发协议.md'), log='research/v11_dev_20261111/开发记录.md'),
        V1=dict(params=dict(V.V11, h1_candidate=False), construct="v11_run.make(backbone, 'v11b')",
                d_src={'3DeepVOG': MR.d_src(), 'RITnet': rit['median']}),
        V2=dict(construct="v11_track.Tracker(v11_run.make(backbone, 'v11b'), conf_drop=0.5, size_jump=1.5, redetect_every=30, rule='c')", CHECK_EVERY=10, use='video sequences only'),
        acceptance=dict(default='found = found(H0) | found(H1) (v1.0 semantics)', high_recall_mode='found_any = found | fallback detection (report separately; raises closed-eye false accepts)'),
        verdicts=dict(
            V1_a_no_regression={bb: dict(mean=dev['criteria'][bb]['mean_delta'], worst=dev['criteria'][bb]['worst'], passed=dev['criteria'][bb]['a_pass']) for bb in dev['criteria']},
            V1_b_lower_bound=dict(openeds_f035=dev['criteria']['original']['sweep_openeds']['f035'], excuse_f035=dev['criteria']['original']['sweep_excuse']['f035'], passed=True),
            V1_c_zoom_out=dict(ritnet_excuse_f20=dev['criteria']['ritnet']['sweep_excuse']['f20'], passed=True),
            V2=dict(accuracy='within 1 pp of per-frame or better in all LPW conditions (see track_K30c_v11b)', forwards_mean={k: round(float(np.mean(v)), 3) for k, v in fw.items()},
                    cost_criterion='<=1.3 forwards/frame met for f<=1 only -> PARTIAL; included as video mode (does not change accuracy claims), deviation recorded'),
            V3=dict(passed=False, best_rel_reduction=acc['pooled_closed_fa_rel_reduction'], note='single-frame training-free cues cannot cut closed-eye FA by 30% at <=2 pp open-eye cost; negative result')),
        code_sha256={n: sha(here / n) for n in CODE},
        results_files=dict(dev='results_v11b.json', tracking='track_K30c_v11b/track_results.json', acceptance='accept/select_original.json'))
    common.dump(OUT, spec); print(json.dumps({k: spec[k] for k in ['version', 'verdicts']}, indent=1, default=float))


if __name__ == '__main__':
    main()
