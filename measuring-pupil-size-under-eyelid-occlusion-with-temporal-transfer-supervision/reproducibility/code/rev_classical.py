"""C5: classical detectors with the miss penalty made explicit and the three components separated (coverage, error on detected
frames, closed-eye false positives), for TEST (IRE) and DK-Occ. From the saved results only. Writes revision_20261107/classical_split.json."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_common as C

def main():
    out = {'penalty': 'A missed detection is scored as centre (-1000, -1000) and diameter 2 px (rho = 0), i.e. a centre failure and a relative diameter error of about -95% to -97%; these misses enter "all frames" metrics. "Detected only" metrics exclude them.'}
    K = json.loads((C.OUT / 'test/classical_results.json').read_text(encoding='utf8'))
    out['ire_test'] = {}
    for det, r in K['runs'].items():
        out['ire_test'][det] = dict(scale=r['scale'], detection_rate=r['detection_rate'],
            all_frames={c: {k: r['metrics'][c]['macro'][k] for k in ['C5', 'absdiam', 'diam_bias']} for c in ['clean', 'touch', 'state5']},
            detected_only={c: {k: r['metrics_detected_only'][c]['macro'][k] for k in ['C5', 'absdiam', 'diam_bias']} for c in ['clean', 'touch', 'state5'] if c in r['metrics_detected_only']},
            closed_eye_false_positive_rate=r['detection_rate'].get('nopupil'))
    D = json.loads((C.OUT / 'dkocc/classical_results.json').read_text(encoding='utf8'))
    out['dkocc'] = {}
    for det, r in D['runs'].items():
        mt = r['metrics']; out['dkocc'][det] = dict(scale=r.get('scale'), detection_rate=r.get('detection_rate'),
            all_frames={c: {k: v['macro'].get(k) for k in ['C5', 'absdiam', 'bias', 'diam_bias'] if k in v['macro']} for c, v in mt.items() if isinstance(v, dict) and 'macro' in v},
            detected_only={c: {k: v['macro'].get(k) for k in ['C5', 'absdiam', 'bias', 'diam_bias'] if k in v['macro']} for c, v in r.get('metrics_detected_only', {}).items() if isinstance(v, dict) and 'macro' in v})
    C.jdump(out, C.REV / 'classical_split.json')
    for det, v in out['ire_test'].items():
        print('IRE', det, 'det', {c: round(x, 3) for c, x in v['detection_rate'].items()}, 'state5 all', {k: round(x, 1) for k, x in v['all_frames']['state5'].items()}, 'detected', {k: round(x, 1) for k, x in v['detected_only'].get('state5', {}).items()})
    for det, v in out['dkocc'].items(): print('DK', det, v['detection_rate'], v['all_frames'], v['detected_only'])

if __name__ == '__main__':
    main()
