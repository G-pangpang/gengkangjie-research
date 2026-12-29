"""Re-run the released EllSeg weights on the TEST frames (deterministic inference of a frozen model; the one-shot TEST
evaluation stored only aggregates) and check that the aggregates reproduce test/test_results.json exactly."""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2, rev_common as C

def main():
    ds = C.dataset('test'); idx = np.load(M.OUT / 'test/tts_s0_pred.npz')['idx']
    net = M2.EllSegNet().cuda(); pr = M2.predict2(net, ds, idx, 'ellseg')
    out = C.REV / 'preds'; out.mkdir(exist_ok=True); np.savez_compressed(out / 'ellseg_zs_test.npz', idx=idx, **pr)
    mt = M.metrics(pr, ds, idx); ref = json.loads((M.OUT / 'test/test_results.json').read_text(encoding='utf8'))['ellseg_all_zeroshot']
    diff = max(abs(mt[c]['macro'][k] - ref[c]['macro'][k]) for c in ['clean', 'touch', 'state5'] for k in ['C5', 'absdiam', 'diam_bias'])
    C.jdump(dict(max_abs_diff_vs_test_results=diff, state5=mt['state5']['macro']), out / 'ellseg_zs_test_check.json'); print('max abs diff', diff, mt['state5']['macro'])

if __name__ == '__main__':
    main()
