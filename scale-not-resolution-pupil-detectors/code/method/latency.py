"""Per-image latency: legacy single pass (H0) vs MH-Canon v1.0, batch 1, CUDA synchronised.
NOTE: the GPU is shared with another project's training job; absolute numbers are inflated, the ratio is the useful quantity."""
import common
import time, json, sys
import numpy as np, torch
import phase0_predict as PP
import mh_canon as MH
import backbones as BB
import mh_run as MR


def bench(ds, n=200):
    b = BB.DeepVOG('original'); m = MH.MHCanon(b, MR.d_src()); ims = []
    for i, im in enumerate(PP.frames(ds)):
        if i % 5 == 0: ims.append(im)
        if len(ims) >= n: break
    for im in ims[:10]: m(im); b.legacy(im)   # warm-up
    t0, t1, fw = [], [], []
    for im in ims:
        torch.cuda.synchronize(); s = time.perf_counter(); b.legacy(im); torch.cuda.synchronize(); t0.append(time.perf_counter() - s)
        torch.cuda.synchronize(); s = time.perf_counter(); r = m(im); torch.cuda.synchronize(); t1.append(time.perf_counter() - s); fw.append(r['forwards'])
    return dict(n=len(ims), legacy_ms_median=1e3 * float(np.median(t0)), mh_ms_median=1e3 * float(np.median(t1)), ratio=float(np.median(t1) / np.median(t0)), forwards_mean=float(np.mean(fw)))


if __name__ == '__main__':
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
    out = {ds: bench(ds) for ds in ['openeds', 'excuse', 'neepu_halves', 'mrl']}
    out['note'] = 'GPU shared with an unrelated training job during measurement; ratios are indicative, absolute ms are not an isolated benchmark.'
    common.dump(MR.OUT1 / 'latency.json', out); print(json.dumps(out, indent=1))
