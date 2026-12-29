"""Why do two runs of the same RITnet code differ?  Diagnostic on the 360 annotated APURE images (labels are not read).
Conditions, each a fresh pass over all images: det1/det2 = archived settings (cudnn deterministic, benchmark off); bench1/bench2 = benchmark on,
deterministic off; plain1/plain2 = both off (cuDNN default choice); strict = torch.use_deterministic_algorithms.  Saves H0, v1.0 and v1.1 centres and the hash of the raw logits of H0.
  run through pkg/reproduce.py run (path relocation); argument: conditions to run in this process, output tag"""
import sys, json, time, hashlib
from pathlib import Path
W = r'<workstation>\双目近红外\experiments\v2_geometry_consistency'
sys.path.insert(0, W)
import common
import numpy as np, torch, cv2
import backbone_ritnet as BR, mh_canon as MH, mh_canon_v11 as V
PK = Path(common.ROOT).parent; OUT = PK.parent / 'stability_20261224' / 'ritnet_repro'; OUT.mkdir(parents=True, exist_ok=True)
P = PK / 'direction_a/research/apure_protocol'
items = json.loads((P / 'annotation_set.json').read_text(encoding='utf8'))['items']
ims = [cv2.imdecode(np.fromfile(str(P / 'frames' / f"{it['item']:04d}.png"), np.uint8), cv2.IMREAD_GRAYSCALE) for it in items]
torch.set_num_threads(4); b = BR.RITnet(); d = BR.source_scale(b)['median']; m10 = MH.MHCanon(b, d); m11 = V.MHCanonV11(b, d, h1_candidate=False)
raw = []; b.net.register_forward_hook(lambda mod, i, o: raw.append(hashlib.sha256(o.float().cpu().numpy().tobytes()).hexdigest()))
print('torch', torch.__version__, 'cudnn', torch.backends.cudnn.version(), torch.cuda.get_device_name(0), 'cv2', cv2.__version__, flush=True)
conds, tag = sys.argv[1].split(','), sys.argv[2]
for c in conds:
    torch.backends.cudnn.benchmark = c.startswith('bench'); torch.backends.cudnn.deterministic = not c.startswith(('bench', 'plain'))
    torch.use_deterministic_algorithms(c.startswith('strict')); acc = {k: [] for k in ('H0', 'v10', 'v11', 'h')}; t = time.time()
    for n, im in enumerate(ims):
        raw.clear(); r = m10(im); acc['h'].append(raw[0]); acc['H0'].append(r['centre3'][0]); acc['v10'].append(r['centre']); acc['v11'].append(m11(im)['centre'])
        if (n + 1) % 60 == 0: print(f'{c} done {n + 1}/{len(ims)}', flush=True)
    np.savez_compressed(OUT / f'{tag}_{c}.npz', **{k: np.array(v) for k, v in acc.items()}); print('SAVED', c, round(time.time() - t), 's, peak GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
