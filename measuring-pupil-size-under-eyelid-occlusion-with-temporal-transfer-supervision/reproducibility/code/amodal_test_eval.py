"""One-shot TEST evaluation for the amodal study. Refuses to run unless research/amodal_occlusion_20261104/final_freeze.json exists.
Evaluates ALL test frames that have a temporal-transfer reference (no subsampling), for every run listed in the freeze file
(checkpoint rule from the freeze file), plus untrained baselines (official modal label, EllSeg zero-shot).
Writes test_results.json (+ per-run prediction npz). Deep-occlusion diameter evaluation: amodal_eval_deep.py test --allow-test.
"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M
import amodal_train2 as M2

def main():
    fz = M.OUT / 'final_freeze.json'; assert fz.exists(), 'TEST locked: write final_freeze.json first'
    F = json.loads(fz.read_text(encoding='utf8')); out_dir = M.OUT / 'test'; out_dir.mkdir(exist_ok=True)
    assert not (out_dir / 'test_results.json').exists(), 'TEST already evaluated once; refusing to overwrite'
    ds = M.Frames('test', False)
    idx = np.where(((ds.cat < 4) & ds.valid & np.isfinite(ds.m['amodal_target']).all(1)) | (ds.cat == 4))[0]
    res = dict(freeze=F, started=time.strftime('%Y-%m-%d %H:%M:%S'), n=int(len(idx)), counts={M.CAT_NAMES[c]: int((ds.cat[idx] == c).sum()) for c in range(5)})
    lab = np.stack([M.to_param(M.fit5(ds.m['landmarks'][j][20:28])) if ds.cat[j] < 4 else np.full(5, np.nan, np.float32) for j in idx])
    res['label_modal'] = M.metrics(dict(pupil=lab, presence=np.ones(len(idx))), ds, idx)
    es = M2.EllSegNet().cuda(); res['ellseg_all_zeroshot'] = M.metrics(M2.predict2(es, ds, idx, 'ellseg'), ds, idx); del es
    for name in F['runs']:
        run = M.OUT / 'runs' / name; spec = json.loads((run / 'complete.json').read_text(encoding='utf8')); arm = spec['arm']
        kind = 'ellseg' if arm.startswith('ellseg') else 'unet'
        net = (M2.EllSegNet() if kind == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda()
        net.load_state_dict(torch.load(run / f"{F['checkpoint']}.pt", weights_only=True))
        if kind == 'unet':
            pr = M.predict(net, ds, idx)
        else:
            pr = M2.predict2(net, ds, idx, 'ellseg')
        np.savez_compressed(out_dir / f'{name}_pred.npz', idx=idx, **pr); res[name] = M.metrics(pr, ds, idx); print(name, res[name]['state5']['macro'], flush=True)
        del net; torch.cuda.empty_cache()
    (out_dir / 'test_results.json').write_text(json.dumps(res, indent=1), encoding='utf8'); print('DONE')

if __name__ == '__main__':
    main()
