"""Post hoc TEST and DK-Occ inference for the revision arms (N1 paste; N2 EllSeg retrained at another learning rate if the VAL rule
triggered). Same frames as the frozen evaluations; predictions go to revision_20261107/preds (the frozen test/ and dkocc/ folders are
not touched). Usage: rev_newarms.py paste   |   rev_newarms.py ellseg_lr <tag>   (refuses to overwrite)."""
import sys, json, argparse
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2, rev_common as C

def dk_frames():
    import amodal_dik_eval as DE
    return DE

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('arm'); ap.add_argument('tag', nargs='?', default=''); a = ap.parse_args()
    out = C.REV / 'preds'; out.mkdir(exist_ok=True)
    ds = C.dataset('test'); idx = np.load(M.OUT / 'test/tts_s0_pred.npz')['idx']
    names = [f'paste_s{s}' for s in range(3)] if a.arm == 'paste' else [f'{v}_s{s}{a.tag}' for v in ['ellseg_clean', 'ellseg_tts'] for s in range(3)]
    dk = np.load(C.ROOT / 'data/cache/dkocc/images.npy', mmap_mode='r') if (C.ROOT / 'data/cache/dkocc/images.npy').exists() else None
    for name in names:
        run = M.OUT / 'runs' / name
        if not (run / 'complete.json').exists(): print('missing', name); continue
        f = out / f'{name}_test_pred.npz'
        if f.exists(): print('exists', name); continue
        kd = 'ellseg' if name.startswith('ellseg') else 'unet'; net = (M2.EllSegNet() if kd == 'ellseg' else M.Net(0)).cuda()
        net.load_state_dict(torch.load(run / 'best.pt', weights_only=True))
        pr = M.predict(net, ds, idx) if kd == 'unet' else M2.predict2(net, ds, idx, kd); np.savez_compressed(f, idx=idx, **pr)
        mt = M.metrics(pr, ds, idx); print(name, 'TEST state5', {k: round(v, 2) for k, v in mt['state5']['macro'].items()}, flush=True)
        if dk is not None:
            P = []; bs = 16 if kd == 'ellseg' else 64
            with torch.no_grad():
                for b in range(0, len(dk), bs):
                    x = torch.from_numpy(((np.asarray(dk[b:b + bs], np.float32) / 255 - 0.45) / 0.25)[:, None]).cuda()
                    with torch.autocast('cuda', dtype=torch.bfloat16): o = net(x)
                    P.append(M2.ellseg_readout(o.float()) if kd == 'ellseg' else o['pupil'].float().cpu().numpy())
            P = np.concatenate(P); P[~np.isfinite(P).all(1)] = np.array([-1000, -1000, 0, 0, 0], np.float32); np.save(out / f'{name}_dkocc_pred.npy', P)
        del net; torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
