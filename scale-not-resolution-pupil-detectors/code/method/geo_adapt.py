"""Phase-1 geometry-aware replay adaptation (development data; protocol written before training).

Identical P1 replay recipe (R.update 'pixel_replay', coefficient 1, 600 steps, same seeds, same
source/target indices, same augmentation RNG), with ONE change: the unlabeled target adaptation
frames are presented as pupil-scale canonical views (frozen MH-Canon v1.0 with the ORIGINAL public
weights decides centre and scale, label-free) instead of the legacy anisotropic 240x320 resize.
Teacher pseudo-labels are recomputed on the new inputs with the same teacher (half_s{seed}).

Arms: legacy_check (seed 0 only: must reproduce P1 pixel_replay_s0), geo_canon (all target frames
canonical), geo_mix (even adaptation index canonical, odd legacy).
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import common
import sys, json, time, hashlib, argparse
from pathlib import Path
import numpy as np, torch, cv2
import torch.nn.functional as TF
import backbone_readout_replay as R
import mh_canon as MH
import backbones as BB
import mh_run as MR
N = R.N; D = N.D; T = N.T; P = N.P
OUT = MR.OUT1 / 'geo_adapt'
SEEDS = [0, 1, 2]; ARMS = ['geo_canon', 'geo_mix']; STEPS = R.STEPS
PREV = Path(r'<workstation>')
_mp = N.model_path


def model_path(seed):
    """Manifest paths predate the 2026-11-04 relocation (research/WORKSPACE_RELOCATION.json)."""
    p = Path(_mp(seed))
    if not p.exists() and p.is_relative_to(PREV) and not p.is_relative_to(common.ROOT): p = common.ROOT / p.relative_to(PREV)
    assert p.exists(), p
    return str(p)


N.model_path = model_path   # runtime remap only; frozen module files untouched
H = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    spec = dict(date='2026-11-04', status='Pre-registered before canonical inputs were built or any geo model trained. All targets are known development cohorts (same 960 unlabeled adaptation frames as P1).',
                change='Only the target adaptation inputs (and the teacher pseudo-labels recomputed on them with the unchanged teacher) differ from P1 replay. Source data, loss, coefficient, optimizer, steps, seeds, sampled indices and augmentation RNG unchanged.',
                canonicaliser='Frozen MH-Canon v1.0, original public 3DeepVOG weights; centre = arbitrated centre; scale = clip(d_src / major axis of the arbitrated candidate, letterbox scale, max(6, letterbox scale)); clamped crop; letterbox view if no pupil. Then the official MONAI ScaleIntensity+Resize (identity size).',
                arms={'geo_canon': 'all 960 target frames canonical', 'geo_mix': 'even adaptation index canonical, odd legacy (deterministic, no RNG change)', 'legacy_check': 'seed0 rerun with the original arrays; must reproduce P1 pixel_replay_s0 (fingerprints/weights)'},
                seeds=SEEDS, steps=STEPS, checkpoint='last step only, no selection',
                evaluation='Frozen MH-Canon v1.0 inference on all development datasets (MRL open set every 3rd frame, closed set full); also legacy H0. Compare with P1 replay (3 seeds) and original under the same MH-Canon.',
                hypotheses={'G1': 'geo arm + MH-Canon: OpenEDS native C5 3-seed mean >= replay+MH-Canon + 1pp',
                            'G2': 'NIR5 canonical C5 not below replay+MH-Canon by more than 0.5pp, and ITMO not below by more than 1pp',
                            'G3': 'secondary: neepu (found and found_pupil), MRL native C2/missing, PopEYE closed FA at default flag'},
                code_sha256={n: H(Path(__file__).parent / n) for n in ['mh_canon.py', 'backbones.py']},
                frozen_helpers={Path(m.__file__).name: H(m.__file__) for m in [R, N, T]},
                note='geo_adapt.py hash is logged per artefact (data_manifest / complete.json), not here, so plumbing fixes before evaluation do not alter the pre-registration.')
    f = OUT / 'geo_protocol.json'
    if f.exists(): assert json.loads(f.read_text(encoding='utf8')) == json.loads(json.dumps(spec)), 'geo protocol changed'
    else: common.dump(f, spec)


def input_tensor(det, im):
    inp = torch.tensor(im[None], device='cuda', dtype=torch.float32) / 255
    return det.wrapper.transforms(inp).permute(0, 3, 1, 2).as_tensor()


def canonical_view(m, im):
    r = m(im); H_, W_ = im.shape; VW, VH = m.VW, m.VH
    s1, ux1, uy1 = MH.lb_params(H_, W_, VW, VH)
    k = r['pick']; c = r['centre']; ax = r['axes3'][k]
    if not (np.isfinite(c).all() and np.isfinite(ax).all() and np.max(ax) > 0):
        return MH.make_view(im, s1, s1, ux1, uy1, VW, VH), s1, -1
    s = min(max(m.d_src / float(np.max(ax)), s1), max(m.max_up, s1))
    ux, uy = MH.crop_params(H_, W_, c, s, VW, VH)
    return MH.make_view(im, s, s, ux, uy, VW, VH), s, k


def teacher_probs(path, x):
    de = P.P.P.SharedSegDetector(); net = de.wrapper.model; net.load_state_dict(torch.load(path, weights_only=True)); net.eval(); rows = []
    with torch.inference_mode():
        for j in range(0, len(x), 16):
            rows.append(R.probability(net, torch.tensor(np.array(x[j:j + 16]), device='cuda')).cpu().numpy())
    del de, net; torch.cuda.empty_cache(); return np.concatenate(rows)


def prepare():
    if (OUT / 'data_manifest.json').exists(): return
    import e0_final_backbone as F
    roles = D.E.js(D.OUT / 'target_roles.json')['adaptation']; legacy = np.load(D.OUT / 'adapt_inputs.npy', mmap_mode='r')
    want = {}
    for j, r in enumerate(roles): want.setdefault(r['dataset'], {})[r['index']] = j
    m = MH.MHCanon(BB.DeepVOG('original'), MR.d_src()); det = m.b.de
    canon = np.zeros((len(roles), 1, 240, 320), np.float32); diff = np.zeros(len(roles)); scale = np.zeros(len(roles)); pick = np.zeros(len(roles), int); t = time.time()
    with torch.inference_mode():
        for ds, idx in want.items():
            for i, (im, _, _, _) in enumerate(F.detector_rows(ds)):
                if i not in idx: continue
                j = idx[i]
                diff[j] = float(np.abs(input_tensor(det, im)[0, :1].cpu().numpy() - legacy[j]).max())   # same native frame as P1?
                v, scale[j], pick[j] = canonical_view(m, im)
                canon[j] = input_tensor(det, v)[0, :1].cpu().numpy()
            print('GEO_PREP', ds, len(idx), round(time.time() - t), flush=True)
    assert diff.max() < 1e-6, f'legacy reconstruction mismatch {diff.max()}'
    mix = np.where((np.arange(len(roles)) % 2 == 0)[:, None, None, None], canon, np.asarray(legacy))
    np.save(OUT / 'canon_inputs.npy', canon); np.save(OUT / 'mix_inputs.npy', mix)
    # 'at' (original-model probabilities, area-interp as in the data builder) only enters with weight 0; rebuilt for consistency
    for name, x in [('canon', canon), ('mix', mix)]:
        with torch.inference_mode():
            net = det.wrapper.model; at = []
            for j in range(0, len(x), 16):
                at.append(TF.interpolate(net(torch.tensor(x[j:j + 16], device='cuda').repeat(1, 3, 1, 1)).sigmoid(), (120, 160), mode='area').cpu().numpy().astype(np.float16))
        np.save(OUT / f'at_{name}.npy', np.concatenate(at))
        for s in SEEDS: np.save(OUT / f'teacher_{name}_s{s}.npy', teacher_probs(N.model_path(s), x))
    common.dump(OUT / 'data_manifest.json', dict(frames=len(roles), legacy_reconstruction_max_abs_diff=float(diff.max()), canonical_scale_median=float(np.median(scale)),
                                                 canonical_scale_by_dataset={d: float(np.median(scale[[want[d][i] for i in want[d]]])) for d in want},
                                                 pick_fraction=np.bincount(pick + 1, minlength=4).tolist(), files={p.name: H(p) for p in sorted(OUT.glob('*.npy'))}, target_labels_used=False,
                                                 code_sha256=H(__file__)))
    print('GEO_PREP_DONE', round(time.time() - t), flush=True)


class GeoData(N.Data):
    def __init__(self, seed, arm):
        T.TrainingData.__init__(self)
        self.ai = np.array(D.E.js(N.OUT / 'target_selection.json')['indices'])
        self.old = np.load(N.OUT / 'teacher_old.npy', mmap_mode='r')
        if arm == 'legacy_check':
            assert seed in (0, 1); self.new = np.load(N.OUT / f'teacher_new_s{seed}.npy', mmap_mode='r')
        else:
            name = 'canon' if arm == 'geo_canon' else 'mix'
            self.ax = np.load(OUT / f'{name}_inputs.npy', mmap_mode='r'); self.at = np.load(OUT / f'at_{name}.npy', mmap_mode='r')
            self.new = np.load(OUT / f'teacher_{name}_s{seed}.npy', mmap_mode='r')


def train(seed, arm):
    torch.set_num_threads(2); folder = OUT / f'{arm}_s{seed}'; folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'complete.json').exists(): return str(folder)
    # same construction order as P1: teacher, data, student (+RNG reset, fresh AdamW)
    te = R.teacher(seed); data = GeoData(seed, arm); de, opt = N.init(seed); net = de.wrapper.model
    buffers = {k: v.detach().cpu().clone() for k, v in net.named_buffers()}; logs = []; fp = {}; t = time.time()
    for k in range(STEPS):
        log, f = R.update(net, opt, data, te, seed, k, 'pixel_replay', 1.); logs.append(dict(step=k + 1, **log))
        if f: fp[str(k)] = f
        if (k + 1) % 100 == 0: print('GEO_TRAIN', arm, seed, k + 1, round(time.time() - t), flush=True)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}; assert all(torch.equal(v, state[k]) for k, v in buffers.items())
    torch.save(state, folder / 'last.pt')
    m, ids, c = T.validation(de)
    common.dump(folder / 'complete.json', dict(arm=arm, seed=seed, steps=STEPS, source_validation=m, fingerprints=fp, logs=logs, model_sha256=H(folder / 'last.pt'), elapsed=time.time() - t, bn_buffers_unchanged=True, target_labels_used=False, code_sha256=H(__file__)))
    return str(folder)


def p1_replay_path(seed):
    import phase0_predict as PP
    return PP.model_path(f'replay_s{seed}')


def legacy_check():
    f = OUT / 'legacy_check_s0' / 'complete.json'; g = json.loads(f.read_text(encoding='utf8'))
    ref = D.E.js(R.OUT / 'pixel_replay_s0' / 'complete.json')
    a = torch.load(OUT / 'legacy_check_s0' / 'last.pt', weights_only=True); b = torch.load(p1_replay_path(0), weights_only=True)
    out = dict(fingerprints_equal=g['fingerprints'] == ref['fingerprints'], weights_bitwise_equal=all(torch.equal(a[k], b[k]) for k in a),
               max_abs_weight_diff=max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point()))
    common.dump(OUT / 'legacy_check.json', out); print('LEGACY_CHECK', out, flush=True); return out


class PathDeepVOG(BB.DeepVOG):
    def __init__(self, name, path):
        import phase0_predict as PP
        self.name = name; self.de = PP.A.load(Path(path))


PRED_DATASETS = ['openeds', 'neepu_halves', 'popeye', 'closed', 'excuse', 'else', 'meye', 'itmo', 'pupilnet', 'meyelens', 'mrl']


def predict_job(name, path, ds):
    torch.set_num_threads(2)
    dest = OUT / 'mh' / name / f'{ds}.npz'
    if dest.exists(): return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    import phase0_predict as PP
    m = MH.MHCanon(PathDeepVOG(name, path), MR.d_src()); acc = {k: [] for k in MH.MHCanon.FIELDS}; idx = []; t = time.time(); shapes = []
    for i, im in enumerate(PP.frames(ds)):
        if ds == 'mrl' and i % 3: continue
        r = m(im); idx.append(i); shapes.append(im.shape)
        for k in acc: acc[k].append(r[k])
    np.savez_compressed(dest, idx=np.array(idx), shapes=np.array(shapes), seconds=time.time() - t, **{k: np.array(v) for k, v in acc.items()})
    print('GEO_MH_DONE', name, ds, len(idx), round(time.time() - t), flush=True); return str(dest)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['protocol', 'prepare', 'check', 'train', 'predict']); ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--arms', nargs='*', default=ARMS); a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf8')
    if a.cmd == 'protocol': protocol()
    if a.cmd == 'prepare': protocol(); prepare()
    if a.cmd == 'check': train(0, 'legacy_check'); legacy_check()
    if a.cmd == 'train':
        for arm in ARMS:
            for s in SEEDS: print('TRAINED', train(s, arm), flush=True)
    if a.cmd == 'predict':
        from concurrent.futures import ProcessPoolExecutor, as_completed
        jobs = [(f'{arm}_s{s}', str(OUT / f'{arm}_s{s}' / 'last.pt'), ds) for ds in PRED_DATASETS for arm in a.arms for s in SEEDS]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futs = {pool.submit(predict_job, *j): j[:1] + j[2:] for j in jobs}
            for fut in as_completed(futs):
                try: print('SAVED', fut.result(), flush=True)
                except Exception as e: print('FAILED', futs[fut], repr(e), flush=True)
        print('GEO_PREDICT_DONE', flush=True)


if __name__ == '__main__':
    main()
