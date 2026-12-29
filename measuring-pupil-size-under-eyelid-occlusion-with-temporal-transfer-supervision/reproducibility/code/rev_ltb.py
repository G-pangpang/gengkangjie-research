"""LTB: lid-transplant benchmark (revision_prereg.json, LTB_lid_transplant_benchmark). Independent amodal reference.
  build val|test   decode frames t (state 5) and its clean neighbour t' (+-1/2 rows) from the original video, paste the lid region of t
                   onto t' (alpha-feathered), truth = label ellipse of t'. Keeps covered fraction f >= 0.25. Writes revision_20261107/ltb/.
  eval  val|test   frozen runs (+ new arms when complete), EllSeg released weights, PuRe, perfect-modal fit, ideal arc fit, size priors.
TEST is built and evaluated once (eval refuses to overwrite ltb/test_results.json)."""
import sys, json, math, glob, time, argparse
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2, rev_common as C

D = C.REV / 'ltb'; D.mkdir(exist_ok=True)

def lid_mask(L, shape=(480, 640), dil=2.0):
    P = L[0:12]; up, _ = M2.chains(P); pts = P[up]; pts = pts[np.argsort(pts[:, 0])]; H, W = shape
    poly = np.vstack([[-1, pts[0, 1]], pts, [W, pts[-1, 1]], [W, -1], [-1, -1]])
    m = np.zeros(shape, np.uint8); cv2.fillPoly(m, [np.round(poly * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
    pm = np.zeros(shape, np.uint8); cv2.fillPoly(pm, [np.round(L[20:28] * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
    k = int(math.ceil(dil)); pm = cv2.dilate(pm, np.ones((2 * k + 1, 2 * k + 1), np.uint8)); return m & (1 - pm)

def lid_mask_B(L, shape=(480, 640), dil=2.0):
    """Amendment 3 (VAL diagnosis): over the pupil, the occluding edge is the top of the frame's own visible-pupil outline
    (the annotated eyelid polygon lies above the real edge). Boundary y_b(x) = max(upper-lid chain, top envelope of the
    visible-pupil landmarks) inside the visible pupil's x-range; outside it the chain is used. Then minus the dilated visible pupil."""
    P = L[0:12]; up, _ = M2.chains(P); pts = P[up]; pts = pts[np.argsort(pts[:, 0])]; H, W = shape
    V = L[20:28]; cy = V[:, 1].mean(); top = V[V[:, 1] <= cy]; top = top[np.argsort(top[:, 0])]
    xs = np.arange(W, dtype=float); yc = np.interp(xs, pts[:, 0], pts[:, 1])
    if len(top) >= 2:
        x0, x1 = top[0, 0], top[-1, 0]; ye = np.interp(xs, top[:, 0], top[:, 1]); inside = (xs >= x0) & (xs <= x1); yc = np.where(inside, np.maximum(yc, ye), yc)
    ys = np.arange(H, dtype=float)[:, None]; m = (ys < yc[None, :]).astype(np.uint8)
    pm = np.zeros(shape, np.uint8); cv2.fillPoly(pm, [np.round(V * 8).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=3)
    if dil <= 0: return m & (1 - pm) if dil == 0 else m
    k = int(math.ceil(dil)); pm = cv2.dilate(pm, np.ones((2 * k + 1, 2 * k + 1), np.uint8)); return m & (1 - pm)

VARIANT = 'A'
def get_mask(L): return lid_mask_B(L, dil=DIL_B) if VARIANT == 'B' else lid_mask(L)
DIL_B = 2.0
def tag(split): return split if VARIANT == 'A' else (f'{split}_B' if DIL_B == 2.0 else f'{split}_B{int(DIL_B)}')

def ell_mask(e, shape=(480, 640)):
    m = np.zeros(shape, np.uint8); cv2.ellipse(m, ((float(e[0]), float(e[1])), (float(2 * e[2]), float(2 * e[3])), math.degrees(e[4])), 1, -1); return m

def orient(im, stem): return cv2.flip(im, 0) if stem.startswith('eye0') else im

def build(split):
    subs = C.VAL if split == 'val' else C.TEST; ims, meta = [], {k: [] for k in ['subject', 'row_t', 'row_tp', 'gap', 'f', 'truth', 'L_t', 'L_tp']}
    for s in subs:
        F = C.full_labels(s); st = F['state']; L = F['landmarks']; n = len(st); cl = F['clean'] & np.isfinite(F['pupil']).all(1)
        pairs = []
        for t in np.where((st == 5) & np.isfinite(L).all((1, 2)))[0]:
            for d in (1, -1, 2, -2):
                j = t + d
                if 0 <= j < n and cl[j]: pairs.append((t, j, d)); break
        vf = glob.glob(str(C.VID / f'eye*_sub{s}.mp4')); assert len(vf) == 1; stem = Path(vf[0]).stem
        cap = cv2.VideoCapture(vf[0]); fps = cap.get(cv2.CAP_PROP_FPS); fr = lambda r: int(round(F['ts'][r] * fps))
        want = set(); [want.update((fr(t), fr(j))) for t, j, _ in pairs]; got = {}; cur = 0; last = max(want)
        while cur <= last:
            if not cap.grab(): break
            if cur in want: ok, im = cap.retrieve(); got[cur] = cv2.cvtColor(orient(im, stem), cv2.COLOR_BGR2GRAY)
            cur += 1
        cap.release(); kept = 0
        for t, j, d in pairs:
            if fr(t) not in got or fr(j) not in got: continue
            It, Ij = got[fr(t)].astype(np.float32), got[fr(j)].astype(np.float32); assert It.shape == (480, 640)
            mk = get_mask(L[t]); truth = M.fit5(L[j][20:28]); em = ell_mask(truth); f = float((em & mk).sum() / max(em.sum(), 1))
            if f < 0.25 or f > 0.95: continue          # amendment 2: part of the pupil must stay visible (as in state 5)
            a = cv2.GaussianBlur(mk.astype(np.float32), (0, 0), 1.0); comp = np.clip(a * It + (1 - a) * Ij, 0, 255).astype(np.uint8)
            ims.append(cv2.resize(comp, (320, 240), interpolation=cv2.INTER_AREA)); kept += 1
            for k, v in [('subject', s), ('row_t', t), ('row_tp', j), ('gap', d), ('f', f), ('truth', truth), ('L_t', L[t]), ('L_tp', L[j])]: meta[k].append(v)
        print(split, s, 'pairs', len(pairs), 'kept', kept, flush=True)
    np.save(D / f'{tag(split)}_images.npy', np.stack(ims)); np.savez_compressed(D / f'{tag(split)}_meta.npz', **{k: np.asarray(v) for k, v in meta.items()})
    qa(split)

def qa(split, n=16):
    ims = np.load(D / f'{tag(split)}_images.npy', mmap_mode='r'); m = np.load(D / f'{tag(split)}_meta.npz'); r = np.random.default_rng(0); tiles = []
    for i in r.choice(len(ims), min(n, len(ims)), replace=False):
        v = cv2.cvtColor(cv2.resize(np.array(ims[i]), (640, 480)), cv2.COLOR_GRAY2BGR); e = m['truth'][i]
        cv2.ellipse(v, ((float(e[0]), float(e[1])), (float(2 * e[2]), float(2 * e[3])), math.degrees(e[4])), (0, 255, 255), 1)
        cv2.putText(v, f"s{m['subject'][i]} f={m['f'][i]:.2f} gap={m['gap'][i]}", (10, 30), 0, 0.8, (0, 255, 0), 2); tiles.append(cv2.resize(v, (400, 300)))
    grid = np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, len(tiles) - len(tiles) % 4, 4)])
    (C.REV / 'qa').mkdir(exist_ok=True); cv2.imencode('.jpg', grid)[1].tofile(str(C.REV / 'qa' / f'ltb_{tag(split)}_qa.jpg'))

# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict_net(net, ims, kind, bs=64):
    net.eval(); P, I = [], []
    if kind == 'ellseg': bs = 16          # EllSeg at batch 64 peaks near 7.8 GB (see amodal_train2.predict2) and spills to system memory
    for s in range(0, len(ims), bs):
        x = torch.from_numpy(((np.asarray(ims[s:s + bs], np.float32) / 255.0 - 0.45) / 0.25)[:, None]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16): o = net(x)
        if kind == 'ellseg': P.append(M2.ellseg_readout(o.float()))
        else: P.append(o['pupil'].float().cpu().numpy()); I.append(o['iris'].float().cpu().numpy())
    P = np.concatenate(P); miss = ~np.isfinite(P).all(1); P[miss] = np.array([-1000, -1000, 0, 0, 0], np.float32)
    return P, (np.concatenate(I) if I else None)

def kasa(pts):
    x, y = pts[:, 0], pts[:, 1]; A = np.column_stack([x, y, np.ones_like(x)]); b = x * x + y * y; c = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = c[0] / 2, c[1] / 2; r = math.sqrt(max(c[2] + cx * cx + cy * cy, 1e-6)); return np.array(M.to_param([cx, cy, r, r, 0.0]))

def geometric_baselines(m):
    pm, af = [], []
    for i in range(len(m['f'])):
        mk = get_mask(m['L_t'][i]); e = m['truth'][i]; vis = ell_mask(e) & (1 - mk)
        cs, _ = cv2.findContours(vis, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pm.append(M.to_param(M.fit5(max(cs, key=cv2.contourArea)[:, 0].astype(np.float32))) if cs and len(max(cs, key=cv2.contourArea)) >= 5 else np.full(5, np.nan, np.float32))
        th = np.linspace(0, 2 * math.pi, 360, endpoint=False); cx, cy, a, b, t = e
        px = cx + a * np.cos(th) * math.cos(t) - b * np.sin(th) * math.sin(t); py = cy + a * np.cos(th) * math.sin(t) + b * np.sin(th) * math.cos(t)
        ok = (px >= 0) & (px < 640) & (py >= 0) & (py < 480); keep = np.zeros(360, bool); keep[ok] = mk[py[ok].astype(int), px[ok].astype(int)] == 0
        af.append(kasa(np.column_stack([px[keep], py[keep]])) if keep.sum() >= 3 else np.full(5, np.nan, np.float32))
    return np.stack(pm), np.stack(af)

def size_priors(m, split):
    tr = C.dataset('train'); ci = np.where((tr.cat == 0) & np.isfinite(tr.m['landmarks']).all((1, 2)))[0][::5]
    dp = np.array([C.diam(C.label_param(tr.m['landmarks'][j])) for j in ci]); di = np.array([C.diam(M.to_param(M.fit5(tr.m['landmarks'][j][12:20]))) for j in ci])
    const = float(np.nanmedian(dp)); k = float(np.nanmedian(dp / di))
    subj = {int(s): float(np.nanmedian(C.diam(C.full_labels(int(s))['pupil'][C.full_labels(int(s))['clean']]))) for s in np.unique(m['subject'])}
    return const, k, subj

def scores(P, truth, sub, f, size_only=False):
    R = np.stack([M.to_param(t) for t in truth]); ce, de, me = C.frame_errors(P, R); out = {}
    for b, mk in [('heavy', f >= 0.5), ('partial', (f >= 0.25) & (f < 0.5))]:
        per = {}
        for s in np.unique(sub):
            mm = mk & (sub == s) & np.isfinite(de)
            if mm.sum() < 5: continue
            per[int(s)] = dict(n=int(mm.sum()), absdiam=float(np.median(np.abs(de[mm])) * 100), bias=float(np.median(de[mm]) * 100), absmajor=float(np.median(np.abs(me[mm])) * 100))
            if not size_only: per[int(s)].update(C5=float(np.mean(ce[mm] <= 5) * 100), centre_med=float(np.median(ce[mm])))
        out[b] = per
    return out

def evaluate(split):
    if split == 'test' and (D / f'{tag(split)}_results.json').exists(): raise SystemExit('LTB TEST already evaluated once; refusing to overwrite')
    ims = np.load(D / f'{tag(split)}_images.npy'); mz = np.load(D / f'{tag(split)}_meta.npz'); m = {k: mz[k] for k in mz.files}
    sub, f, truth = m['subject'], m['f'], m['truth']; res = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), n=int(len(f)), n_heavy=int((f >= 0.5).sum()),
        counts={int(s): dict(heavy=int(((sub == s) & (f >= 0.5)).sum()), partial=int(((sub == s) & (f < 0.5)).sum())) for s in np.unique(sub)}, runs={})
    preds = {}
    F = json.loads((M.OUT / 'final_freeze.json').read_text(encoding='utf8')); names = list(F['runs'])
    names += [f'paste_s{s}' for s in range(3) if (M.OUT / 'runs' / f'paste_s{s}' / 'complete.json').exists()]
    iris_tts = {}
    for name in names:
        run = M.OUT / 'runs' / name; arm = json.loads((run / 'complete.json').read_text(encoding='utf8'))['arm']; kd = 'ellseg' if arm.startswith('ellseg') else 'unet'
        net = (M2.EllSegNet() if kd == 'ellseg' else M.Net(M.ARMS.get(arm, {}).get('couple', 0))).cuda(); net.load_state_dict(torch.load(run / 'best.pt', weights_only=True))
        P, I = predict_net(net, ims, kd); preds[name] = P
        if arm == 'tts': iris_tts[name] = I
        del net; torch.cuda.empty_cache(); print(name, flush=True)
    es = M2.EllSegNet().cuda(); preds['ellseg_zs'] = predict_net(es, ims, 'ellseg')[0]; del es
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import amodal_classical as K
    from multiprocessing import get_context
    sc = json.loads((M.OUT / 'classical_val.json').read_text(encoding='utf8'))['scale_choice']['pure']
    with get_context('spawn').Pool(8) as pool: Rp = K.detect(D / f'{tag(split)}_images.npy', np.arange(len(ims)), sc, 'pure', pool)
    preds['pure'], ok = K.to_params(Rp); res['pure_detection_rate'] = float(ok.mean() * 100)
    pm, af = geometric_baselines(m); preds['perfect_modal'] = pm; preds['ideal_arc_circle'] = af
    const, k, subj = size_priors(m, split); res['size_priors'] = dict(constant_px=const, iris_ratio=k, subject_median_px=subj)
    base = preds['tts_s0'].copy()
    def size_only(d):
        P = base.copy(); P[:, 2] = np.log(d / 2); return P
    preds['prior_constant'] = size_only(np.full(len(f), const)); preds['prior_subject_median'] = size_only(np.array([subj[int(s)] for s in sub]))
    for nm, I in iris_tts.items(): preds[f'prior_iris_ratio_net_{nm[-2:]}'] = size_only(k * C.diam(I))
    np.savez_compressed(D / f'{tag(split)}_preds.npz', **preds)
    for nm, P in preds.items(): res['runs'][nm] = scores(P, truth, sub, f, size_only=nm.startswith('prior_'))
    (D / f'{tag(split)}_results.json').write_text(json.dumps(res, indent=1), encoding='utf8'); report(split)

def addarms(split):
    """Add predictions of revision arms that finished after the evaluation (paste, EllSeg at another learning rate) without
    recomputing or changing any existing entry."""
    res = json.loads((D / f'{tag(split)}_results.json').read_text(encoding='utf8')); pz = np.load(D / f'{tag(split)}_preds.npz'); preds = {k: pz[k] for k in pz.files}
    ims = np.load(D / f'{tag(split)}_images.npy'); mz = np.load(D / f'{tag(split)}_meta.npz'); added = []
    for run in sorted((M.OUT / 'runs').glob('*')):
        nm = run.name
        if nm in res['runs'] or not (run / 'complete.json').exists() or not (nm.startswith('paste_') or '_lr' in nm): continue
        kd = 'ellseg' if nm.startswith('ellseg') else 'unet'; net = (M2.EllSegNet() if kd == 'ellseg' else M.Net(0)).cuda(); net.load_state_dict(torch.load(run / 'best.pt', weights_only=True))
        preds[nm] = predict_net(net, ims, kd)[0]; res['runs'][nm] = scores(preds[nm], mz['truth'], mz['subject'], mz['f']); added.append(nm); del net; torch.cuda.empty_cache()
    res.setdefault('added_later', []).extend([dict(run=a, time=time.strftime('%Y-%m-%d %H:%M:%S')) for a in added])
    np.savez_compressed(D / f'{tag(split)}_preds.npz', **preds); (D / f'{tag(split)}_results.json').write_text(json.dumps(res, indent=1), encoding='utf8'); print('added', added); report(split)

def report(split):
    res = json.loads((D / f'{tag(split)}_results.json').read_text(encoding='utf8')); R = res['runs']
    def arm(a, b='heavy', q='absdiam'):
        ks = [k for k in R if k == a] or [f'{a}_s{s}' for s in range(3) if f'{a}_s{s}' in R]
        subs = sorted(set.intersection(*[set(R[k][b]) for k in ks])); return {s: float(np.mean([R[k][b][s][q] for k in ks])) for s in subs}, ks
    tab = {}
    for a in ['tts', 'cond', 'modal', 'cond_clean', 'synth', 'tts_synth', 'tts_couple', 'tts_only', 'ellseg_clean', 'ellseg_tts', 'paste', 'ellseg_zs', 'pure',
              'perfect_modal', 'ideal_arc_circle', 'prior_constant', 'prior_subject_median', 'prior_iris_ratio_net']:
        if a == 'prior_iris_ratio_net': ks = [k for k in R if k.startswith('prior_iris_ratio_net')]
        else: ks = [k for k in R if k == a] or [f'{a}_s{s}' for s in range(3) if f'{a}_s{s}' in R]
        if not ks: continue
        tab[a] = {}
        for b in ['heavy', 'partial']:
            subs = sorted(set.intersection(*[set(R[k][b]) for k in ks]))
            tab[a][b] = {q: float(np.mean([np.mean([R[k][b][s][q] for k in ks]) for s in subs])) for q in ['absdiam', 'bias', 'absmajor', 'C5'] if all(q in R[ks[0]][b][s] for s in subs)}
    out = dict(table=tab)
    if split == 'test':
        def rule(a, b, seeds=False):
            A, ka = (arm(a) if a != 'prior_iris_ratio_net' else None); B, kb = arm(b); subs = sorted(set(A) & set(B)); d = [A[s] - B[s] for s in subs]
            st = C.paired_inference(d, 'less'); low = sum(x < 0 for x in d); ok = np.mean(d) < 0 and low >= math.ceil(2 * len(subs) / 3)
            if seeds:
                av = [i for i in range(3) if f'{a}_s{i}' in R and f'{b}_s{i}' in R]
                ps = [float(np.mean([R[f'{a}_s{i}']['heavy'][s]['absdiam'] - R[f'{b}_s{i}']['heavy'][s]['absdiam'] for s in subs])) for i in av]; st['per_seed'] = ps
                ok = ok and sum(x < 0 for x in ps) >= math.ceil(2 * len(ps) / 3)
            st['pass_'] = bool(ok); return st
        H = dict(L1=rule('tts', 'cond', True), L2=rule('tts', 'perfect_modal'), L4=rule('tts', 'prior_subject_median'), L5=rule('tts', 'synth', True))
        bias = arm('tts', 'heavy', 'bias')[0]; H['L3'] = dict(macro_bias=float(np.mean(list(bias.values()))), pass_=bool(-5 <= np.mean(list(bias.values())) <= 5))
        adj = C.holm([H[k]['wilcoxon_p'] for k in ['L1', 'L2', 'L4', 'L5']])
        for k, p in zip(['L1', 'L2', 'L4', 'L5'], adj): H[k]['wilcoxon_p_holm'] = p
        out['hypotheses'] = H
        if 'paste_s0' in R: out['descriptive_tts_vs_paste'] = rule('tts', 'paste', True)
    (D / f'{tag(split)}_report.json').write_text(json.dumps(out, indent=1), encoding='utf8')
    print('n', res['n'], 'heavy', res['n_heavy'], res['counts'], 'pure det', round(res['pure_detection_rate'], 1))
    for a, v in tab.items(): print(f'{a:22s}', {b: {q: round(x, 1) for q, x in vv.items()} for b, vv in v.items()})
    if 'hypotheses' in out: print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ('pass_', 'mean', 'n_favour', 'wilcoxon_p', 'wilcoxon_p_holm', 'macro_bias', 'ci_t')} for k, v in out['hypotheses'].items()}, indent=0))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['build', 'eval', 'report', 'qa', 'addarms']); ap.add_argument('split', choices=['val', 'test']); ap.add_argument('--variant', default='A', choices=['A', 'B']); ap.add_argument('--dil', type=float, default=2.0); a = ap.parse_args(); globals()['VARIANT'] = a.variant; globals()['DIL_B'] = a.dil
    {'build': build, 'eval': evaluate, 'report': report, 'qa': qa, 'addarms': addarms}[a.stage](a.split)
