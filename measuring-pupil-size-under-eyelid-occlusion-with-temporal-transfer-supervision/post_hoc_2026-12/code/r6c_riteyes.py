"""R6-C of revision6_plan.md: frozen models on RIT-Eyes S-OpenEDS (rendered, exact full-pupil ground truth). One evaluation.
  prep    h5 cache -> rev6/cache/riteyes (240x320 inputs + label table); no model
  run     inference with every frozen run, paste arm and released EllSeg weights; refuses to overwrite results
  decide  C0-C3 exactly as planned -> r6c_report.json
Usage: python r6c_riteyes.py prep|run|decide"""
import sys, json, glob, time, math, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev6_common as C
SRC = r'<local path removed>'
CA = C.REV6 / 'cache' / 'riteyes'; OUT = C.REV6 / 'out' / 'riteyes'; PRED = OUT / 'preds'; RES = OUT / 'r6c_results.json'
R0, R1 = 76, 476
STRATA = dict(open=(0, .05), s05_25=(.05, .25), s25_50=(.25, .5), s50_75=(.5, .75), s75_95=(.75, .95), heavy=(.5, .95))
def log(s): print(s, flush=True)

def prep():
    import h5py
    CA.mkdir(parents=True, exist_ok=True); fs = sorted(glob.glob(SRC + r'\head_*.h5')); rows = []; n = 0
    for f in fs:
        with h5py.File(f, 'r') as h: n += len(h['frame'])
    ims = np.lib.format.open_memmap(CA / 'images.npy', 'w+', np.uint8, (n, 240, 320)); k = 0
    for hi, f in enumerate(fs):
        with h5py.File(f, 'r') as h:
            phi = h['phi'][:]; occ = h['occ'][:]; cl = h['clipped'][:]; fr = h['frame'][:]; head = int(f[-5:-3])
            for i in range(len(fr)):
                ims[k] = C.to_input(np.ascontiguousarray(h['image'][i][R0:R1])); rows.append([head, fr[i], phi[i, 0], phi[i, 1] - R0, math.exp(phi[i, 2]) if np.isfinite(phi[i, 2]) else np.nan, phi[i, 3], phi[i, 4], occ[i], float(cl[i])]); k += 1
        log(f'prep done {hi + 1}/{len(fs)}')
    ims.flush(); T = np.array(rows, np.float64); np.save(CA / 'labels.npy', T)
    json.dump(dict(n=int(n), heads=len(fs), rows=[R0, R1], columns=['head', 'frame', 'cx', 'cy_crop', 'r', 'e1', 'e2', 'occ', 'clipped'], written=time.strftime('%Y-%m-%d %H:%M:%S')), open(CA / 'manifest.json', 'w'), indent=1)

def labels():
    T = np.load(CA / 'labels.npy'); head, cx, cy, r, e1, e2, occ, cl = T[:, 0].astype(int), T[:, 2], T[:, 3], T[:, 4], T[:, 5], T[:, 6], T[:, 7], T[:, 8] > 0
    eps = np.hypot(e1, e2); a = r * np.exp(eps / 2)                      # semi-major axis bounds the ellipse extent
    inside = (cx - a >= 0) & (cx + a <= 399) & (cy - a >= 0) & (cy + a <= 399)
    valid = np.isfinite(r) & np.isfinite(occ) & ~cl & inside & (occ < 0.95)
    return dict(head=head, cx=cx, cy=cy, r=r, occ=occ, valid=valid, n_excluded=dict(fit=int((~np.isfinite(r)).sum()), clipped=int(cl.sum()), outside_crop=int((np.isfinite(r) & ~cl & ~inside).sum()),
                                                                                  occ_ge_095=int((occ >= 0.95).sum()), occ_nan=int(np.isnan(occ).sum())))

def score(P, L):
    cx, cy, r = C.out_to_crop(P); miss = P[:, 0] < -500
    de = r / L['r'] - 1; ce = np.hypot(cx - L['cx'], cy - L['cy']) * 1.2      # centre error at the model's 640x480 scale
    de[miss] = -1.0; ce[miss] = 1e6                                             # missed detections scored as failures (manuscript Section 5.3)
    out = {}
    for sname, (lo, hi) in STRATA.items():
        mk = L['valid'] & (L['occ'] >= lo) & (L['occ'] < hi); per = {}
        for h in np.unique(L['head'][mk]):
            k = mk & (L['head'] == h)
            if k.sum() < 20: continue
            per[str(int(h))] = dict(n=int(k.sum()), absdiam=float(np.median(np.abs(de[k])) * 100), bias=float(np.median(de[k]) * 100), C5=float(np.mean(ce[k] <= 5) * 100), miss=float(miss[k].mean() * 100))
        if per: out[sname] = dict(heads=per, macro={q: float(np.mean([v[q] for v in per.values()])) for q in ['absdiam', 'bias', 'C5', 'miss']}, n=int(mk.sum()))
    return out

def run():
    assert not RES.exists(), 'R6-C already evaluated once'
    PRED.mkdir(parents=True, exist_ok=True); part = OUT / 'partial'; part.mkdir(exist_ok=True)
    ims = np.load(CA / 'images.npy', mmap_mode='r'); L = labels(); names = ['ellseg_zs'] + C.run_names()
    res = dict(started=time.strftime('%Y-%m-%d %H:%M:%S'), n=int(len(ims)), n_valid=int(L['valid'].sum()), excluded=L['n_excluded'], runs={})
    for i, name in enumerate(names):
        p = part / f'{name}.json'
        if p.exists(): res['runs'][name] = json.loads(p.read_text())
        else:
            P = C.predict_run(name, ims, log=None); np.save(PRED / f'{name}.npy', P); res['runs'][name] = score(P, L); p.write_text(json.dumps(res['runs'][name]))
        log(f"{name} " + str({k: round(v['macro']['absdiam'], 1) for k, v in res['runs'][name].items()}) + f'  done {i + 1}/{len(names)}')
    res['finished'] = time.strftime('%Y-%m-%d %H:%M:%S'); RES.write_text(json.dumps(res, indent=1)); log(f'written {RES}')

def decide():
    R = json.loads(RES.read_text())['runs']
    def arm(a, cat, q='absdiam'):
        ks = [a] if a in R else [f'{a}_s{s}' for s in range(3)]; ks = [k for k in ks if k in R]
        if not ks or not all(cat in R[k] for k in ks): return {}, None, []
        hs = set.intersection(*[set(R[k][cat]['heads']) for k in ks]); per = {h: float(np.mean([R[k][cat]['heads'][h][q] for k in ks])) for h in hs}
        return per, (float(np.mean(list(per.values()))) if per else None), [R[k][cat]['macro'][q] for k in ks]
    def lower(a, b, cat='heavy'):
        A, ma, pa = arm(a, cat); B, mb, pb = arm(b, cat); hs = sorted(set(A) & set(B), key=int)
        if not hs: return dict(n=0)
        d = np.array([A[h] - B[h] for h in hs]); need = math.ceil(2 * len(hs) / 3); sl = sum(x < y for x, y in zip(pa, pb)) if len(pa) == 3 and len(pb) == 3 else None
        from scipy import stats
        hw = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else None
        ok = d.mean() < 0 and int((d < 0).sum()) >= need and (sl is None or sl >= 2)
        return dict(pass_=bool(ok), a=float(np.mean([A[h] for h in hs])), b=float(np.mean([B[h] for h in hs])), heads_lower=f'{int((d < 0).sum())}/{len(hs)}', need=need, seeds_lower=sl,
                    mean_diff=float(d.mean()), ci_t=None if hw is None else [float(d.mean() - hw), float(d.mean() + hw)])
    arms = sorted({C.arm_of(k) for k in R}); H = {}
    c0 = arm('modal', 'open')[1]; H['C0_domain_check'] = dict(pass_=bool(c0 is not None and c0 <= 15), label_trained_open_absdiam=c0)
    c1 = {a: dict(open=arm(a, 'open', 'bias')[1], heavy=arm(a, 'heavy', 'bias')[1]) for a in ['modal', 'cond']}
    H['C1_modal_bias_grows'] = dict(pass_=bool(all(v['open'] is not None and v['heavy'] is not None and v['heavy'] - v['open'] <= -10 for v in c1.values())), bias=c1)
    H['C2_tts_vs_cond'] = lower('tts', 'cond'); H['C2_tts_vs_modal'] = lower('tts', 'modal')
    H['C3_descriptive'] = {b: lower('tts', b) for b in arms if b not in ('tts', 'cond', 'modal')}
    H['C3_ellseg_tts_vs_clean'] = lower('ellseg_tts', 'ellseg_clean'); H['C3_ellseg_tts_vs_zs'] = lower('ellseg_tts', 'ellseg_zs')
    table = {a: {f'{cat}_{q}': arm(a, cat, q)[1] for cat in STRATA for q in ['absdiam', 'bias', 'C5', 'miss']} for a in arms}
    rep = dict(written=time.strftime('%Y-%m-%d %H:%M:%S'), hypotheses=H, table=table, n_heads={cat: len(arm('tts', cat)[0]) for cat in STRATA},
               note='EllSeg-family rows are in-domain: released weights were trained on RIT-Eyes renderings')
    (OUT / 'r6c_report.json').write_text(json.dumps(rep, indent=1)); print(json.dumps({k: v for k, v in H.items() if k != 'C3_descriptive'}, indent=0))
    print('arm            ' + '  '.join(f'{c:>14s}' for c in ['open', 's05_25', 's25_50', 's50_75', 's75_95']) + '   (signed bias % / |err| %)')
    for a in arms: print(f'{a:14s} ' + '  '.join(f"{table[a][c + '_bias']:+6.1f}/{table[a][c + '_absdiam']:5.1f} " if table[a][c + '_bias'] is not None else '      -       ' for c in ['open', 's05_25', 's25_50', 's50_75', 's75_95']))

if __name__ == '__main__': {'prep': prep, 'run': run, 'decide': decide}[sys.argv[1]]()
