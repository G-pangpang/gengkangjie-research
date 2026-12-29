"""POST HOC (2026-11-28, user decision): canonicalized PuRe on the four external annotation sets. Not a pre-registered test:
every external set had already been scored once with MH-Canon and the PuRe baselines.
Plan: research/third_detector_pure_20261128/外部集事后分析_计划.md. Method and parameters are those of pure_canon.py, unchanged.
  python pure_canon_ext.py run      predictions only (no labels)
  python pure_canon_ext.py score    labels read here
"""
import common
import sys, json, time
import numpy as np, cv2
import pure_baseline as PB
import pure_canon as PC

OUT = PC.OUT / 'external'
SETS = ['pupilext', 'spectrosense', 'aria', 'apure']   # SpectroSense before Aria: importing aria_run rewrites spectrosense_run's globals


def run():
    import scale_baselines as SB
    cv2.setNumThreads(1); OUT.mkdir(parents=True, exist_ok=True); det = PB.make('pure'); wide = PB.make('pure_wide')
    for ds in SETS:
        dest = OUT / f'{ds}.npz'
        if dest.exists(): print('EXISTS', ds, flush=True); continue
        t = time.time(); ims = SB.external_images(ds); rows = []; w = dict(ok=[], centre=[])
        for im in ims:
            rows.append(PC.detect(det, im)); ok, c, d, f = PC.h0(wide, im); w['ok'].append(ok); w['centre'].append(c)
        np.savez_compressed(dest, shapes=np.array([im.shape for im in ims]), views=np.array(PC.VIEWS), seconds=time.time() - t, code_sha256=json.dumps(PC.code_hashes()),
                            wide_ok=np.array(w['ok']), wide_centre=np.array(w['centre']), **PC.pack(rows, (len(rows),)))
        print('EXT_DONE', ds, len(ims), round(time.time() - t), flush=True)
    print('EXT_ALL_DONE', flush=True)


def score():
    import scale_baselines_eval as SE
    import pure_canon_eval as PV
    dest = PC.OUT / 'external_results.json'
    if dest.exists(): sys.exit('external_results.json exists')
    res = dict(note='POST HOC, not pre-registered: canonicalized PuRe on the external annotation sets (visible images, M1). found = PuRe returned an outline on the whole image. '
                    'coord fix = half-pixel fix of the whole-image PuRe estimate (primary, as on development data); raw = as returned.', sets={})
    for ds in SETS:
        z = dict(np.load(OUT / f'{ds}.npz')); vis, g, D, s = SE.ext_labels(ds); low = vis & (s < 0.6); assert len(vis) == len(z['h0_ok']), ds
        sc = np.array([PB.internal_scale('PuRe', h, w) for h, w in z['shapes']]); shift = (.5 / sc - .5)[:, None]
        r = dict(n_visible=int(vis.sum()), n_visible_s_below_0p6=int(low.sum()), s_median=round(float(np.nanmedian(s[vis])), 2), methods={})
        for coord in ['fix', 'raw']:
            zz = dict(z)
            if coord == 'raw': zz['h0_centre'] = z['h0_centre'] - shift
            M = PV.methods(zz); wc = z['wide_centre'] - (shift if coord == 'raw' else 0); wf = z['wide_ok'].astype(bool); M['pure_wide'] = (wf, np.where(wf[:, None], wc, np.nan))
            OK = {}
            for name in ['H0', 'pure_wide', 'L', 'G', 'F3']:
                f, c = M[name]; e = np.linalg.norm(c - g, axis=1); ok = f & np.isfinite(e) & (e <= .1 * D); OK[name] = ok
                r['methods'][f'{name}@{coord}'] = dict(M1=round(float(ok[vis].mean()) * 100, 1), n_correct=int(ok[vis].sum()), M1_s_below_0p6=(round(float(ok[low].mean()) * 100, 1) if low.any() else None),
                                                       detected=round(float(f[vis].mean()) * 100, 1))
            for name in ['L', 'G', 'F3', 'pure_wide']: r['methods'][f'{name}@{coord}']['vs_H0'] = SE.mcnemar(OK[name][vis], OK['H0'][vis])
            if coord == 'fix':
                _, _, _, pick = PV.member(zz, PV.MEMBERS['L']); r['L_pick_share_visible'] = {n: round(float((pick[vis] == i).mean()) * 100, 1) for i, n in enumerate(['H0'] + [PC.VIEWS[j] for j in PV.MEMBERS['L']])}
                ok0 = z['h0_ok'].astype(bool); anyok = OK['H0'].copy()
                for j in PV.MEMBERS['L']:
                    e = np.linalg.norm(z['v_centre'][:, j] - g, axis=1); anyok |= ok0 & z['v_ok'][:, j].astype(bool) & np.isfinite(e) & (e <= .1 * D)
                r['oracle_H0_or_ladder'] = round(float(anyok[vis].mean()) * 100, 1)
                nv = ~vis; r['no_pupil_or_unusable'] = dict(n=int(nv.sum()), detected_H0=int(ok0[nv].sum()))
        res['sets'][ds] = r
    common.dump(dest, res)
    for ds, r in res['sets'].items():
        print('==', ds, 'visible', r['n_visible'], 's<0.6', r['n_visible_s_below_0p6'], 's median', r['s_median'], 'oracle', r['oracle_H0_or_ladder'], 'pick', r['L_pick_share_visible'])
        for k, v in r['methods'].items(): print('  ', k.ljust(14), v)


if __name__ == '__main__':
    {'run': run, 'score': score}[sys.argv[1]]()
