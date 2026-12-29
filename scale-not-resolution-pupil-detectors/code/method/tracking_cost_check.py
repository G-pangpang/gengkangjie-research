"""POST HOC (2026-11-26, user request "先核实省算力这条"): does the existing evidence support
"canonical-scale tracking keeps the accuracy of per-frame scale correction at a fraction of the compute"?

Reads ONLY frozen predictions and pass-1 labels; runs no detector and changes no frozen file.
  - tracking: frozen external runs (research/v2_external{3,4}_*/pred/video.npz; v1.1 Tracker rule c, K = 30)
  - per-frame wrappers: post hoc baseline run of 2026-11-24 (research/posthoc_scale_baselines_20261124/external/*.npz;
    3DeepVOG original weights, same detector as the tracker)
Same annotated video frames for every method; M1 as in the frozen scorers. Cluster bootstrap (Aria: 25 sequences,
SpectroSense: subjects), 5000 reps, seed 20261126. All external sets were already scored once, so nothing here is new
blind evidence. APURE tracking is in the direction-A archive (reported there, 97.8 % vs 100 % for every per-frame method).

  python tracking_cost_check.py   ->  research/posthoc_tracking_cost_20261126/tracking_cost.json
"""
import common
import json
import numpy as np
import scale_baselines as SB
import scale_baselines_eval as SBE

SEED = 20261126; NB = 5000
PER_FRAME = ['H0', 'recrop_z2', 'ms_seed', 'ms_centre', 'v10', 'v11']
OUT = common.ROOT / 'research' / 'posthoc_tracking_cost_20261126'


def cluster_ci(diff, cl, mask, rng):
    u = np.unique(cl[mask]); per = np.array([diff[mask & (cl == c)].mean() for c in u])
    boot = per[rng.integers(0, len(u), (NB, len(u)))].mean(1)
    return dict(n_clusters=int(len(u)), n_items=int(mask.sum()), diff_pp=round(float(per.mean()) * 100, 2),
                ci95=[round(float(np.percentile(boot, 2.5)) * 100, 2), round(float(np.percentile(boot, 97.5)) * 100, 2)])


def evaluate(ds, items_cl, video_idx, trk_found, trk_centre, trk_fw):
    vis, g, D, s = SBE.ext_labels(ds); n = len(vis)
    z = dict(np.load(SB.outdir('base') / 'external' / f'{ds}.npz'))
    F = {m: (z[f'{m}__found'].astype(bool), z[f'{m}__centre'], z[f'{m}__forwards'].astype(float)) for m in PER_FRAME}
    tf = np.zeros(n, bool); tc = np.full((n, 2), np.nan); tw = np.full(n, np.nan)
    tf[video_idx] = trk_found; tc[video_idx] = trk_centre; tw[video_idx] = trk_fw
    F['track_v11'] = (tf, tc, tw)
    inv = np.zeros(n, bool); inv[video_idx] = True; m_all = vis & inv; m_low = m_all & (s < 0.6)
    ok = {}
    res = dict(n_video_frames=int(inv.sum()), n_visible=int(m_all.sum()), n_visible_s_below_0p6=int(m_low.sum()), methods={})
    for k, (f, c, fw) in F.items():
        e = np.linalg.norm(np.where(f[:, None], c, np.nan) - g, axis=1); o = f & np.isfinite(e) & (e <= .1 * D); ok[k] = o
        res['methods'][k] = dict(M1=round(float(o[m_all].mean()) * 100, 2), M1_s_below_0p6=round(float(o[m_low].mean()) * 100, 2) if m_low.any() else None,
                                 forwards_per_frame=round(float(np.nanmean(fw[inv])), 2))
    rng = np.random.default_rng(SEED); d = lambda a, b: ok[a].astype(float) - ok[b].astype(float)
    res['paired'] = {}
    for b in ['ms_seed', 'v11', 'H0', 'recrop_z2']:
        r = cluster_ci(d('track_v11', b), items_cl, m_all, rng)
        r.update(SBE.mcnemar(ok['track_v11'][m_all], ok[b][m_all])); res['paired'][f'track_v11 - {b}'] = r
    return res


def main():
    out = {}
    import spectrosense_run as SR                    # SpectroSense first: importing aria_run rewrites spectrosense_run globals
    items = SR.checks(); zv = dict(np.load(SR.PRED / 'video.npz'))
    out['spectrosense'] = evaluate('spectrosense', np.array([it['pid'] for it in items]).astype(str), zv['item'].astype(int),
                                   zv['trk_found'].astype(bool), zv['trk_centre'], zv['trk_forwards_window'])
    import aria_run as AR
    items = AR.SR.checks(); zv = dict(np.load(AR.SR.PRED / 'video.npz')); assert (zv['item'] == np.arange(len(items))).all()
    out['aria'] = evaluate('aria', np.array([it['seq'] for it in items]).astype(str), zv['item'].astype(int),
                           zv['trk_found'].astype(bool), zv['trk_centre'], zv['trk_forwards_window'])
    out['note'] = ('POST HOC. Tracking from the frozen external runs; per-frame wrappers from the 2026-11-24 post hoc baseline run; '
                   '3DeepVOG original weights for all. Forwards per frame: tracking = mean over its run-in window; per-frame = per image.')
    OUT.mkdir(parents=True, exist_ok=True); common.dump(OUT / 'tracking_cost.json', out)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
