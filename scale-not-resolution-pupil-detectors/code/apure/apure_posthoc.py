"""POST HOC analyses of the APURE results (not pre-registered; written after results_A.json was read on 2026-11-12).
Questions:
  P1  Z1d attribution: on 15 Hz frames where H0 and the reference 'track' disagree (centre distance > 0.1 x track major),
      which side do the other methods (MH v1.0, PuRe any raw) support? 'track odd' = H0, MH and PuRe agree with each other
      (pairwise within 0.1 x their median major) while track is away from all three; 'H0 odd' = the reverse.
  P2  within-ID s quintiles (each ID's own frames split by its own s quintiles; s from the median of H0/MH/track majors):
      disagreement rate H0 vs track, 'track odd' rate, 'H0 odd' rate.
  P3  Pupil Labs data loss (confidence < 0.8 or blink) by within-ID s quintile.
  P4  the annotated frames where track failed M1: their s and stratum.
Output: research/apure_protocol/results_A_posthoc.json
"""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import apure_eval as E

P = HERE.parent / 'research' / 'apure_protocol'


def main():
    D = E.Data(P, HERE.parent / 'research' / 'apure_run', r'F:\瞳孔数据集\APURE\extracted', 'A')
    rec = {k: [] for k in ('subj', 's', 'dis', 'track_odd', 'h0_odd', 'pl_lost', 'pl_has')}
    for v in sorted({it['video'] for it in D.items.values()}):
        h, m, t, p = (E.dense_series(D, v, k) for k in ('H0', 'MH', 'track', 'pure_any'))
        if h is None or t is None: continue
        idx = h[0]; kt = E.take({'idx': t[0]}, idx); kp = E.take({'idx': p[0]}, idx)
        ok = (kt >= 0) & (kp >= 0)
        def get(ser, k):
            f = np.zeros(len(k), bool); c = np.full((len(k), 2), np.nan); mj = np.full(len(k), np.nan)
            o = k >= 0; f[o] = ser[1][k[o]]; c[o] = ser[3][k[o]]; mj[o] = ser[2][k[o]]; return f, c, mj
        fh, ch, mh = h[1], h[3], h[2]; fm, cm, mm = m[1], m[3], m[2]; ft, ct, mt = get(t, kt); fp, cp, mp = get(p, kp)
        allf = fh & fm & ft & fp & ok
        majors = np.nanmedian(np.column_stack([mh, mm, mt]), 1); tol = .1 * majors
        d = lambda a, b: np.linalg.norm(a - b, axis=1)
        near = lambda a, b: d(a, b) <= tol
        dis = allf & ~near(ch, ct)
        track_odd = dis & near(ch, cm) & near(ch, cp) & ~near(ct, cm) & ~near(ct, cp)
        h0_odd = dis & near(ct, cm) & near(ct, cp) & ~near(ch, cm) & ~near(ch, cp)
        s = majors * E.K_LB / E.D_SRC; keep = allf & np.isfinite(s)
        subj, cond, eye = v.split('/')[0], ('audio' if '/audio/' in v or 'with stimuli' in v else 'baseline'), ('left' if 'left' in v else 'right')
        pl, _ = E.pl_table(D, subj, cond, eye); lost = np.full(len(idx), np.nan)
        if pl is not None and pl['conf'] is not None and pl['aligned'] is not False:
            pos = {int(f): k for k, f in enumerate(pl['frame'])}; kk = np.array([pos.get(int(i), -1) for i in idx]); o = kk >= 0
            l = np.nan_to_num(pl['conf'][kk[o]], nan=0) < E.PL_CONF
            if pl['blink'] is not None: l |= np.nan_to_num(pl['blink'][kk[o]]) > 0
            lost[o] = l
        for k, a in (('subj', np.full(keep.sum(), subj)), ('s', s[keep]), ('dis', dis[keep]), ('track_odd', track_odd[keep]), ('h0_odd', h0_odd[keep]),
                     ('pl_lost', lost[keep])):
            rec[k].append(a)
    R = {k: np.concatenate(v) for k, v in rec.items() if v}
    q = np.zeros(len(R['s']), int)
    for g in np.unique(R['subj']):
        mk = R['subj'] == g; e = np.quantile(R['s'][mk], [.2, .4, .6, .8]); q[mk] = np.digitize(R['s'][mk], e)
    out = dict(note='POST HOC, not pre-registered', n_frames=int(len(q)),
               P1=dict(disagree=int(R['dis'].sum()), track_odd=int(R['track_odd'].sum()), h0_odd=int(R['h0_odd'].sum()),
                       share_track_odd=round(float(R['track_odd'].sum() / max(R['dis'].sum(), 1)), 4), share_h0_odd=round(float(R['h0_odd'].sum() / max(R['dis'].sum(), 1)), 4)),
               P2={f'q{k + 1}': dict(n=int((q == k).sum()), disagree_pct=round(100 * float(R['dis'][q == k].mean()), 3),
                                    track_odd_pct=round(100 * float(R['track_odd'][q == k].mean()), 3), h0_odd_pct=round(100 * float(R['h0_odd'][q == k].mean()), 3)) for k in range(5)})
    pl = R['pl_lost']; okp = np.isfinite(pl)
    out['P3'] = {f'q{k + 1}': dict(n=int((okp & (q == k)).sum()), pl_lost_pct=round(100 * float(pl[okp & (q == k)].mean()), 3)) for k in range(5)}
    by_group = {}
    for g in np.unique(R['subj']):
        mk = (R['subj'] == g) & okp
        if mk.any(): by_group[g] = dict(median_s=round(float(np.median(R['s'][R['subj'] == g])), 3), pl_lost_pct=round(100 * float(pl[mk].mean()), 2),
                                        h0_odd_pct=round(100 * float(R['h0_odd'][R['subj'] == g].mean()), 3), track_odd_pct=round(100 * float(R['track_odd'][R['subj'] == g].mean()), 3))
    out['per_ID'] = by_group
    # P5 (added after P3 was seen): Pupil Labs loss by absolute pupil major axis (px), because the Pupil Capture 2D detector's
    # default maximum pupil size is 100 px (pupil-detectors detector_2d.pyx; literature report section 4)
    Dpx = R['s'] * E.D_SRC / E.K_LB; edges = [0, 60, 80, 90, 100, 110, 120, 140, 1e9]; b = np.digitize(Dpx, edges) - 1
    out['P5_pl_lost_by_major_px'] = {f'{edges[k]:g}-{edges[k + 1]:g}': dict(n=int((okp & (b == k)).sum()), pl_lost_pct=round(100 * float(pl[okp & (b == k)].mean()), 2) if (okp & (b == k)).any() else None)
                                     for k in range(len(edges) - 1)}
    within = []
    for g in np.unique(R['subj']):
        mk = (R['subj'] == g) & okp
        if mk.sum() > 1000 and (Dpx[mk] > 100).mean() > .05 and (Dpx[mk] <= 100).mean() > .05:
            within.append(dict(id=g, lost_le100=round(100 * float(pl[mk & (Dpx <= 100)].mean()), 2), lost_gt100=round(100 * float(pl[mk & (Dpx > 100)].mean()), 2)))
    out['P5_within_ID_le100_vs_gt100'] = within
    s_med = np.array([v['median_s'] for v in by_group.values()]); plm = np.array([v['pl_lost_pct'] for v in by_group.values()])
    from scipy.stats import spearmanr
    out['P3_between_ID_spearman_s_vs_pl_lost'] = round(float(spearmanr(s_med, plm)[0]), 3)
    rows = E.annotated_rows(D); vis = [r for r in rows if r['state'] == 'visible']; pred = E.predict_annotated(D, rows); y = E.m1(pred, vis, 'track')
    out['P4_track_failures'] = [dict(item=r['item'], subject=r['subject'], condition=r['condition'], eye=r['eye'], s=round(r['D'] * E.K_LB / E.D_SRC, 3),
                                     accepted=bool(pred['track'][r['item']][0]),
                                     err_px=round(float(np.linalg.norm(pred['track'][r['item']][1] - np.array([r['cx'], r['cy']]))), 1) if pred['track'][r['item']][0] else None)
                                for r, yy in zip(vis, y) if not yy]
    (P / 'results_A_posthoc.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps({k: v for k, v in out.items() if k != 'per_ID'}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
