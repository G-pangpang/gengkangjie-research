"""C3 geometric prediction for APURE, written BEFORE any APURE frame is decoded or viewed and before any detector runs.

Inputs (public information only; see research/p0_literature/文献检索_P0.md §4–5):
  Pupil Core eye camera (Pupil Cam2), 400x400 mode: f_px = 561.47 (Pupil Labs camera_models.py, estimated intrinsics)
  eye-camera distance Z: ~30 mm (Pupil Labs staff answer, informal); pye3d default implies ~25 mm; range 25-35 mm used
  illumination: IDs 1-5 low light 8-12 lux, IDs 6-10 high light 95-115 lux (La Rosa et al. 2024, Data 9:43, §3.2-3.3)
  entrance-pupil diameter from luminance: de Groot & Gebhard (1952) formula log10 D = 0.8558 - 0.000401 (log10 L_mL + 8.6)^3,
  with luminance approximated as L = E / pi (cd/m^2) for a diffusely lit surround (assumption), inter-individual SD 0.9 mm (assumption)
Model: major-axis pupil px = f_px * D / Z;  s = px * k_lb / d_src, k_lb = min(320/400, 240/400) = 0.6, d_src = 43.93.
Predicted detector reliability from the development sweep curves (w1_curves.json); s > 1.25 lies outside the sweep support
and is flagged as extrapolation.
Output: research/apure_protocol/c3_prediction.json
"""
import json
import numpy as np
import acommon as C

F_PX = 561.471804
K_LB = 0.6
Z_MM = (25.0, 30.0, 35.0)
GROUPS = {'low_light_IDs_1-5': (8.0, 12.0), 'high_light_IDs_6-10': (95.0, 115.0)}
SD_MM = 0.9


def de_groot_gebhard(E_lux):
    L = E_lux / np.pi                     # cd/m^2 (assumption: diffuse surround)
    mL = L / 3.183                        # millilamberts
    return 10 ** (0.8558 - 0.000401 * (np.log10(mL) + 8.6) ** 3)


def main():
    curves = json.loads((C.RES / 'w1_scale_reliability' / 'w1_curves.json').read_text(encoding='utf8'))
    sup_hi = curves['spec']['support_1_99'][1]
    out = dict(spec=dict(date='2026-11-11', status='frozen before any APURE frame is decoded or viewed; no detector has touched APURE',
                         f_px=F_PX, k_lb=K_LB, d_src=C.D_SRC, Z_mm=Z_MM, pupil_model='de Groot & Gebhard 1952, L = E/pi, SD %.1f mm' % SD_MM,
                         code_sha256={n: C.sha(C.HERE / n) for n in ['apure_c3_prediction.py', 'acommon.py']}), groups={})
    for g, (e0, e1) in GROUPS.items():
        dmean = float(np.mean([de_groot_gebhard(e0), de_groot_gebhard(e1)]))
        d_lo, d_hi = max(dmean - 1.64 * SD_MM, 1.5), dmean + 1.64 * SD_MM
        rows = {}
        for Z in Z_MM:
            per_mm = F_PX * K_LB / (Z * C.D_SRC)
            s_med, s_lo, s_hi = dmean * per_mm, d_lo * per_mm, d_hi * per_mm
            pred = {}
            for m in ('3DV H0', '3DV H1', '3DV MH', 'PuRe any'):
                b = np.array(curves['sweep'][m]['b']); ss = np.clip(np.random.default_rng(0).normal(dmean, SD_MM, 20000), 1.5, 9) * per_mm
                pred[m] = dict(p_at_median=round(100 * float(C.predict_curve(b, np.log2([s_med]), 2)[0]), 1),
                               p_mean_over_group=round(100 * float(C.predict_curve(b, np.log2(ss), 2).mean()), 1),
                               share_s_above_support=round(100 * float((ss > sup_hi).mean()), 1))
            rows[f'Z={Z:g}mm'] = dict(px_per_mm=F_PX / Z, pupil_px_median=dmean * F_PX / Z, s_median=s_med, s_p5_p95=[s_lo, s_hi],
                                      in_H0_I90_share=round(100 * float(np.mean((np.clip(np.random.default_rng(1).normal(dmean, SD_MM, 20000), 1.5, 9) * per_mm >= curves['sweep']['3DV H0']['interval90']['s_lo'])
                                                                                  & (np.clip(np.random.default_rng(1).normal(dmean, SD_MM, 20000), 1.5, 9) * per_mm <= curves['sweep']['3DV H0']['interval90']['s_hi']))), 1),
                                      predicted_M1=pred)
        out['groups'][g] = dict(illuminance_lux=[e0, e1], D_mean_mm=dmean, D_p5_p95_mm=[d_lo, d_hi], by_Z=rows)
    lo = out['groups']['low_light_IDs_1-5']['by_Z']['Z=30mm']['s_median']; hi = out['groups']['high_light_IDs_6-10']['by_Z']['Z=30mm']['s_median']
    out['predictions'] = {
        'P1_scale_range': 'Pooled annotated s (major axis) lies mainly in 0.4-1.7; group medians 0.7-1.25 (Z 25-35 mm). Fewer than 3 IDs are expected to have a median s < 0.6, so the draft\'s mismatch stratum is expected to be (near) empty and Y1 "not testable".',
        'P2_illumination': f'Median annotated s is larger in the low-light IDs (1-5) than in the high-light IDs (6-10); predicted ratio {lo / hi:.2f} at equal Z.',
        'P3_within_ID_range': 'Within an ID the physiological range is narrow (evoked dilation ~0.1-0.5 mm on a ~3-4 mm pupil): p5-p95 span of s expected 1.1-1.4x, so the within-recording C2 test (Z1 with ID fixed effects) is expected to be weak.',
        'P4_reliability': 'Because most s fall inside or just above the 3DeepVOG H0 >=90% interval [0.41, 1.07], H0 M1 on APURE is predicted to be roughly 82-93% (group means over Z 25-35 mm) and any size dependence to come from the large-pupil end (low-light IDs, s > 1.07); MH-Canon v1.0 only enlarges, so it is not expected to remove a large-end dependence. These are model extrapolations; s > 1.25 is outside the sweep support.'}
    C.dump(C.RES / 'apure_protocol' / 'c3_prediction.json', out)
    for g, r in out['groups'].items():
        print(g, 'D mean %.2f mm' % r['D_mean_mm'], 'p5-p95', [round(x, 2) for x in r['D_p5_p95_mm']])
        for z, q in r['by_Z'].items(): print('  ', z, 'px/mm %.1f' % q['px_per_mm'], 'pupil px %.0f' % q['pupil_px_median'], 's med %.2f' % q['s_median'], 's p5-p95', [round(x, 2) for x in q['s_p5_p95']], 'in H0 I90 %', q['in_H0_I90_share'], {m: v['p_mean_over_group'] for m, v in q['predicted_M1'].items()})
    print(json.dumps(out['predictions'], indent=1))


if __name__ == '__main__':
    main()
