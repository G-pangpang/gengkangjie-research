| ID | Timing | Data | Comparison | Effect (95% CI) | Direction | Test | p (raw / Holm) | Criterion met |
|---|---|---|---|---|---|---|---|---|
| H1 | A | IRE test | TTS vs CondSeg-style (primary) | -19.2 (-28.9, -9.5) | 6/6 subjects, 3/3 seeds | Wilcoxon, one-sided, subjects | 0.016 / 0.062 | yes |
| H2 | A | IRE test | TTS vs synthetic occlusion | -3.6 (-6.9, -0.4) | 6/6 subjects, 3/3 seeds | Wilcoxon, one-sided, subjects | 0.016 / 0.062 | yes |
| H3 | A | IRE test | TTS vs EllSeg released | -2.9 (-4.7, -1.1) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.062 | yes |
| H4 | A | IRE test | EllSeg + TTS vs EllSeg clean | -4.2 (-7.2, -1.2) | 5/6 subjects, 3/3 seeds | Wilcoxon, one-sided, subjects | 0.031 / 0.062 | yes |
| H5 (3-6) | A | IRE test, deep | coupling lowers deep error (secondary) | -1.2 (-3.1, +0.7) | 4/6 subjects, 3/3 seeds | Wilcoxon, one-sided, subjects | 0.109 / 0.312 | yes |
| H5 (7-15) | A | IRE test, deep | coupling lowers deep error (secondary) | -1.7 (-3.9, +0.4) | 5/6 subjects, 3/3 seeds | Wilcoxon, one-sided, subjects | 0.078 / 0.312 | yes |
| H6 (3-6) | A | IRE test, deep | TTS deep error below synthetic | -6.4 (-10.3, -2.5) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.125 | yes |
| H6 (7-15) | A | IRE test, deep | TTS deep error below synthetic | -5.6 (-8.3, -2.9) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.125 | yes |
| H6 (3-6) | A | IRE test, deep | TTS deep error below EllSeg released | -5.5 (-9.3, -1.7) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.125 | yes |
| H6 (7-15) | A | IRE test, deep | TTS deep error below EllSeg released | -8.1 (-15.9, -0.4) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.125 | yes |
| H7 (3-6) | A | IRE test, deep | removing L_vis lowers deep error | -1.3 (-2.9, +0.4) | 4/6 subjects, 3/3 seeds | Wilcoxon, one-sided, subjects | 0.078 / 0.312 | yes |
| H7 (7-15) | A | IRE test, deep | removing L_vis lowers deep error | -1.9 (-5.3, +1.4) | 4/6 subjects, 3/3 seeds | Wilcoxon, one-sided, subjects | 0.156 / 0.312 | yes |
| B1 | B | IRE test | TTS vs PuRe, diameter | -26.9 (-41.5, -12.2) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.031 | yes |
| B2 | B | IRE test | TTS vs PuRe, C5 | +39.3 (+15.3, +63.2) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.031 | yes |
| D1 | B | IRE test, blinks | padding: TTS below PuRe and labels | – | 1 vs > 10 and 2 frames | criterion only | – / – | yes |
| D2 | B | IRE test, blinks | error at d = 1-3, TTS vs PuRe | -16.8 (-21.8, -11.7) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.031 | yes |
| D2 | B | IRE test, blinks | error at d = 1-3, TTS vs labels | -14.8 (-19.7, -9.9) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.031 | yes |
| K1 | C | DK-Occ | TTS vs CondSeg-style (primary) | -5.7 (-8.3, -3.0) | 65/95 units, 3/3 seeds | Wilcoxon, one-sided, units | 2×10⁻5 / 8×10⁻5 | yes |
| K2 | C | DK-Occ | TTS vs label-trained | -18.8 (-21.6, -16.0) | 86/95 units, 3/3 seeds | Wilcoxon, one-sided, units | 2×10⁻14 / 8×10⁻14 | yes |
| K3 | C | DK-Occ | TTS vs synthetic occlusion | -0.9 (-2.9, +1.2) | 58/95 units, 2/3 seeds | Wilcoxon, one-sided, units | 0.073 / 0.218 | no |
| K4 | C | DK-Occ | TTS vs EllSeg released | +2.1 (-0.3, +4.5) | 53/95 units | Wilcoxon, one-sided, units | 0.784 / 0.784 | no |
| K5 | C | DK-Occ | EllSeg + TTS vs EllSeg clean | +0.3 (-2.2, +2.8) | 61/95 units, 1/3 seeds | Wilcoxon, one-sided, units | 0.217 / 0.434 | no |
| K6 | C | DK-Occ | TTS overestimates small pupils | -0.69 (-0.78, -0.59) | 95 units | Spearman, units | 6×10⁻15 / – | yes |
| K7 | C | DK-Occ | clean C5 not below label-trained | +13.7 (+10.2, +17.2) | 82/109 units | Wilcoxon, one-sided, units | 6×10⁻13 / – | yes |
| B3 | B | DK-Occ | TTS vs PuRe, diameter | -17.5 (-20.6, -14.4) | 82/95 units | Wilcoxon, one-sided, units | 8×10⁻14 / – | yes |
| L1 | R | composites | TTS vs CondSeg-style | -20.2 (-24.0, -16.5) | 6/6 subjects, 3/3 seeds | Wilcoxon, one-sided, subjects | 0.016 / 0.062 | yes |
| L2 | R | composites | TTS vs perfect visible-region fit | -31.8 (-36.8, -26.9) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.062 | yes |
| L4 | R | composites | TTS vs subject size prior | -5.4 (-11.0, +0.2) | 5/6 subjects | Wilcoxon, one-sided, subjects | 0.047 / 0.094 | yes |
| L5 | R | composites | TTS vs synthetic occlusion | +2.0 (-0.0, +4.1) | 0/6 subjects, 0/3 seeds | Wilcoxon, one-sided, subjects | 1.000 / 1.000 | no |
| L3 | R | composites | TTS signed bias within +-5% | -5.1 |  | criterion only | – / – | no |
| H2b | R | IRE test | TTS vs real-lid paste | -4.6 (-7.9, -1.2) | 6/6 subjects, 3/3 seeds | Wilcoxon, one-sided, subjects | 0.016 / – | yes |
| P1 | R | IRE test | TTS vs subject size prior | -5.6 (-9.3, -1.9) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.047 | yes |
| P1 | R | IRE test | TTS vs training-set size prior | -9.2 (-19.3, +0.8) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.047 | yes |
| P1 | R | IRE test | TTS vs visible-arc circle fit | -7.5 (-11.9, -3.2) | 6/6 subjects | Wilcoxon, one-sided, subjects | 0.016 / 0.047 | yes |
| S1 | R | IRE test, scaled | overestimate grows on occluded but not clean frames | – | s = 0.65: +3.6 vs +2.6%; s = 0.5: +19.4 vs +33.4% | criterion only | – / – | no |