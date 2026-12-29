@@ S4
| Test | Difference | S3 | S6 | S9 | S12 | S16 | S19 | Mean (95% CI) |
|---|---|---|---|---|---|---|---|---|
| H1 | TTS − CondSeg-style | -20.2 | -18.8 | -4.4 | -14.3 | -29.7 | -27.8 | -19.2 (-28.9, -9.5) |
| H1, C5 | TTS − CondSeg-style (C5, pp) | +37.0 | +6.2 | +4.2 | +51.4 | +57.8 | +51.6 | +34.7 (+9.7, +59.7) |
| H2 | TTS − synthetic occlusion | -3.1 | -3.9 | -0.8 | -0.1 | -8.6 | -5.2 | -3.6 (-6.9, -0.4) |
| H3 | TTS − EllSeg released | -0.7 | -2.9 | -1.2 | -4.9 | -3.2 | -4.6 | -2.9 (-4.7, -1.1) |
| H4 | EllSeg + TTS − EllSeg clean | -2.6 | -5.2 | +0.4 | -5.0 | -8.1 | -4.7 | -4.2 (-7.2, -1.2) |
| H2b | TTS − real-lid paste | -1.7 | -5.3 | -1.5 | -2.8 | -9.7 | -6.4 | -4.6 (-7.9, -1.2) |
| B1 | TTS − PuRe | -30.6 | -35.9 | -0.3 | -25.9 | -39.9 | -28.7 | -26.9 (-41.5, -12.2) |
| P1 | TTS − subject size prior | -0.5 | -2.7 | -5.4 | -9.2 | -9.3 | -6.4 | -5.6 (-9.3, -1.9) |
| L1 | composites: TTS − CondSeg-style | -18.8 | -19.3 | -22.9 | -14.3 | -24.3 | -21.8 | -20.2 (-24.0, -16.5) |
| L4 | composites: TTS − subject size prior | -10.4 | -7.2 | -8.1 | +3.8 | -8.5 | -1.8 | -5.4 (-11.0, +0.2) |
| L5 | composites: TTS − synthetic occlusion | +2.5 | +2.4 | +1.1 | +5.6 | +0.2 | +0.5 | +2.0 (-0.0, +4.1) |

@@ S5
| Gap | Pairs | n | Centre change, median (px) | Centre within 5 px (%) | Diameter change, median (%) | Diameter change, 90th pct (%) |
|---|---|---|---|---|---|---|
| 1 | all clean pairs | 234,199 | 0.81 | 93.3 | 0.70 | 2.27 |
| 1 | lid still | 159,310 | 0.69 | 97.4 | 0.63 | 1.84 |
| 1 | lid closing | 34,090 | 1.43 | 81.3 | 0.95 | 3.42 |
| 1 | lid opening | 40,799 | 1.16 | 87.2 | 0.87 | 3.14 |
| 1 | next to an occlusion episode | 14,320 | 1.36 | 88.7 | 0.92 | 3.30 |
| 1 | next to an episode, lid closing | 4,589 | 1.80 | 82.7 | 1.05 | 3.79 |
| 1 | next to an episode, lid opening | 5,588 | 1.34 | 90.1 | 0.95 | 3.26 |
| 2 | all clean pairs | 232,154 | 1.03 | 88.2 | 0.81 | 2.64 |
| 2 | lid still | 140,858 | 0.82 | 95.6 | 0.71 | 2.03 |
| 2 | lid closing | 39,988 | 2.01 | 72.0 | 1.08 | 3.89 |
| 2 | lid opening | 51,308 | 1.52 | 80.5 | 0.97 | 3.53 |
| 2 | next to an occlusion episode | 14,436 | 1.86 | 81.1 | 1.10 | 3.79 |
| 2 | next to an episode, lid closing | 4,845 | 2.38 | 74.1 | 1.20 | 4.20 |
| 2 | next to an episode, lid opening | 6,297 | 1.88 | 82.1 | 1.16 | 3.90 |

@@ S6
| Time (file written) | Event | Data seen at that point | File | SHA-256 (first 12) |
|---|---|---|---|---|
| 2026-11-04 18:05:12 | Pre-study label audit: diameter bias of state-5 labels vs neighbouring clean labels; arc-fit geometry | labels of all 20 subjects (incl. TEST); no images, no models | geometry_pilot.json | 9d6f82f72c2f |
| 2026-11-04 18:08:03 | Pre-study label audit: counts of state-5 and lid-contact frames per subject | labels of all 20 subjects (incl. TEST); no images, no models | scope.json | e62c895c8f39 |
| 2026-11-04 18:14:43 | Pre-study model pilot (EllSeg released weights, earlier network) on occluded frames | non-TEST subjects only (TEST never loaded) | pilot_models.json | 54c02828a888 |
| 2026-11-04 18:19:53 | Subject split fixed and frame cache built (TEST 3,6,9,12,16,19; VAL 5,10,18). No model run. | labels and images of all 18 subjects decoded; no inference | manifest.json | 18c97bdb9f9b |
| 2026-11-04 19:47:29 | Training protocol and VAL gates frozen before training | none | protocol.json | 400314010df9 |
| 2026-11-05 06:56:26 | Wave 1 training (5 arms x 3 seeds) on TRAIN, checkpoints chosen on VAL | TRAIN, VAL | train_wave1.log | 2310f807ca3d |
| 2026-11-05 09:47:20 | Gate G1 decided on VAL | VAL | decision_wave1.json | 1d6127f5e403 |
| 2026-11-05 10:28:01 | Wave 2b arms decided (synthetic occlusion, EllSeg) | VAL | decision_wave2b.json | c3543caca6fb |
| 2026-11-05 23:53:49 | Wave 2b training finished | TRAIN, VAL | train_wave2b.log | 02da78e0cce9 |
| 2026-11-06 00:16:47 | Deep-occlusion analysis on VAL (motivated H7) | VAL | deep_eval_val.json | 3ebacd80a2b6 |
| 2026-11-06 00:25:11 | Main TEST hypotheses H1-H7 written (H7 added after the VAL deep-occlusion analysis) | no test image passed to a model; test-subject labels audited earlier (first rows) | test_hypotheses.json | 8c07e9ab53f9 |
| 2026-11-06 00:25:13 | Freeze: 30 runs, checkpoint rule, code and weight hashes | no test image passed to a model; test-subject labels audited earlier (first rows) | final_freeze.json | 70a68ec60a02 |
| 2026-11-06 01:15:52 | One-shot TEST evaluation (near-occlusion reference) | TEST | test_results.json | 044c8acecb64 |
| 2026-11-06 02:04:00 | Deep-occlusion TEST evaluation | TEST | deep_eval_test.json | 393f91cb428d |
| 2026-11-06 02:14:54 | H1-H7 decisions written | TEST results | test_report.md | 0a2869bf4312 |
| 2026-11-06 10:03:23 | DK-Occ hypotheses K1-K7 written (after two pilot recordings, before DK-Occ inference) | two DK pilot recordings | dkocc_hypotheses.json | 66fdcbe80643 |
| 2026-11-06 16:40:39 | One-shot DK-Occ evaluation (restarted after two power losses without a results file; deterministic) | DK-Occ | dkocc_results.json | d3c67e61a893 |
| 2026-11-06 20:16:54 | Classical-detector hypotheses B1-B3 written (after the main TEST results were known) | TEST results known | classical_prereg.json | 891ccbab167c |
| 2026-11-06 20:18:26 | Classical detectors: input scale chosen on VAL | VAL | classical_val.json | ce3628c5f89c |
| 2026-11-06 20:20:45 | Classical detectors evaluated on TEST once | TEST | classical_results.json | 44485c799987 |
| 2026-11-06 21:46:06 | Blink-analysis hypotheses D1-D2 written (after the main TEST results were known; developed on VAL) | TEST results known | blink_prereg.json | ce0f694fce2c |
| 2026-11-06 22:42:06 | Blink analysis on TEST once | TEST | test_results.json | 84f100177eb2 |
| 2026-11-06 23:50:24 | Uncertainty analysis on saved TEST predictions (descriptive) | TEST predictions | uncertainty_test.json | a8be80274523 |
| 2026-11-08 01:28:56 | Revision analyses pre-specified (post hoc relative to all TEST evaluations above); amendments logged inside | TEST and DK-Occ results known | revision_prereg.json | 3cc8ef4dcba0 |
| 2026-11-08 10:18:52 | Summary of the frozen TTS + synthetic arm across references (NOT pre-specified; saved results only, no inference) | all TEST, composite and DK-Occ results known | tts_synth_descriptive.json | 39ef97d381c5 |
| 2026-11-08 12:50:38 | Second revision: analysis plan R2-A to R2-G written before these analyses (no training, no inference on test images) | all earlier results known | revision2_plan.md | 2bad8508cc94 |
| 2026-11-08 12:52:35 | R2-A: eye-motion compensation of the visibility assumption (validation subjects, labels only) | VAL labels | motion.json | 9f9928039453 |
| 2026-11-08 13:04:17 | R2-B to R2-F: subject-level task rejection, registered-test summary, blink accounting, downstream agreement, DK-Occ identity clusters (saved results only) | saved TEST and DK-Occ results | registered_tests.json | 137ff69f06bd |
| 2026-11-08 13:30:23 | Swift-Eye test data downloaded (user approval); provenance and label-only audit | labels of all 48 users; 8 annotated images; no model | swifteye_provenance.md | 741ceceda7d0 |
| 2026-11-08 13:38:38 | SE-Occ hypotheses E0-E9 and fixed preprocessing written (third device) | labels only; no model run on these data | swifteye_hypotheses.json | ec72425c709b |
| 2026-11-08 13:39:09 | SE-Occ frame cache built (labels and images; no model) | labels and images | manifest.json | ffcc62943a9a |
| 2026-11-08 13:43:21 | One-shot SE-Occ evaluation of all frozen models, paste arm, EllSeg released and classical detectors | SE-Occ | se_results.json | 8c5978cea305 |
| 2026-11-08 13:43:36 | SE-Occ decisions E0-E9 and registered subsets | SE-Occ results | se_report.json | 355212bad7ca |
| 2026-11-08 13:44:27 | SE-Occ post hoc: open vs heavy by pupil size, centre offsets, EllSeg + TTS vs EllSeg clean (NOT pre-registered; saved predictions only) | SE-Occ results | se_posthoc.json | f5a5a9124874 |

**Prior use of data.** Before this study, earlier experiments in the same project used unoccluded (state-0) IREye4Task frames of all subjects, including the six test subjects. The present networks are initialised from ImageNet weights only (no weights from that work); the backbone family (ResNet-34 U-Net, 320x240 input) and the optimiser settings were carried over from that work. A label-only audit before the study (occlusion_audit_20261104) computed occlusion counts and the diameter bias of state-5 labels over all 20 subjects, including the test subjects; it motivated the study. No image of an occluded test frame was passed to any model, and no model, threshold or hyperparameter was chosen using test-subject data, before the one-shot TEST evaluation.

@@ S7
| Frames | n | No compensation | Translation ±6 px | ±12 px | ±20 px | ±20 px and scale 0.85–1.15 | Iris-based translation | Best shift on the edge (±6 / ±12 / ±20 px) |
|---|---|---|---|---|---|---|---|---|
| Control: clean frame vs clean neighbour | 1,191 | 0.96 / 2.8% | 0.97 / 1.0% | 0.97 / 0.3% | 0.97 / 0.1% | 0.97 / 0.1% | 0.94 / 0.3% | 6% / 2% / 1% |
| Lid-contact | 1,200 | 0.88 / 14.6% | 0.93 / 7.6% | 0.93 / 4.0% | 0.93 / 1.8% | 0.95 / 1.8% | 0.87 / 6.1% | 31% / 15% / 7% |
| Heavily occluded | 556 | 0.69 / 51.8% | 0.81 / 27.9% | 0.84 / 21.4% | 0.84 / 15.6% | 0.87 / 12.8% | 0.68 / 54.5% | 55% / 31% / 17% |

@@ S8
| Task type | S3 | S6 | S9 | S12 | S16 | S19 | Mean (95% CI) |
|---|---|---|---|---|---|---|---|
| cognitive | 17.4 (220) | 22.0 (197) | 21.9 (183) | 25.1 (260) | 24.3 (311) | 22.1 (113) | 22.1 (19.3, 25.0) |
| perceptual (search) | 34.2 (117) | 37.2 (26) | 12.5 (40) | 30.1 (103) | 29.4 (51) | 33.3 (20) | 29.5 (20.2, 38.7) |
| physical (walking) | 15.7 (108) | 20.5 (91) | – (9) | 14.6 (114) | 13.9 (156) | 16.4 (148) | 16.2 (13.0, 19.4) |
| communication | 18.4 (431) | 19.2 (201) | 17.2 (58) | 19.4 (222) | 21.2 (475) | 23.2 (142) | 19.8 (17.5, 22.0) |

@@ S10
| Test | Units: in direction | Units: mean difference (95% CI) | Clusters: in direction | Clusters: mean difference (95% CI) | Clusters: Wilcoxon p (Holm) |
|---|---|---|---|---|---|
| K1 | 65/95 | -5.7 (-8.3, -3.0) | 35/38 | -5.9 (-7.8, -4.0) | 5.4e-09 (2.16e-08) |
| K2 | 86/95 | -18.8 (-21.6, -16.0) | 38/38 | -19.4 (-21.6, -17.2) | 3.6e-12 (1.82e-11) |
| K3 | 58/95 | -0.9 (-2.9, +1.2) | 22/38 | -1.0 (-2.6, +0.6) | 0.17 (0.514) |
| K4 | 53/95 | +2.1 (-0.3, +4.5) | 10/38 | +1.9 (+0.3, +3.6) | 0.99 (1) |
| K5 | 61/95 | +0.3 (-2.2, +2.8) | 16/38 | +0.5 (-1.2, +2.3) | 0.51 (1) |
| K7 | 82/109 | +13.7 (+10.2, +17.2) | 37/39 | +13.8 (+11.3, +16.2) | 1.3e-11 |
| B3 | 82/95 | -17.5 (-20.6, -14.4) | 38/38 | -17.3 (-19.1, -15.6) | 3.6e-12 |

K6: Spearman ρ = -0.69 over 95 units; 95% cluster-bootstrap interval -0.78 to -0.59 over 38 clusters.

@@ S11
| Subject | Non-closed rows | Closed runs | Qualifying blink episodes | Rows kept by 17 ms but not 100 ms padding | % of non-closed rows | ms per closed run |
|---|---|---|---|---|---|---|
| 3 | 52,224 | 199 | 190 | 1,969 | 3.8 | 165 |
| 6 | 47,546 | 168 | 150 | 1,667 | 3.5 | 165 |
| 9 | 22,205 | 64 | 57 | 592 | 2.7 | 154 |
| 12 | 48,842 | 402 | 385 | 3,986 | 8.2 | 165 |
| 16 | 42,268 | 499 | 438 | 4,956 | 11.7 | 166 |
| 19 | 52,568 | 234 | 210 | 2,191 | 4.2 | 156 |
| Mean | | 1566 (total) | 1430 (total) | | 5.7 | 162 |

@@ S12
| Pipeline | Bias (points) | 95% limits of agreement | Within-cell r | Raw r | Load-effect difference, range over subjects (points) |
|---|---|---|---|---|---|
| TTS, 17 ms padding | -0.04 | -3.3 to +3.2 | 0.97 | 0.98 | -1.7 to +1.6 |
| TTS, 100 ms padding | -0.08 | -2.6 to +2.4 | 0.98 | 0.99 | -0.9 to +1.4 |
| PuRe, 100 ms padding | -0.15 | -5.5 to +5.2 | 0.92 | 0.96 | -4.0 to +3.8 |

Within-cell standard deviation of label-pipeline block responses: 6.2 points (353 blocks).

@@ T8
| Method | Heavy: diameter error | Heavy: signed bias | Heavy: C10 | Heavy: vertical offset (px) | Occlusion ≥ 0.8: diameter error | Open: diameter error | Open: C5 |
|---|---|---|---|---|---|---|---|
| Label-trained | 24.4 | -23.3 | 8.2 | +33.9 | 31.6 | 7.3 | 52.9 |
| CondSeg-style | 16.7 | -10.4 | 19.8 | +22.8 | 24.1 | 17.6 | 61.0 |
| PuRe | 32.8 | -16.0 | 10.3 | +83.4 | 33.0 | 10.6 | 56.0 |
| Synthetic occlusion | 11.6 | -7.8 | 27.9 | +26.0 | 17.3 | 5.1 | 45.1 |
| Real-lid paste | 12.3 | -0.1 | 31.8 | +18.6 | 15.0 | 9.0 | 34.3 |
| EllSeg, released weights | 12.2 | -9.5 | 85.0 | +1.8 | 18.5 | 4.2 | 96.5 |
| EllSeg, fine-tuned clean | 13.7 | -12.5 | 83.3 | +1.9 | 19.3 | 3.8 | 96.3 |
| EllSeg, fine-tuned + TTS | 10.5 | -0.4 | 81.9 | -0.3 | 12.4 | 3.5 | 96.2 |
| TTS without L_vis | 15.0 | +12.5 | 57.9 | +11.3 | 16.2 | 6.4 | 70.2 |
| TTS + synthetic | 11.1 | +1.3 | 40.8 | +22.1 | 12.8 | 5.4 | 38.7 |
| **TTS** | 10.2 | +2.5 | 44.5 | +21.2 | 11.6 | 5.4 | 49.1 |

@@ T7E
| E1 | T | SE-Occ | TTS vs CondSeg-style (primary) | -6.5 (-9.0, -3.9) | 34/46 users, 3/3 | 6×10⁻6 / 2×10⁻5 | yes |
| E2 | T | SE-Occ | TTS vs label-trained | -14.2 (-17.5, -10.9) | 41/46 users, 3/3 | 3×10⁻10 / 1×10⁻9 | yes |
| E3 | T | SE-Occ | TTS vs PuRe | -22.5 (-26.2, -18.9) | 45/46 users | 5×10⁻13 / 2×10⁻12 | yes |
| E5 | T | SE-Occ | TTS vs synthetic occlusion | -1.4 (-3.6, +0.7) | 29/46 users, 3/3 | 0.075 / 0.075 | no |
| E6 | T | SE-Occ | TTS vs EllSeg released | -1.9 (-3.8, -0.0) | 29/46 users | 0.010 / 0.021 | no |

@@ S13
| Subset | Users | E1: TTS vs CondSeg-style | E2: vs label-trained | E3: vs PuRe | E5: vs synthetic occlusion | E6: vs EllSeg released |
|---|---|---|---|---|---|---|
| Heavy, axes adjusted by hand (not copied) | 32 | 10.7 vs 16.5; 23/32; yes | 10.7 vs 24.5; 27/32; yes | 10.7 vs 37.1; 30/32; yes | 10.7 vs 12.2; 20/32; no | 10.7 vs 13.2; 20/32; no |
| Occlusion ≥ 0.8 | 31 | 11.6 vs 24.1; 25/31; yes | 11.6 vs 31.6; 29/31; yes | 11.6 vs 33.0; 29/31; yes | 11.6 vs 17.3; 22/31; yes | 11.6 vs 18.5; 25/31; yes |
| Partial (0.25–0.5) | 36 | 7.8 vs 9.9; 22/36; no | 7.8 vs 10.3; 23/36; no | 7.8 vs 24.3; 31/36; yes | 7.8 vs 6.5; 15/36; no | 7.8 vs 6.1; 15/36; no |

@@ S14
| Method | Open: Q1 | Q2 | Q3 | Q4 | Heavy: Q1 | Q2 | Q3 | Q4 | Vertical offset, open (px) | Vertical offset, heavy (px) |
|---|---|---|---|---|---|---|---|---|---|---|
| Label-trained | +12.6 | +8.1 | +2.8 | -0.5 | -13.2 | -21.3 | -26.9 | -32.1 | +4.4 | +33.9 |
| CondSeg-style | +25.7 | +20.7 | +14.4 | +9.3 | +0.7 | -7.5 | -15.0 | -19.8 | +2.0 | +22.8 |
| Synthetic occlusion | +8.4 | +4.4 | +1.3 | -0.5 | +2.2 | -7.3 | -10.3 | -16.1 | +6.6 | +26.0 |
| Real-lid paste | +14.1 | +9.7 | +4.5 | +1.8 | +13.7 | +2.5 | -5.4 | -11.5 | +7.6 | +18.6 |
| EllSeg, released weights | -5.2 | -3.7 | -3.7 | -2.7 | -8.6 | -8.6 | -8.5 | -12.3 | -0.1 | +1.8 |
| EllSeg, fine-tuned clean | -4.3 | -3.5 | -3.5 | -3.1 | -8.9 | -13.4 | -11.7 | -15.8 | -1.2 | +1.9 |
| EllSeg, fine-tuned + TTS | -3.5 | -3.2 | -3.2 | -2.8 | +5.5 | +0.6 | -3.3 | -4.4 | -0.9 | -0.3 |
| **TTS** | +9.0 | +3.2 | +1.1 | -0.8 | +11.2 | +2.2 | -0.6 | -3.2 | +9.9 | +21.2 |

Quartile edges of user pupil radius (open frames, 640×480 scale): 24.9, 28.3 and 31.5 px.
