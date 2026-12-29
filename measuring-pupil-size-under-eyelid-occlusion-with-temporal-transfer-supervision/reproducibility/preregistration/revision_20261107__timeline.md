# Timeline of decisions and data access

Times are local file write times, not entries in a public registry. SHA-256 hashes identify the released files; they do not by themselves prove when a file was written.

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
| 2026-11-08 13:04:17 | R2-B to R2-F: subject-level task rejection, pre-specified-test summary, blink accounting, downstream agreement, DK-Occ identity clusters (saved results only) | saved TEST and DK-Occ results | registered_tests.json | 137ff69f06bd |
| 2026-11-08 13:30:23 | Swift-Eye test data downloaded (user approval); provenance and label-only audit | labels of all 48 users; 8 annotated images; no model | swifteye_provenance.md | 741ceceda7d0 |
| 2026-11-08 13:38:38 | SE-Occ hypotheses E0-E9 and fixed preprocessing written (third device) | labels only; no model run on these data | swifteye_hypotheses.json | ec72425c709b |
| 2026-11-08 13:39:09 | SE-Occ frame cache built (labels and images; no model) | labels and images | manifest.json | ffcc62943a9a |
| 2026-11-08 13:43:21 | One-shot SE-Occ evaluation of all frozen models, paste arm, EllSeg released and classical detectors | SE-Occ | se_results.json | 8c5978cea305 |
| 2026-11-08 13:43:36 | SE-Occ decisions E0-E9 and pre-specified subsets | SE-Occ results | se_report.json | 355212bad7ca |
| 2026-11-08 13:44:27 | SE-Occ post hoc: open vs heavy by pupil size, centre offsets, EllSeg + TTS vs EllSeg clean (NOT pre-specified; saved predictions only) | SE-Occ results | se_posthoc.json | f5a5a9124874 |
| 2026-11-08 19:37:02 | Third revision: plan R3-A to R3-H with decision rules, written before these analyses (time shown: file creation; amendments 1-5 appended 19:51-21:45 with their times inside; SHA-256 of the final file) | all earlier results known; label-only depth of TTS targets; one exploratory regression on saved SE-Occ predictions | revision3_plan.md | ba6ea76e4f44 |
| 2026-11-08 19:48:33 | R3-F: count audits (SE-Occ identical axes, sample flow, frames outside task blocks) | labels and saved results | audit.json | 520b6e5c1585 |
| 2026-11-08 19:48:36 | R3-E: exact permutation Friedman test of task-type rejection | saved results | friedman_exact.json | a4b2e989c2ae |
| 2026-11-08 19:50:12 | R3-D: region overlap on SE-Occ for comparison with published Swift-Eye values (saved predictions only) | SE-Occ results | se_iou.json | 88be2421458d |
| 2026-11-08 20:59:37 | R3-B: centre-offset diagnostics, frozen U-Nets re-run on SE-Occ inputs (no outcome re-scored) | SE-Occ results | centre_diag.json | c678352396b1 |
| 2026-11-08 21:09:24 | R3-B (amendment 2): windowed centre and size readout on SE-Occ (diagnostic) | SE-Occ results | centre_window_readout.json | b6a3ebf400b2 |
| 2026-11-08 21:13:44 | R3-C: occlusion depth covered by TTS targets and synthetic arms (TRAIN labels only) | TRAIN labels | depth_coverage.json | a649f749f58b |
| 2026-11-08 21:27:56 | R3-C: synth_deep seed 0 trained on TRAIN, checkpoint on VAL (amendment 3: one seed) | TRAIN, VAL | complete.json | 364335c5091c |
| 2026-11-08 21:32:38 | R3-C: synth_deep evaluated post hoc on every reference; decision rule applied | all earlier results known | synth_deep.json | 74f414883315 |
| 2026-11-08 22:38:49 | R3-A: downstream analysis with amodal baselines on the TEST recordings (amendment 1) | TEST recordings | downstream3.json | a054fad1495e |
| 2026-11-11 10:20:10 | Fourth revision: plan R4-A (blink edge among amodal estimators), written before the analysis | all earlier results known | revision4_plan.md | 7dc3a0bcb8f9 |
| 2026-11-11 10:20:27 | R4-A: blink edge, subject-level comparison among amodal estimators (saved TEST blink predictions; no inference) | saved TEST predictions | blink_edge.json | 398be99e56b5 |

**Prior use of data.** Before this study, earlier experiments in the same project used unoccluded (state-0) IREye4Task frames of all subjects, including the six test subjects. The present networks are initialised from ImageNet weights only (no weights from that work); the backbone family (ResNet-34 U-Net, 320x240 input) and the optimiser settings were carried over from that work. A label-only audit before the study (occlusion_audit_20261104) computed occlusion counts and the diameter bias of state-5 labels over all 20 subjects, including the test subjects; it motivated the study. No image of an occluded test frame was passed to any model, and no model, threshold or hyperparameter was chosen using test-subject data, before the one-shot TEST evaluation.