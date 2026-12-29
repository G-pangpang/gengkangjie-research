# Revision plan (2026-11-07)

The paper is edited once, after all analyses are done.

Pre-registration for every new analysis that touches TEST or DK-Occ data: `revision_prereg.json`. It is written before any of those analyses run.
All of these analyses follow the main TEST evaluation (2026-11-06), so the paper labels them post hoc relative to it. They are pre-specified relative to their own execution.

## Constraints kept

- No model, threshold or hyperparameter is chosen on TEST or DK-Occ. All development happens on VAL subjects (5, 10, 18).
- The frozen models and checkpoints of `final_freeze.json` are not changed. New arms are additional runs with their own tags.
- Re-scoring saved predictions, and re-running deterministic inference of frozen models, is allowed.
- Raw data (F:\瞳孔数据集 and data/cache/IREye4Task*) is read only.

## Work items

| ID | Point | Work | Type |
|---|---|---|---|
| A1 | Shared temporal reference assumption; need an independent reference | Lid-transplant benchmark (LTB): the lid region of a real occluded frame t is pasted onto its clean neighbour t' (±2 frames). The full pupil of the composite is exactly the label of t', with no temporal assumption. Developed on VAL, run once on TEST. | new inference |
| A1b | Area-equivalent diameter changes with viewing angle | Re-score with the major axis 2a (invariant to foreshortening of a circular pupil) | re-score |
| A2 | Centre "cap" not proven; noise floor not matched | Reference-difference distributions by gap, lid phase (closing/opening), eye-motion magnitude; deep-reference noise floor matched to real episode length and position | labels only |
| A3 | Novelty wording; CondSeg/EllSeg mis-described | Text only (CondSeg needs no explicit full-ellipse supervision; EllSeg targets full ellipses and occlusion robustness) | writing |
| B1 | 2/3 rule is not a statistical test; n = 6 subjects | Per-subject paired differences, subject-level 95% CI (t and bootstrap), exact sign and Wilcoxon tests, Holm within families, hierarchical bootstrap (subject → episode → frame), seed vs subject variance | re-score |
| B2 | Pre-registration timeline; prior use of state-0 frames | Timeline from logs, file times and hashes; explicit statement of what earlier work used and what was inherited | audit |
| B3 | Seed SD is not population uncertainty; Figs 4, 6 and 7 lack subject-level intervals | Subject-level intervals and n in tables and figures | re-score |
| C1 | CondSeg-style is a principle reimplementation; Fig. 3b IoU may include motion error | Motion-compensated IoU (align by the visible lower pupil boundary) and a matched control (clean frames during lid motion) | labels only |
| C2 | Synthetic occlusion is band remapping only | New arm `paste`: real lid patches from other occluded frames of the same training subject are pasted onto clean training frames (no video needed, exact target). 3 seeds. | training |
| C3 | EllSeg fine-tuning may be under-tuned | Learning-rate check on VAL (3e-5, 3e-4 vs 1e-4) for seed 0; retrain seeds 1–2 only if VAL improves by ≥ 1 score point | training |
| C4 | Need size-prior baselines | Constant training median; subject median of clean labels (offline); iris ratio; visible-arc circle fit; perfect-modal fit (on LTB) | re-score |
| C5 | Classical detector miss penalty | Report the penalty (miss = (−1000, −1000, d = 2 px)) explicitly; separate coverage, error on detected frames and closed-eye false positives; add DK-Occ classical table (S3) | re-score |
| C6 | DK-Occ unit identity; pilot overlap; K1 sensitivity | Unit = recording group × subject index; identities across groups are undocumented. Pilot persons SA_10 and R_1 still have other recordings in the test units, so K1–K7 are recomputed without them. | re-score |
| C7 | Small-pupil confound with SA group; mathematical coupling | Within-group correlations, absolute px error, size measure from frames disjoint from the references, size-matched comparison; causal test by controlled down-scaling of IRE frames (VAL development, TEST once) | re-score + inference |
| C8 | Downstream measurement value | Task-evoked pupil responses on the six TEST subjects: label pipeline vs TTS pipeline vs PuRe pipeline (missingness, agreement, load effects, split-half reliability) | new inference |
| C9 | Uncertainty vs simple occlusion ranking; per-subject curves; condition-wise rejection | Re-score: compare with occlusion-category ranking; per-subject risk–coverage; rejected frames by task condition | re-score |
| D | Draft hygiene and number checks (29.8 pooled vs subject mean; 34.7 vs 34.6; padding definition; d = 1–3 aggregation; 65 ms accounting; Table S3; "subject units") | Recompute from source files; fix text | re-score + writing |
| R | Reproducibility | Release folder: code snapshot, environment, split and frame lists, configs, checkpoint hashes, pre-registration files with hashes, predictions, table/figure scripts, timeline | packaging |

## Budget and stop conditions (GPU: one RTX 5070)

| Item | Runs | Estimated time | Stop / decision rule |
|---|---|---|---|
| C2 `paste` arm | 3 seeds × 30k steps | ≈ 0.6 h each, ≈ 2 h total | Stop on non-finite loss. One fixed setting (p = 0.5, the same as the band-remap arm); no search. Checkpoint rule unchanged (VAL score). |
| C3 EllSeg LR check | seed 0, two variants, two LRs, 6k steps | ≈ 0.4 h each, ≈ 1.6 h | Adopt a new LR only if the VAL score improves by ≥ 1.0 over the frozen 1e-4 run. Otherwise report that the frozen setting is adequate. |
| C3 follow-up (conditional) | ≤ 4 runs | ≤ 1.6 h | Only if the rule above triggers |
| A1, C7, C8 inference | frozen models | ≈ 2 h total, plus CPU decoding | — |
| **Cap** | | **8 GPU hours** | Anything beyond this needs a new decision. |

If a training step exceeds 0.5 s/it (memory spill), the run is stopped and restarted with a smaller evaluation batch.
