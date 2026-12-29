# Eighth revision: end-to-end closed-eye detection (written before any of these analyses was run)

Written 2026-12-24. Internal, time-stamped local file; not a public registration. The SHA-256 is stored in `revision8_plan.sha256` before the first inference. Amendments are appended with their time; the original text is not edited. All analyses are post hoc and exploratory: no pass/fail criterion, all outcomes are reported whatever they are.

## What was known when this plan was written

- All results of manuscript v4 (BRM version). In the blink and task analyses, closed-eye frames came from the labels (states 1-4). PuRe reports a pupil on 97.5% of closed-eye frames.
- The networks have a pupil-presence output trained with BCE. Its behaviour on validation or test frames had not been looked at for this plan.

No training or fine-tuning. Frozen weights `tts_s0..s2`. Closed = states 1-4; predicted closed = presence probability < threshold.

## Threshold

Fixed on the validation subjects (5, 10, 18; blink frame cache): the value in {0.05, 0.10, ..., 0.95} that maximises balanced accuracy (closed vs state 0/5), averaged over subjects and seeds; one value for all seeds; ties go to the value closest to 0.5. The threshold 0.5 is reported as well. The test subjects are not used for the choice.

## R8-A. Detection on the full test recordings (every labelled row, six test subjects)

Per subject, seed mean, then macro with 95% t interval: share of closed-eye frames on which a pupil is reported (missed closures); share of non-closed frames flagged as closed, overall and for clean, near-lid, lid-contact and heavily occluded frames; AUC. PuRe (detection failure = closed) on the same rows from the saved predictions. Released EllSeg weights (no pupil found = closed) on the rows for which predictions were saved (task blocks +-60 rows); TTS is repeated on those rows for the comparison.

## R8-B. Blink margin anchored on predicted closure (test blink cache, 1,430 episodes)

d' = distance in frames to the nearest frame predicted closed (same subject, within the cached rows). Scored: rows of the episodes with a finite reference that are not predicted closed, including truly closed frames that the model missed (their reference is the same interpolation). Outcomes: (1) share of episodes with at least one frame predicted closed; (2) subject-averaged median diameter error by d' = 1..10 and the required padding by the rule of the manuscript (<= 5% at every d' > p, up to 10); (3) for paddings of 1 and 2 frames, the median error and the share of errors > 10% among the rows kept inside the episodes, against the same quantities with label-based closure.

## R8-C. Task pipeline without labels (six test recordings)

Same pipeline, blocks and outcomes as `rev3_downstream.py` (removed share of task samples, bias and limits of agreement of the block responses against the label pipeline, load effects, split-half reliability). New pipelines: TTS with predicted closure and paddings of 1 and 2 frames; PuRe with its own detection failures and a padding of 6 frames. Reproduction check: TTS diameters must match the saved predictions (max |d log d| < 1e-3 per seed), and the label-based pipelines must reproduce the saved removed shares.

## Amendment 1 (2026-12-24 16:08, written after the results of R8-A to R8-C were known)

1. Reproduction. The criterion max |d log d| < 1e-3 was not met: the largest deviation from the archived predictions was 0.039 (diameter 3.9%). The archived predictions were computed in bfloat16 with TF32 convolutions, whose rounding depends on the batch size; the rerun used batches of 128. The distribution of the deviations is reported. Diameters in R8-C are the archived ones; R8-B uses the rerun diameters, whose label-based curve is compared with main-text Table 7.
2. R8-D (new, exploratory). EllSeg fine-tuned with TTS (seed 0) finds a pupil on most closed-eye frames, so it needs a closure signal. The combination used by the inference tool, diameters from EllSeg + TTS (seed 0) and closure from the presence output of the TTS U-Net (seed 0) with the threshold already fixed, is run through R8-B and R8-C from the saved EllSeg + TTS predictions.
3. R8-E (new, exploratory). False closures on the third device: share of the 2,375 annotated SE-Occ frames (every one has an annotated pupil) that the presence output flags as closed, by occluded fraction (< 0.25, 0.25-0.5, 0.5-0.8, >= 0.8), three seeds, threshold unchanged.
All outcomes are reported.
