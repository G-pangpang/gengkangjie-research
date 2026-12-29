# Sixth revision: analysis plan (written before any of these analyses was run)

Written 2026-12-07. Internal, time-stamped local file; not a public registration. The SHA-256 of this file is stored in `revision6_plan.sha256` before the first analysis starts. Amendments are appended at the end with their time; the original text is not edited.

## What was known when this plan was written

- All results of manuscript v5 (frozen as `submission_v1/`), including the blink analysis (Table 5) and the subject bootstrap of the padding.
- RIT-Eyes S-OpenEDS: label geometry only (pupil centre and radius distribution, frame counts per occlusion stratum, from the cache built by another project). No image was shown to any model of this study and none was inspected.
- APURE: directory structure, video container properties (400x400, 60 fps, about 16,249 frames per video). No frame was decoded and no shipped diameter was read.
- No training, fine-tuning or hyperparameter selection is part of this plan. All models are the frozen runs of `final_freeze.json` plus the paste arm and the released EllSeg weights, as in the SE-Occ evaluation.

## R6-A. Reference-free check: physiological limit on frame-to-frame diameter change (saved TEST blink predictions only)

**Rationale.** The pupil cannot change faster than its physiological limit. Peak light-reflex constriction velocity is 5.65 +- 1.17 mm/s (Bremner 2012; to be verified against the full text before citing). Mean + 3 SD = 9.2 mm/s gives at most 0.153 mm per frame at 60 Hz. The data are in pixels, so the limit is applied as a relative change under the most permissive assumption: a 2 mm pupil gives 7.7% per frame (primary threshold T1); a 4 mm pupil gives 3.8% (secondary threshold T2). A change above T1 is not physiological for any plausible pupil.

**Data.** `blink/test/preds/*.npy` and `amodal_blink/test_meta.npz` (44,371 frames, 1,430 episodes, 6 subjects). Estimators: label, pure, modal, cond, synth, ellseg_zeroshot, ellseg_clean, ellseg_tts, tts_only, tts.

**Definitions.**
- Pair: two frames of the same subject in consecutive rows (row difference 1), both with eye state 0 or 5, both with a finite diameter from the estimator, both with distance d in 1..10 to the nearest closed-eye frame, and |d_i - d_j| = 1. Pair position k = min(d_i, d_j).
- Change: |ln(D_j / D_i)|, D = estimated diameter. Violation: change > ln(1.077) (T1) or > ln(1.038) (T2).
- Rate: share of violating pairs per subject and k (subjects with >= 10 pairs), seed mean for trained arms, then subject macro.
- Noise floor of an estimator: its own rate at k = 6..9 pooled.
- Missing detections (PuRe) remove the pair; the share of removed pairs is reported.

**Outcomes.** (1) Rate at k = 1 and k = 2 under T1, all estimators, with the floor. (2) Same under T2. (3) Median change at k = 1.

**Criterion R6-A (descriptive, as in the manuscript: mean lower and at least 5 of 6 subjects).** The T1 rate of TTS at k = 1 is lower than that of each of label, pure, modal and cond. Comparisons with the other amodal estimators (synth, ellseg_zeroshot, ellseg_clean, ellseg_tts) are reported the same way without a criterion. If TTS does not meet the criterion, the analysis is reported in the supplement as it stands.

## R6-B. Bias of the temporal-transfer target (labels only)

**Rationale.** A TTS target is the label of a clean frame at most two frames away. It is an unbiased target if the pupil does not change systematically over that gap next to an occlusion.

**Data.** Labels in `test_meta.npz` (official ellipse, `clean` flag, d, row).

**Definition.** For pairs of clean frames of the same subject with row gap 1 or 2, both with d in 1..10: signed change ln(D_near / D_far) x 100, where near is the frame with the smaller d. Reported per gap for pairs whose near frame has d <= 2 (adjacent to the occlusion) and for d >= 6 (control), separately for the closing and the opening side (side from the direction in which d decreases along rows). Subject-macro median with a 95% t interval over subjects.

**Criterion R6-B.** The subject-macro median signed change next to the occlusion is within +-1% for both gaps and both sides. If it is not, the value is reported as the bound on the target bias.

## R6-C. Rendered ground truth: RIT-Eyes S-OpenEDS (one-shot inference with frozen weights)

**Data.** `<local path removed>` (24 rendered head models, 51,294 frames, 400 wide x 640 high). Ground truth: ellipse fitted to the pupil of the mask rendered without skin (`phi`), i.e. the full pupil whatever the eyelid covers. Occlusion: `occ`, the covered share of the full-pupil area.

**Fixed preprocessing.** Rows 76..475 are cropped (400 x 400, centred on the median pupil row 276 of the label geometry), the crop is padded left and right by edge replication to 533 x 400 (4:3) and resized to 320 x 240 with INTER_AREA; normalisation as in training. No other adaptation. The same pad-and-resize rule is used for APURE (R6-D).

**Frames.** Excluded: ellipse fit failed, `clipped`, full ellipse not entirely inside the 400 x 400 crop, occ >= 0.95 (no usable visible pupil), occ undefined. Strata: open (occ < 0.05), 0.05-0.25, 0.25-0.5, 0.5-0.75, 0.75-0.95. Heavy = occ >= 0.5.

**Estimators.** Every run of `final_freeze.json`, paste_s0..2, released EllSeg weights, and the classical detectors if their library can be run in the evaluation environment (otherwise omitted and stated). EllSeg-family rows are marked as in-domain: the released weights were trained on RIT-Eyes renderings, and both fine-tuned EllSeg arms start from them.

**Metrics.** Per head model (unit; strata with >= 20 frames): median signed diameter error (%), median |diameter error| (%), C5 at 640 x 480-equivalent scale; seed mean; macro over heads.

**Decision rules.**
- C0 domain check: the label-trained model (modal) has median |diameter error| <= 15% on open frames (head macro). If C0 fails, the U-Net arms are reported as outside their domain on rendered images, C1-C3 are not interpreted for them, and only EllSeg-family and classical results are described. No tuning, no fine-tuning, no second preprocessing.
- C1 modal bias grows with coverage: for modal and cond, the head-macro signed error in heavy frames is at least 10 points more negative than in open frames.
- C2 TTS vs modal training: |diameter error| of tts in heavy frames is lower than that of cond and of modal: mean lower, at least two thirds of the heads, at least 2 of 3 seeds.
- C3 (descriptive) TTS vs synth, paste, EllSeg family: reported the same way, no criterion.
- One evaluation. Results are reported whatever the outcome.

## R6-D. Downstream: APURE (inference with frozen TTS weights, then analysis)

**Data.** `<local path removed>,right}.mp4` with the shipped per-sample Pupil Labs diameters and blink flags (`*_dx.xlsx`, `*_sx.xlsx`). 16 subjects.

**Step 0 (format check, before any model output is compared).** Read one workbook to learn the columns, the time base and how tone onsets are marked. If tone onsets or the video-to-sample alignment cannot be established from the shipped files, R6-D is reduced to outcomes D1-D2 (blink-locked, no tone alignment) and this is recorded as an amendment.

**Estimators.** tts_s0..2 (seed mean of the diameter), ellseg_tts_s0..2, and the shipped Pupil Labs diameter. Preprocessing as in R6-C without the crop (400 x 400 padded to 4:3, resized to 320 x 240).

**Eye state.** No eye-state labels exist. Closed frames are taken from the shipped blink flag; where it is absent, from the shipped confidence below 0.6 if available. The same closed frames are used for every pipeline.

**Outcomes.**
- D0 domain check: on samples at least 0.5 s from any blink, the Spearman correlation between the TTS diameter and the shipped diameter within a recording has a subject median >= 0.8. If it fails, the outcome is reported and D1-D3 are described as exploratory.
- D1 blink-locked traces: signed difference to the diameter interpolated between the samples 200 ms before and after each blink, for the shipped diameter and for TTS, at each frame 1..10 after blink offset and before onset; subject macro.
- D2 required padding by the manuscript's definition (<= 5% error beyond the padding, against the same interpolation), for the shipped diameter and for TTS.
- D3 tone-evoked response (only if step 0 succeeds): baseline-corrected mean response per subject for four pipelines (shipped + 100 ms padding, shipped + 50 ms, TTS + 100 ms, TTS + 17 ms); share of samples removed; number of trials with >= 80% valid samples; within-subject standard error of the response.
- Criterion (descriptive): D2 padding of TTS shorter than that of the shipped diameter; share of removed samples lowest for TTS + 17 ms in at least two thirds of subjects. No claim about a better evoked response is made unless the intervals of the response amplitude do not overlap.

## Not done

- No triple-collocation point estimates (shared errors between estimators of one family make them unidentifiable).
- No reference-similarity matrix on per-frame data: the per-frame predictions on the main test set are not part of the extracted inputs, and the table-level version is Fig. 8.
- No new training of any kind.

## Version rule (decided by the author, 2026-12-07)

`submission_v1/` (manuscript v5) is the first version and is not modified. If R6-C and R6-D give results that support the claims by the rules above, a second version is written and submitted; otherwise the first version is submitted and these analyses are reported in the supplement or kept on file.

## Amendments

**Amendment 1 (2026-12-07, after the first run of r6ab_physiology.py; R6-A results seen, R6-B returned zero pairs).** In the saved blink data the distance d is defined only for frames inside an episode, and the clean frames that bracket an episode carry no d, so the R6-B definition selected no pair. R6-B is redefined without changing its question: for a clean frame, e is the number of rows to the nearest non-clean frame of the same subject (from the `clean` flag of the decoded rows). Pairs are two clean frames with row gap 1 or 2; near is the frame with the smaller e. Adjacent: near frame has e <= 2; control: e >= 6. Closing side: the nearest non-clean frame follows the pair; opening side: it precedes the pair. Statistics and the +-1% criterion are unchanged. R6-A is not affected.

**Amendment 2 (2026-12-07, after R6-D step 0, the workbook format check; before any model was run on APURE).** Step 0 found: 20 subjects (1-10 F and M), not 16; one workbook per eye (`_dx` right, `_sx` left) with sheets `audio` and `baseline`; columns milliseconds, confidence, diameter (pixel), blink, artifact, audio (1 while a tone plays); about 15,100 irregularly timed samples per sheet against 16,249 video frames. Tone onsets are the 0-to-1 transitions of the audio column, so D3 is kept. Three points are fixed here.
1. Unit: the subject (20); the two eyes of a subject are averaged after per-eye computation.
2. Alignment: sample time t (ms) is mapped to video frame round((t + delta) x 60 / 1000). delta is one constant per recording, chosen in -2000..2000 ms (step 1 frame) to maximise the Spearman correlation between the shipped diameter and the TTS diameter on samples with blink = 0, artifact = 0 and at least 0.5 s from any blink. The chosen delta and the correlation are reported; they use no blink-edge sample.
3. Scale: the first rows of the format check show shipped diameters near 113 px in a 400 px frame, i.e. a pupil radius near 68 px at the model's 640 x 480 scale, against a median of 37 px in training. The planned preprocessing (pad to 4:3, resize) is kept as P1. A scale-matched preprocessing P2 is added: the 400 x 400 frame is padded by edge replication on all sides to 987 x 740 (frame centred), then resized to 320 x 240, which brings a 113 px pupil to a radius of about 37 px. D0 is computed for both. The analysis uses P1 if it passes D0; otherwise P2 if it passes D0; otherwise D1-D3 are reported for P1 as exploratory. No other preprocessing is tried.

**Amendment 3 (2026-12-07, after R6-D step 0b/0c: flags, sample times and video container time stamps of two recordings; no diameter read, no model run on APURE yet).** Findings: workbooks span 245 s with about 15,100 samples at irregular intervals (median 16 ms, about 61.6 Hz); videos hold 16,249 frames written at a constant nominal 60 fps (270.8 s). The video is therefore longer than the workbook and its nominal rate is not the capture rate, so the one-parameter alignment of Amendment 2 cannot work. Tones: about 61 per audio recording, 500 ms long, onsets about 4 s apart. The `artifact` flag never overlaps the blink flag (0-1.6% of samples). Fixed here:
1. Alignment (replaces Amendment 2, point 2): frame = round((t + delta) x f / 1000) with two constants per recording, f in 58..68 frames/s and delta in -2,000..30,000 ms. Coarse grid (f step 0.05, delta step 50 ms, every fourth sample, Pearson correlation of ranks computed once per series), then fine grid around the coarse optimum (f +-0.06 step 0.002, delta +-60 ms step 4 ms, all samples). Objective and sample selection as in Amendment 2 (shipped vs TTS diameter, blink = 0, artifact = 0, at least 0.5 s from any blink). The Spearman correlation at the optimum is the D0 value of the recording; the subject value is the mean of its four recordings; D0 passes if the median over subjects is >= 0.8. f, delta and the correlation are reported per recording.
2. Frame grid: all analyses run on the video frames. A frame takes the flags and shipped diameter of the sample nearest in time if within one frame period (16.7 ms), otherwise the shipped diameter is missing and the flags are those of the nearest sample. TTS diameter: mean over the three seeds of exp(log r).
3. Blink episodes: runs of frames with the shipped blink flag, at most 60 frames long, with 13 flag-free frames on each side. Distance d = frames to the nearest flagged frame (1..10). Reference of an estimator: linear interpolation between its own anchors, the median of its diameter over the frames 11..13 before the run and 11..13 after it. Episodes need finite anchors for both estimators. The Pupil Labs blink flag is not a closed-eye annotation and may start before or end after full closure; d on APURE is therefore not comparable in absolute terms with d of the manuscript's blink analysis. This is stated with the result.
4. D1/D2 unit: per eye, frames of both recordings pooled per d, median; the two eyes averaged; macro over 20 subjects. D2 uses |error| pooled over both sides as in the manuscript; D1 reports the signed error per side.
5. D3: tone onsets = 0-to-1 transitions of the audio column (audio recordings only). Epoch -500..+3,000 ms; baseline = mean diameter in -500..0 ms; response = mean of (D / baseline - 1) x 100 over +500..+2,000 ms. A pipeline removes the flagged frames plus its padding on each side (100 ms = 6 frames, 50 ms = 3 frames, 17 ms = 1 frame); removed frames are missing, not interpolated. A trial is valid with >= 80% of epoch frames present and a finite baseline. Reported per pipeline: share of frames removed, valid trials, subject-macro mean response with a 95% t interval, within-subject standard error (trial SD / sqrt n). Additional descriptive outcome: the change of the mean response of an estimator between its short and its 100 ms padding (sensitivity of the outcome to the padding).
7. (Amendment 4, 2026-12-08, after the inference run, before the workbook cache, alignment or any comparison.) Four of the 80 videos stop decoding early with H.264 bitstream errors, reproducibly (1F audio left 2,206 frames, 1M baseline left 777, 2M baseline left 4,185, 4F baseline left 3,346, against 16,000-18,000 in the container). Whether the files were damaged at the source or in a copy is not known; the archive could not be tested with the tools at hand. Rule: a recording is excluded if its decodable frames are fewer than 90% of the workbook samples. The subjects concerned keep their other recordings; the subject value of D0 is the mean of the remaining recordings.
8. (Amendment 5, 2026-12-08, after the first complete run of the analysis; its results were seen.) The exclusion rule of Amendment 4 compared decodable frames with the number of workbook samples. Seven subjects (6F, 7F, 7M, 8F, 8M, 9F, 10M) have workbooks sampled at about 120 Hz (25,000-29,000 samples in the same 245 s), so the rule excluded their 28 intact recordings together with the four damaged videos, leaving 13 subjects and 48 recordings. This was an error in the rule, not a property of the data. Corrected rule: a recording is excluded if its decodable frames cover less than 90% of the workbook time span at 60 frames/s. Nothing else is changed. The first run (13 subjects) is kept in `rev6/out/apure/run1_13subjects/` and both runs are reported; the 20-subject run is the analysis of record.
6. The artifact flag is ignored in the primary analysis (a pipeline would not have it); a sensitivity analysis removes flagged frames from all pipelines.
