# Third revision: analysis plan (written 2026-11-08, before the analyses below)

Everything here is post hoc relative to all
earlier evaluations (TEST, composites, DK-Occ, SE-Occ). No registered outcome is recomputed or replaced. The new-participant
studies (P1 behavioural replay with new subjects, P2 blind multi-rater annotation, P3 lighting/eye position,
P4 independent reproduction by another person) need data collection or people outside this project and are not done here.

Seen before writing this plan (disclosed): (i) label-only depth of the TTS targets on TRAIN frames (scratchpad tts_depth.py):
covered height fraction of the target ellipse by the frame's own upper-lid chain; heavily occluded targets median 0.37,
95th percentile 0.73; batch share of TTS targets with f >= 0.5: 1.9%, against 8.3% for the synthetic arm (f ~ U(0.3, 0.75),
15% of the batch). (ii) An exploratory regression of the saved SE-Occ U-Net centre offsets on frame position (centre_diag0.py):
offsets are vertical, vary across seeds of the same arm, and are not explained by a pull towards the frame centre.

GPU budget: at most 4 GPU hours in total (R3-A inference, R3-B diagnostic inference, R3-C training + inference).
Stop conditions: a training run slower than 1.0 s/it, a non-finite loss, or any run that cannot reproduce a stored
prediction of the same frozen model (max |diff| > 1e-3 in log-size) aborts that part; it is then reported as not done.

## R3-A Downstream analysis with strong amodal baselines (TEST recordings; exploratory)

Frames: every labelled row of the six TEST videos, decoded and preprocessed exactly as in DS1 (rev_downstream.py).
New predictions (frozen weights): synthetic occlusion (3 seeds), real-lid paste (3), released EllSeg, EllSeg fine-tuned clean (3),
EllSeg fine-tuned + TTS (3). Existing: labels, PuRe, TTS (3). Reproduction check: TTS seed 0 is re-predicted on subject 3
and must match sub3_pred.npz.

Pipelines (eye state from labels in all; gaps <= 1 s interpolated; block definition as DS1):
1. Same cleaning: every estimator with 17 ms (1 row) and with 100 ms (6 rows) padding.
2. Validation-derived padding: each estimator with the padding required on the VALIDATION blink analysis
   (blink/val_results.json: TTS 1, synthetic 1, EllSeg released 1, EllSeg + TTS 2, EllSeg clean 3, PuRe 4 rows).
   PuRe is also run with 150 ms (9 rows), a published margin.
Reference pipeline: official labels as in DS1 (state 5 missing, 100 ms padding). It is a reference, not the hidden truth.

Outcomes, per pipeline and per subject: removed task samples (%); difference in removed share between high and low load
(per task type); block responses: bias and 95% limits of agreement vs the label pipeline, also as repeated-measures limits
(Bland & Altman 2007, between-subject and within-subject components) with a subject-cluster bootstrap interval;
within-cell r; high-minus-low load effects and their difference to the label pipeline; split-half reliability.

Decision rule (fixed now): if every amodal estimator with 17 ms padding has repeated-measures limits of agreement whose
width is within 10% of that of TTS, the retention benefit is reported as shared by amodal estimators, and no TTS-specific
downstream benefit is claimed. Superiority of any pipeline is not claimed from these data (no hidden truth, no margin).

## R3-B Centre offset of the U-Net models on SE-Occ (post hoc diagnostics; no registered outcome changes)

B1. From saved predictions: vertical and horizontal offset per run (all U-Net arms, every seed) and per occlusion level.
B2. Shared coordinate path: the reference round trip (manifest check) and the EllSeg models, which use the same input and
    the same mapping to the 640x480 frame.
B3. Diagnostic re-inference of the frozen U-Net runs on the SE-Occ frames (no training, no threshold chosen on SE-Occ):
    (a) heat-map concentration (share of the soft-argmax weight within 3 grid cells, 12 px, of the hard peak);
    (b) centre read out by soft-argmax restricted to a window of +-3 cells around the hard peak, vs the stored readout;
    (c) centroid of the network's own visible-pupil segmentation (p > 0.5) on open frames;
    (d) vertical flip of the input (prediction flipped back);
    (e) input zoom: centre crop of 1/1.5 of the frame, resized to 320x240, so that pupil size approaches the training range.
    The re-inference with the stored readout must reproduce the stored predictions (check above).
Reported as diagnostics. A readout that removes the offset is not used to re-score E1-E9 or Table 8.

## R3-C Synthetic occlusion reaching deeper than any TTS target (new arm, 3 seeds, post hoc evaluation)

Arm synth_deep: identical to the synthetic-occlusion arm (cond_clean base, P_SYNTH 0.5 on clean frames, same sampler and
augmentation streams, 30,000 steps, checkpoint rule unchanged) except the covered fraction of the pupil height, f ~ U(0.30, 0.95)
instead of U(0.30, 0.75). Training ~1.5 GPU h. Checkpoint on VAL by the frozen rule; nothing else is tuned.
Evaluation (frozen frames and scoring of each reference; post hoc): TEST heavily occluded frames (neighbouring reference);
TEST deep occlusion at 1-2, 3-6, 7-15 frames (interpolated reference); composites (heavy, partial); DK-Occ (all, 0.25-0.5,
>= 0.5, small / in range, clean C5); SE-Occ (heavy, >= 0.8, partial, open). The paste arm is added to the deep-occlusion
analysis (it was trained after that analysis).
Decision rule for the claim "TTS is more accurate than synthetic occlusion under heavy and deep occlusion": kept only if TTS
has the lower macro error than synth_deep in the heaviest subset of each real-occlusion data set (IRE 7-15 frames, DK-Occ
>= 0.5, SE-Occ >= 0.8) with at least two thirds of subjects/units/users in that direction. Otherwise the claim is withdrawn
or restricted to what the data show.

## R3-D Comparison with the numbers published for Swift-Eye (post hoc, saved predictions only)

Mean per-frame IoU between the predicted and the annotated pupil ellipse, at the native 346x260 resolution (4x supersampled),
on annotated frames with occlusion > 0.8, and by occlusion bin. Published values on the same annotation set (2,400 frames;
2,375 released with annotations): Swift-Eye 0.702 and EllSeg retrained by its authors 0.58 (occlusion > 80%). Swift-Eye uses
event streams, 5,000 fps interpolation and open-frame templates; our models use single frames. Reported as context, not as a test.

## R3-E Statistics

Exact permutation version of the Friedman test for task-type rejection (five subjects, 4! permutations per subject);
note in table legends that the t interval of the mean difference and the one-sided Wilcoxon test answer different questions.

## R3-F Audits of counts

(1) SE-Occ axes identical to an open frame: any open frame of the sequence (prepare script, registered sensitivity definition)
vs nearest open frame (provenance audit). (2) S8 frames outside task blocks. (3) DK-Occ 95 occluded-frame units vs 109 clean-frame
units. (4) Swift-Eye 2,400 described / 3,215 images / 2,375 annotated.

## R3-G Reproducibility package

Release rebuilt with the new files; a reviewer copy with local absolute paths redacted (originals and hashes kept, changes
logged); submission checklist synchronised with the manifest counts. Regeneration test: selected tables recomputed from the
released result files in a fresh directory.

## R3-H Summary figure

Diameter error with subject/unit/user 95% CIs of TTS, EllSeg + TTS, synthetic occlusion, released EllSeg and the CondSeg-style
model under every reference (and synth_deep once available), in one panel per reference.

## Amendment 1 (2026-11-08 19:51:49, before any R3-A output was analysed)

The GPU is shared with other users' jobs started at 19:36-19:49 (training runs at about 0.14 s/it instead of 0.05). A timing run of R3-A (4,000 frames of subject 3, no outcome computed) gave 80 ms per frame for 14 models. R3-A is therefore reduced: the paste arm is dropped, the fine-tuned EllSeg arms use seed 0 only (clean and + TTS), synthetic occlusion keeps three seeds, and only rows inside task blocks plus 60 rows on either side are decoded. All estimators, including the existing labels, PuRe and TTS predictions, are restricted to the same rows before the pipelines are applied; the TTS block responses are checked against DS1.

## Amendment 2 (2026-11-08 20:51:06, after B3 (a)-(e) for the U-Net runs were seen)

B3 showed that the windowed centre readout removes most of the downward offset. Because the log-size is pooled with the same global weights, B4 is added: centre and log-size read out with the windowed weights, scored with the SE-Occ scoring function for the six U-Net arms (rev3_centre2.py). Diagnostic only; Table 7 and E0-E9 are not re-scored.

## Amendment 3 (2026-11-08 21:07:16, before any synth_deep evaluation)

Five GPU jobs of other users run concurrently; synth_deep seed 0 trains at 0.3-0.66 s/it (0.054 s/it for the original synthetic arm), so three seeds would take more than 7 hours. synth_deep is limited to seed 0; seeds 1 and 2 are not trained. Seed 0 uses the same sample and augmentation stream as synthetic-occlusion seed 0, so synth_deep_s0 vs synth_s0 isolates the covered depth. The decision rule of R3-C is applied to TTS (mean of three seeds) vs synth_deep_s0 and, as a check, to TTS seed 0 vs synth_deep_s0. R3-A inference is paused until seed 0 has finished.

## Amendment 4 (2026-11-08 21:16:04)

B5 is added: the whole-map and windowed readouts of the frozen U-Net runs (TTS, synthetic, paste, TTS without L_vis, CondSeg-style) on the test composites, scored with the frozen composite scoring (rev3_centre3.py), to check whether the 9 px offset of TTS on composites has the same source. Diagnostic only; L1-L5 and Table 3 are not re-scored.

## Amendment 5 (2026-11-08 21:45:34)

R3-G: the regeneration test in a fresh directory is not done in this revision (the released result files are flattened and the scripts expect the original layout, so it would need a separate path layer). The reviewer copy with redacted paths and the manifest are built; independent re-execution remains open and is reported as such.
