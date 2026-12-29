# Second revision: analysis plan (written 2026-11-08, before any of the analyses below was run)

Scope: all analyses below use labels, saved per-frame predictions or saved result files.
No model is trained, no model is run on test images, and no frozen protocol, model, result file or hash is changed.
GPU budget: 0 h. Every analysis is post hoc relative to all test evaluations and is labelled as such in the manuscript.

## Decision on algorithm changes

No new training arm is added in this revision. Every data set with images available locally has been used for testing
(IREye4Task test subjects, lid-transplant composites, DK-Occ, which used all TEyeD-Dikablis subject units). TEyeD's
GazeInTheWild and NVGaze parts contain annotations without images. A method changed now, after the failures were seen on
these test sets, could only be evaluated on the same data, so its result would not be confirmatory. Candidate changes
(TTS combined with synthetic occlusion, wider scale augmentation for small pupils) are recorded as future work, to be
pre-registered against data not yet seen.

## R2-A Eye motion and the visibility assumption (validation subjects, labels only)

Frames: validation frames with a temporal-transfer target, as in fig3b_motion.json (motion-only control, lid-contact,
heavily occluded). IoU between the neighbouring ellipse clipped by the annotated opening and the annotated visible pupil.
1. Oracle translation within +-6 px (reproduces fig3b_motion.json), +-12 px and +-20 px; share of frames whose best shift lies
   on the edge of the search range.
2. Oracle translation within +-20 px combined with isotropic scale 0.85-1.15 (step 0.05).
3. Independent motion estimate: the neighbouring ellipse is translated by the iris displacement between t' and t, taken from
   the iris landmarks (horizontal: centre of the iris landmark fit; vertical: lowest iris landmark, which the upper lid does
   not cover). No pupil information is used.
Interpretation rule: if, after the iris-based alignment, the share of heavily occluded frames with IoU < 0.7 stays at least
four times that of the motion-only control, the manuscript keeps the statement that measured eye motion does not explain the
mismatch. Oracle results are reported as "within the tested range", not as a bound.

## R2-B Rejection by task condition (test subjects, saved TTS predictions)

Same rejection rule as uncert_rev.json (20% most uncertain occluded frames per subject). Unit of analysis: subject.
Per subject and task type (four types, low and high load pooled): share of occluded frames rejected, seed mean.
Friedman test over the four task types with subjects as blocks; per-type mean with 95% CI over subjects; number of subjects
in which each type has the lowest share. Replaces the frame-level chi-square test.

## R2-C Registered tests, summary table

For every registered test: effect (difference of the registered metric), 95% CI over subjects or units, number of subjects /
units / seeds in the registered direction, test type, raw p, Holm-adjusted p within the registered family where one exists,
and whether the pre-specified descriptive criterion was met. H5-H7 get per-subject paired differences from deep_rev.json
(seed means), with the same paired inference as H1-H4.

## R2-D Blink sample accounting (test subjects, labels only)

Closed runs = maximal runs of rows in states 1-4. Every non-closed row is assigned to its nearest closed run; rows with
1 < d <= 6 are those kept by a 17 ms padding but removed by a 100 ms padding. Report per closed run (maximum 10 rows,
167 ms), per qualifying blink episode (Section 6.6 definition) and as a share of non-closed rows. Replaces the ratio that
divided rows near all closed runs by the number of qualifying episodes.

## R2-E Agreement of task-level outcomes (test subjects, saved downstream results)

From downstream/episodes.csv: Bland-Altman bias and 95% limits of agreement of block responses (each pipeline minus the label
pipeline); correlation after removing subject-by-condition means (within-cell agreement); per-subject differences of load
effects. No equivalence margin was pre-specified, so no equivalence test is reported and no equivalence is claimed.

## R2-F DK-Occ unit independence (saved per-unit results)

Worst case for identity: units with the same subject index in different recording groups are assumed to be the same person
and merged into one cluster. K1-K5 are re-summarised at cluster level (mean difference with t-interval over clusters, number
of clusters in the registered direction) and K6 is recomputed with a cluster bootstrap (2,000 resamples) for the Spearman rho.

## R2-G Supplementary tables

S4 per-subject paired differences (stats_main.json, ltb/test_report.json, priors_test.json); S5 reference noise
(refnoise.json); S6 timeline with file times and SHA-256 (timeline.md, regenerated to include this plan).
