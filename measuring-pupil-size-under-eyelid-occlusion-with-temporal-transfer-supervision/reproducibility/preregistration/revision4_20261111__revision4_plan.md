# Fourth revision: analysis plan (written 2026-11-11, before the analysis below)

One post hoc analysis on saved predictions;
no training, no new inference, no registered outcome changed.

## R4-A Blink edge, subject-level comparison among amodal estimators

Data: the saved TEST predictions of the one-shot blink analysis (blink/test/preds, blink_prereg.json frames and scoring).
Outcome: per subject, the median |diameter error| against the interpolated reference at distance d = 1 frame from the nearest
closed-eye frame, and pooled over d = 1-3 (the D2 outcome); trained arms averaged over three seeds, as in Table 5.
Comparisons (one-sided, TTS-trained lower): TTS vs synthetic occlusion, released EllSeg weights, EllSeg fine-tuned clean;
EllSeg + TTS vs EllSeg fine-tuned clean. Report: macro values, per-subject differences, subjects in the direction,
95% t interval over subjects, exact one-sided Wilcoxon p (smallest attainable 0.016 with six subjects), Holm over the four.
Check: macro values must reproduce Table 5 (TTS 7.1% at d = 1).
The result is post hoc relative to the blink analysis (D1, D2), which compared TTS with PuRe and the labels only.
