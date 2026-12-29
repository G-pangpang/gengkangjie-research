# Analyses added in December 2026

This folder holds the analyses added after the frozen reproducibility package in `../reproducibility/`. None of them trained a model. Each one either read the saved test predictions and labels, or ran the frozen checkpoints once on a new dataset.

Every analysis here is reported in the manuscript or the supplement as post hoc, or as pre-specified with dated amendments. The timeline is in Supplementary Table S6, which gives each file's write time and SHA-256.

## Contents

| Script (`code/`) | Output (`results/`) | Reported in |
|---|---|---|
| `teyed_label_bias.py` | `audits/teyed_label_bias.json` | Section "How Large Is the Bias?": label-only audit of TEyeD labels on the DK-Occ frames (post hoc) |
| `blink_padding_bootstrap.py` | `audits/blink_padding_bootstrap_subject.json` | Section "Consequences for Pupillometry": subject bootstrap of the required blink padding (post hoc) |
| `fig_reference_matrix.py` | `../figures/fig7_data.csv` and the figure (written as `fig8.*` / `fig8_data.csv`; renamed when the figure became Fig. 7) | Fig. 7: reference × method matrix (values copied from the result tables) |
| `r6ab_physiology.py` | `audits/r6ab_physiology.json` | Notes S9 and S10: physiological rate limit around blinks; bias of the TTS training targets |
| `r6c_riteyes.py` | `riteyes/r6c_results.json`, `riteyes/r6c_report.json`, `riteyes/partial/` | Note S11, Table S25: rendered RIT-Eyes images with exact full-pupil ground truth |
| `r6d_apure_infer.py`, `r6d_apure_analyse.py`, `r6d_run_all.bat` | `apure/align.json`, `apure/chosen.json`, `apure/r6d_results.json`; first run kept in `apure/run1_13subjects/` | Note S12, Table S26: a fourth device and a downstream check (APURE) |
| `rev8_extract.py`, `rev8_infer.py`, `rev8_analyse.py`, `rev8_amendment1.py` | `closure/rev8_end_to_end.json`, `closure/rev8_amendment1.json` | Note S13, Table S27: closed-eye detection by the presence output, and the blink and task analyses without eye-state labels (post hoc) |
| `rev6_common.py`, `rev6_extract.py`, `rev6_check.py`, `rev6_check_ellseg.py` | `env/` | Shared helpers, read-only extraction of the frozen code and weights from the archive, and an environment check that re-runs four frozen models against the archived predictions. These produce no manuscript number. |

`preregistration/revision6_plan.md` is the plan for R6-A to R6-D, written before those analyses. `revision6_plan.sha256` stores the hash of its original text. The five dated amendments were appended later and are described in Notes S9, S10 and S12.

`preregistration/revision8_plan.md` is the plan for R8-A to R8-C, written before those analyses; `revision8_plan.sha256` stores the hash of its original text. Amendment 1 (R8-D and R8-E) was appended after the results of R8-A to R8-C were known.

The first APURE run (`apure/run1_13subjects/`) used an exclusion rule that wrongly removed the recordings annotated at 120 Hz. That rule was corrected in amendment 5, after the results of the first run were known. Both outputs are kept.

## Inputs

- **Main-study analyses** (`teyed_label_bias.py`, `blink_padding_bootstrap.py`, `r6ab_physiology.py`): these read the saved test predictions and labels. The other checkpoints and the per-frame predictions are not public yet; they will be added as release archives when the paper is accepted.
- **RIT-Eyes and APURE analyses**: these run the checkpoints on the public datasets. See the data table in the top-level README.

Local data paths were removed from the scripts (`REDACTIONS.json`). Set them before running.

The per-frame predictions on RIT-Eyes (`riteyes/preds/*.npy`) and APURE (`apure/preds/*.npz`), about 110 MB in total, are not stored in git. `large_files_SHA256SUMS.txt` lists their SHA-256.
