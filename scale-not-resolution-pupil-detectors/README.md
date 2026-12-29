# Scale, not resolution: Predicting and correcting the failure of pupil detectors on new eye cameras without retraining

This folder holds the code, frozen protocols, annotations and result files for the paper by Kangjie Geng, Hetong Zhang, Kang Yao, Yu Ji, Yang Zhang, Weiwei Fu and Min Liu. The manuscript was prepared for *Behavior Research Methods* in December 2026. The scripts and protocol of one exploratory analysis (Supplementary Section O.2) are not included yet; they will be added on publication.

A pupil detector that works on one eye camera often fails on the next. A main cause is the apparent scale of the eye in the detector's input. Each detector has an operating band, whose lower edge is expressed as a pupil footprint: the pupil diameter in pixels once the frame is fitted to 320 × 240. The footprint follows from the camera geometry before recording, or from about 20 unlabelled frames, and a camera below the edge is corrected at test time by re-rendering the eye inside the band, without labels, training or changes to the detector.

## Contents

| Folder | Contents |
|---|---|
| `code/method/` | The calibration, the diagnosis and every member of the canonicalization family (MH-Canon v1.0 and v1.1, fixed re-crop, exhaustive ladder, video tracker), the run and scoring scripts of the first external wave, and earlier figure scripts. The eye locator used on the face cameras is part of the study scripts in `studies/07_mrnirp_car/` and `studies/08_imvia_nir/` |
| `code/apure/` | Sampling, annotation, run and scoring scripts of the APURE study |
| `code/figures/` | The script that draws the six figures of the manuscript from the result files, and the plotted values. It also reads archived per-image files and PupilEXT images that are not included |
| `code/latency_bench/` | Latency measurement (Supplementary Section C) |
| `studies/` | One folder per study, in the order of the paper (see below) |
| `s1_audit.json` | SHA-256 hashes behind Supplementary Table S1 |
| `MANIFEST.json` | SHA-256 of every file in this folder |
| `REDACTIONS.json` | Files in which local absolute paths or tool names were replaced or counts of withdrawn cameras were removed, with the SHA-256 of each original |

## Studies

| Folder | Study (paper section) | What is included |
|---|---|---|
| `00_development_sweep` | Controlled field-of-view and resolution sweep; frozen MH-Canon v1.0; PuRe and RITnet on development data | Protocols with time-code hashes, aggregate results |
| `00_development_v11`, `00_development_pure` | Development of MH-Canon v1.1; PuRe in the framework | Protocols, aggregate results |
| `00_scale_randomized_finetuning` | Fine-tuning with scale randomization | Settings, aggregate results |
| `01_pupilext` | Remote camera (PupilEXT) | Protocol and amendments, annotation guide and set, annotations (two passes), per-image predictions, results |
| `02_apure` | APURE | Protocol, annotation freeze, annotations (two passes), results |
| `03_spectrosense` | SpectroSense | Frozen protocol and hash, annotation set, annotations (two passes), per-image predictions, results |
| `04_aria_first`, `06_aria_second` | Aria, first and second test | Frozen protocols and hashes, annotation guides, aggregate results |
| `07_mrnirp_car` | First near-infrared face camera (MR-NIRP Car) | Scripts, protocol hash, aggregate results |
| `08_imvia_nir` | Second near-infrared face camera (IMVIA-NIR) | Scripts, frozen protocol and hash, annotation instructions, aggregate results |
| `09_evye` | Near-eye camera (EV-Eye) | Scripts, protocol hash, frame manifest, 50-frame label check, per-frame predictions, results, post hoc decomposition |
| `10_windows_W` | Field of view varied within real images of the remote and face cameras | Scripts, aggregate results |
| `11_posthoc_v5` | Post hoc analyses: pooled footprint curve, measurement error, whole-frame weights, figures | Scripts and their outputs |
| `12_precision` | Exploratory analyses of 24 December 2026 (Section 3.4.6 and Supplementary Section O.1; note to Table 8): sample-to-sample precision and repeat runs of RITnet on APURE | Scripts, protocols with criteria fixed in advance and their hashes, per-frame predictions, results. The precision script also reads the archived per-frame APURE outputs, which are not included |

The audit trail of all external studies (freeze times, hashes, annotation windows) is Supplementary Table S1. The study protocols and records were written in Chinese at the time; the hypotheses and decision criteria are given in English in the manuscript and its supplement. Not included yet: the material of Supplementary Section G, and the Chinese protocol files of studies `07_mrnirp_car`, `09_evye` and `10_windows_W`, which are available from the corresponding authors on request (their rules and criteria are given in English in Supplementary Sections H and N). Some earlier records name two cameras that were withdrawn from the paper; no images or annotations from these cameras are included.

## Data

No images, videos or model weights are included. The data sets are available from their providers under their own terms.

| Data set | Role | Terms | What is shared here | Please cite |
|---|---|---|---|---|
| PupilEXT demonstration data | External (remote camera) | CC BY 4.0 | Annotations, predictions, results | Zandi et al. (2021), *Frontiers in Neuroscience* 15, 676220 |
| APURE | External | CC BY 4.0 | Annotations, results; per-frame predictions of the exploratory analyses | La Rosa et al. (2024), *Data* 9(3), 43; Zenodo 10.5281/zenodo.17914333 |
| SpectroSense | External | CC BY 4.0 | Annotations, predictions, results | Lazar & Spitschan (2025), figshare 10.6084/m9.figshare.28176839.v1 |
| EV-Eye | External (near-eye camera) | CC BY-NC 4.0 | Label check, predictions, results | Zhao et al. (2023), NeurIPS Datasets and Benchmarks |
| Aria Everyday Activities | External | Meta AEA licence (derived works not distributed) | Protocols and aggregate results only | Lv et al. (2024), arXiv:2402.13349 |
| VRBiom | Supplementary test | Idiap licence (no redistribution) | Not included yet | Kotwal et al. (2024), arXiv:2407.02150; Kotwal, Özbulak & Marcel (2024), IJCB |
| MR-NIRP Car | External (face camera) | No licence stated | Protocol hash, scripts, aggregate results; annotations after the data authors agree | Nowara et al. (2022), *IEEE T-ITS* 23(4) |
| IMVIA-NIR | External (face camera) | No licence stated | Protocol, scripts, aggregate results; annotations after the data authors agree | Benezeth et al. (2024), *BSPC* |
| OpenEDS, ExCuSe, ElSe, MEYE, PupilNet, ITMO, MEYELens, neepuEYE, MRL, PopEYE, LPW | Development | As given by their providers | Aggregate results only | See the reference list of the manuscript |

Acknowledgements required by the licences: "Aria Everyday Activities Dataset, Meta Reality Labs-R." "Portions of the research in this paper used the VRBiom Dataset made available by the Idiap Research Institute, Martigny, Switzerland."

The third-party detectors (3DeepVOG, RITnet, EllSeg, PuRe) and their weights are not included; they are available from their authors under their own licences.

## Contact

Weiwei Fu (fuww@sibet.ac.cn) and Min Liu (lium@sibet.ac.cn), Suzhou Institute of Biomedical Engineering and Technology, Chinese Academy of Sciences.
