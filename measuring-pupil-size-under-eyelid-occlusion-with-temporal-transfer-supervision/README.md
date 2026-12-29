# Measuring the pupil, not its visible part: eyelid-occlusion bias in pupillometry and temporal-transfer supervision

This folder holds the code, materials, inference tool and result files for the paper by Kangjie Geng, Hetong Zhang, Kang Yao, Min Liu, Yu Ji, Weiwei Fu and Yang Zhang. The manuscript was prepared for *Behavior Research Methods* in December 2026.

When the eyelid covers part of the pupil, video eye trackers measure a pupil that is too small. Around blinks, this bias runs through labels, detectors and trained networks.

Temporal-transfer supervision (TTS) trains each occluded frame on the label of the nearest unoccluded frame, at most 33 ms away. It needs no new annotation and no synthetic occlusion, and inference uses a single frame.

No reference observes the hidden pupil directly, so the study evaluates against four kinds of reference on three devices: IREye4Task (60 Hz infrared), TEyeD-Dikablis, and the Swift-Eye/EV-Eye DAVIS346 camera.

## Contents

| Folder | Contents |
|---|---|
| `figures/` | The script that draws the main-text figures from saved results, and the values plotted in Fig. 7 |
| `reproducibility/` | The frozen package (2026-11) behind the main results. It contains the code, the pre-specification files with their timeline, the subject split and the lists of evaluated frames, the training configuration, the environment versions, the result file behind every table and figure, and the run metadata. |
| `tool/tts-pupil/` | Command-line and Python tool that applies the two TTS-trained networks (seed 0) to infrared eye videos. The weights of both networks are included; `tts_pupil/weights/SHA256SUMS.txt` gives their hashes. |
| `post_hoc_2026-12/` | Analyses added in December 2026: the label audit, the blink-padding bootstrap, Fig. 7 (reference × method matrix), and Supplementary Notes S9–S13 (physiological rate limit, bias of the training targets, RIT-Eyes, APURE, closed-eye detection). Each analysis has its script, plan and results. See its `README.md`. |

In `figures/`, `make_figs_v7.py` draws main-text Figs. 1–8 from saved results, `fig7_extract.py` collects its inputs from the project archive, and `fig7_data.csv` holds the values plotted in Fig. 7. The figures themselves are in the paper. Table and figure numbers inside `reproducibility/` and in the pre-specification files follow the drafts they were written for; the manuscript names each analysis, so match by name.

## Reproducibility

- **Start with `reproducibility/REPRODUCE.md`.** It describes four levels of reproduction, from a file check to a full rerun, along with the data layout and the pipeline commands in order. The entry script `reproducibility/reproduce.py` uses only the Python standard library and has three commands:
  - `verify`: checks every file against its SHA-256;
  - `summary`: prints the headline numbers of the paper from the result files;
  - `setup`: lays out code and results in the folder structure the scripts expect.
- `reproducibility/README.md` maps every table and figure to the script that produces it and to its result file.
- `reproducibility/MANIFEST.json` lists every file with its SHA-256, including the large files that are not stored in git.
- `reproducibility/ADDENDUM_20261124.json` lists the files added after the package build of 2026-11-11.
- `reproducibility/REDACTIONS.json` lists the files that differ from the full package (local absolute paths replaced, one tool name and wording on internal draft comments removed). The hashes in `MANIFEST.json` refer to the unredacted originals.
- **Large files.** The model checkpoints (`best.pt`, 42 runs) and the per-frame predictions (178 files, about 3.0 GB) are not in git. They will be added as release archives when the paper is accepted and are available to the editors and reviewers on request. Their paths and SHA-256 are listed in `reproducibility/MANIFEST.json` and `reproducibility/large_files_SHA256SUMS.txt`. The two networks used by `tts-pupil` are included.

## Data

No images, videos or labels from the datasets are included in this repository. They are available from their providers, under the terms below.

| Dataset | Identifier / source | Terms | Please cite |
|---|---|---|---|
| IREye4Task | https://doi.org/10.21227/qe5t-d517 (IEEE DataPort) | Creative Commons Attribution; research use | Chen & Epps (2023), *IEEE Trans. Affective Computing* 14(4), https://doi.org/10.1109/TAFFC.2023.3258915 |
| TEyeD | download links in https://arxiv.org/abs/2102.02115 | as given by the authors | Fuhl, Kasneci & Kasneci (2021), ISMAR, https://doi.org/10.1109/ISMAR52148.2021.00053 |
| LPW | https://doi.org/10.18419/darus-3237 (DaRUS) | CC BY-NC-SA 4.0 | Tonsen et al. (2016), ETRA, https://doi.org/10.1145/2857491.2857520 |
| Swift-Eye test data (images from EV-Eye) | https://github.com/ztysdu/Swift-Eye; https://github.com/Ningreka/EV-Eye | EV-Eye images CC BY-NC 4.0; no licence stated for the annotations (used for evaluation only) | Zhang et al. (2024), *IEEE TVCG* 30(5), https://doi.org/10.1109/TVCG.2024.3372039; Zhao et al. (2023), NeurIPS Datasets and Benchmarks |
| RIT-Eyes rendered images (supplement) | released with RIT-Eyes / EllSeg | as given by the authors | Nair et al. (2020), SAP '20, https://doi.org/10.1145/3385955.3407935 |
| APURE (supplement) | https://doi.org/10.5281/zenodo.10497437 (Zenodo) | CC BY 4.0 | La Rosa et al. (2024), *Data* 9(3), 43, https://doi.org/10.3390/data9030043 |

The evaluated frames are identified in `reproducibility/splits/`.

## Contact

Weiwei Fu (fuww@sibet.ac.cn) and Yang Zhang (zhangyang@sibet.ac.cn), Suzhou Institute of Biomedical Engineering and Technology, Chinese Academy of Sciences.
