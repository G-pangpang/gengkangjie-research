# Reproducing the results

Start here. `reproduce.py` (standard library only, Python 3.8+) is the entry point; `README.md` maps every table and figure to its script and result file.

There are four levels, from a check that needs nothing but this package to a full rerun from the raw recordings.

| Level | What it reproduces | Needs | Command |
|---|---|---|---|
| 1 | Integrity of every file; the headline numbers of the paper | this package | `python reproduce.py verify`, `python reproduce.py summary` |
| 2 | Tables, statistics and several figures recomputed from the shipped result files | package, `.venv-deep` | Section 2 |
| 3 | Test-set evaluation with the released checkpoints, no training | package, release archives, raw data, GPU | Section 4, stages 1 and 4–9 |
| 4 | Everything, including training | package, raw data, GPU | Section 4, all stages |

## 1. Check the package (level 1)

```
python reproduce.py verify
python reproduce.py summary
```

- `verify` recomputes the SHA-256 of every file listed in `MANIFEST.json`. In the reviewer copy, files whose local paths were removed are checked against `REDACTIONS.json`. Files added on 2026-11-24 are checked against `ADDENDUM_20261124.json`.
- `verify --large DIR` also checks the checkpoints and per-frame predictions after the release archives have been unpacked into `DIR`, the study folder (Section 4.3).
- `summary` reads the diameter errors reported in the abstract from `results/` and prints each value next to the value in the paper, with its file and key.

## 2. Recompute from the shipped results (level 2)

```
python reproduce.py setup ROOT --results
cd ROOT/experiments
```

`setup` copies `code/` to `ROOT/experiments/`. It also copies `preregistration/` and `results/` to `ROOT/research/amodal_occlusion_20261104/`, restoring the original sub-folders (the package flattens `/` to `__`). It never overwrites an existing file unless `--force` is given.

Run the following with the `.venv-deep` interpreter (Section 4.1). All but `amodal_test_report.py` import torch.

| Command | Recomputes |
|---|---|
| `python amodal_test_report.py` | decisions on the pre-specified test hypotheses H1–H7 (`test/test_report.json`, `.md`) |
| `python amodal_classical.py report-test` | classical-detector decisions B1–B3 |
| `python rev_classical.py` | classical detectors by occlusion level |
| `python rev_ltb.py report test` | Table 3 (lid-transplant composites) |
| `python rev_ellseg_lr.py` | EllSeg learning-rate check (needs `setup --runs` for the run histories) |
| `python rev3_cpu.py friedman` | exact Friedman test of task rejection |
| `python rev3_tables.py centre`, `window`, `iou`, `deep`, `downstream` | third-revision supplementary tables, printed to the console |
| `python rev3_figure.py`, `python rev3_missing.py` | Fig. 8 (summary across references); missing samples by load |
| `python rev2_supp.py` | supplementary tables S4–S14 |
| `python rev_figures.py fig4_deep_v2 fig6_blink_v2 fig5_riskcov_v2 fig9_scale` | Figs. 5 and 6, Supplementary Figs. S1 and S2 |

Pass figure names explicitly: the default figure lists include figures that need images.

Checked on 2026-11-24 in a fresh layout made by `setup --results --runs`: `amodal_test_report.py` and `rev_ltb.py report test` reproduced the shipped `test/test_report.json` and `revision_20261107/ltb/test_report.json` value for value.

The shipped predictions do not make level 2 independent of the raw data. Every script that reads per-frame predictions also reads the frame metadata, which is rebuilt from the raw recordings (stage 1).

## 3. What was added on 2026-11-24

The package was built on 2026-11-11 by `code/rev_release.py`. The following files were added afterwards and are listed with their SHA-256 in `ADDENDUM_20261124.json`:
- `reproduce.py` and this file.
- `code/teyed_label_audit.py`: imported by `amodal_dik_prepare.py`, `amodal_dik_select.py`, `amodal_dik_refsens.py` and `amodal_dikablis_pilot.py`, but missing from the original build.
- `code/teyed_peek.py` and `code/teyed_lpw_extract.py`: extract the TEyeD annotation files used by the second device and by the LPW occlusion audit.
- `splits/teyed_lpw_mapping.json`: maps each TEyeD LPW recording to its LPW subject and video. It records the median centre distance of the best match (`med_px`) and of the second-best match (`second_px`). The script that produced it is not part of the package. `setup` places it at `data/cache/teyed_lpw/lpw_mapping.json`, where `amodal_lpwocc_audit.py` reads it.

`README.md` was corrected on the same day: frame caches are not distributed; they are rebuilt from the raw data in stage 1.

## 4. Full pipeline (levels 3 and 4)

### 4.1 Environment

The study ran on Windows 10 with Python 3.9.23 and one NVIDIA GPU (RTX 5070); see `env/`.

- `.venv-deep`: `pip install -r env/.venv-deep_pip_freeze.txt` (torch 2.8.0+cu128, torchvision 0.23.0+cu128, numpy 1.26.4, opencv-python 4.10.0.84). Every script runs in this environment.
- `.venv-benchmark`: `pip install -r env/.venv-benchmark_pip_freeze.txt` (pupil-detectors 2.0.2 and the PyPupilEXT wheel for Windows, Python 3.9). `amodal_classical.py` adds `ROOT/.venv-benchmark/Lib/site-packages` to its path to load these detectors, a Windows folder layout.
- Weights read whenever a model is built:
  - `ROOT/third_party/downloads/resnet34-b627a593.pth`: the torchvision ResNet-34 ImageNet weights.
  - `ROOT/third_party/ellseg_source/EllSeg-master/`: the EllSeg repository, with `models/RITnet_v3.py` and the released weights `weights/all.git_ok`. Every EllSeg model starts from these weights.
- The `run_*.ps1` files call `ROOT/.venv-deep/Scripts/python.exe` from `ROOT/experiments/`. On other systems, run the same commands with the `.venv-deep` interpreter.

### 4.2 Data layout

Create the layout with `python reproduce.py setup ROOT`. For level 3, add `--runs` and unpack the release archives (Section 4.3). Then place the raw data:

| Data | Location under ROOT | Notes |
|---|---|---|
| IREye4Task labels | `data/cache/IREye4Task_labels/eye*_sub{s}.txt` | one file per subject; header row, column 1 eye state, columns 2–57 the 28 landmarks (x then y, 1-based) |
| IREye4Task videos | `data/cache/IREye4Task/<label stem>.mp4` | videos whose stem starts with `eye0` are flipped vertically |
| IREye4Task task timing | `data/cache/IREye4Task_labels/tasks_sub{s}.csv` | used by the downstream analyses |
| TEyeD archive | `TEyeDSComplete.7z.001` … | the folder is set in `SRC` near the top of `teyed_peek.py`, `teyed_lpw_extract.py` and `amodal_dik_prepare.py` (line 13); edit it to your copy. The scripts stream the archive and need no extraction |
| LPW | `data/raw/LPW/<subject>/<video>.avi` with the matching `.txt` | |
| Swift-Eye test data | `data/external/swifteye_test/test_data.zip` | SHA-256 in `preregistration/revision2_20261108__swifteye_provenance.md` |

Subject split: test 3, 6, 9, 12, 16, 19; validation 5, 10, 18; training 1, 2, 4, 7, 8, 11, 13, 14, 17.

### 4.3 Released checkpoints and predictions

The GitHub release holds one `checkpoints_<arm>.zip` per training arm, `predictions.zip` and `SHA256SUMS.txt`. Entry names inside the archives are paths relative to the study folder `ROOT/research/amodal_occlusion_20261104/`, so unzip them there. Then run `python reproduce.py verify --large ROOT/research/amodal_occlusion_20261104`.

### 4.4 Stages and commands

Run every command from `ROOT/experiments/`. Training and validation steps use only training and validation subjects. The test scripts check that the pre-specification files exist (restored by `setup`) and refuse to overwrite an existing result file.

1. **Frame caches** (raw data, CPU):
   - `python amodal_prepare.py`
   - `python amodal_blink_prepare.py val`, then `test`
   - `python amodal_lpw_prepare.py`
   - `python teyed_peek.py`, `python teyed_lpw_extract.py`
   - `python amodal_lpwocc_audit.py`
   - `python amodal_dik_select.py`, then `python amodal_dik_prepare.py`
   - `python amodal_se_prepare.py`
2. **Training** (GPU; level 4 only). Run names are `{arm}_s{seed}`, 30,000 steps for U-Net arms and 6,000 for EllSeg fine-tuning:
   - `python amodal_train.py --arms modal cond cond_clean tts tts_couple --seeds 0 1 2`
   - `python amodal_train.py --arms tts_only --seeds 0 1 2` (command inferred from `runs/tts_only_s*/complete.json`; it is not in a `.ps1`)
   - `run_wave2b.ps1`: synthetic occlusion, TTS + synthetic, EllSeg clean and EllSeg + TTS
   - `run_revision_train.ps1` and `run_revision_train2.ps1`: real-lid paste arm and EllSeg learning-rate check
   - `run_rev3_train.ps1`: deep synthetic occlusion. Only seed 0 was used; `run_rev3_after_s0.ps1` stopped the chain after it.
3. **Validation-only analyses**:
   - `python amodal_baselines.py`
   - `run_post_wave2b.ps1` (`amodal_analyze.py`, `amodal_eval_deep.py val`)
   - `python amodal_classical.py val`

   `final_freeze.json` and the hypothesis files were written by hand at this point; they are in `preregistration/`.
4. **Training-device test set and second device** (each primary analysis was run once):
   - `python amodal_test_eval.py`
   - `python amodal_eval_deep.py test --allow-test`
   - `python amodal_test_report.py`
   - `python amodal_lpw_eval.py`
   - `python amodal_classical.py test`, then `report-test`
   - `python amodal_blink_eval.py val`, then `test`
   - `python amodal_dik_eval.py`, then `python amodal_classical.py dkocc`
   - `python amodal_uncertainty_test.py`, `python amodal_label_bias.py`, `python amodal_mechanism.py`
   - `python amodal_dik_posthoc.py`, `amodal_dik_dump.py`, `amodal_dik_refsens.py`, `amodal_dik_view.py`
   - `python amodal_figures.py`
5. **First revision**:
   - `python rev_ellseg_zs.py`, `python rev_newarms.py paste`, `python rev_ellseg_lr.py`
   - `python rev_stats.py`, `python rev_priors.py`
   - `python rev_ltb.py build val`, `eval val`, `build test`, `eval test`, `report test`, `addarms test`. The validation variants are `--variant B` and `--variant B --dil 0`.
   - `python rev_ltb_shift.py val`, `python rev_ltb_shift.py test`
   - `python rev_deep.py`, `python rev_scale.py val`, `python rev_scale.py test`, `python rev_uncert.py`, `python rev_blink.py`
   - `python rev_downstream.py infer`, then `analyze`
   - `python rev_dk.py`, `rev_classical.py`, `rev_refnoise.py`, `rev_fig3b.py`, `rev_centre_bias.py`, `rev_paste_summary.py`, `rev_tts_synth.py`
   - `python rev_figures.py`
6. **Third device (SE-Occ)**: `python amodal_se_eval.py run`, then `decide`, then `python amodal_se_posthoc.py`.
7. **Second revision**: `python rev2_motion.py`, `python rev2_stats.py`, `python rev2_supp.py`.
8. **Third revision**:
   - `python amodal_train4.py --qa`, `python rev3_depth.py`
   - `python rev3_newarm.py infer`, `python rev3_downstream.py infer` (`run_rev3_after_s0.ps1`)
   - `python rev3_newarm.py report`, `python rev3_figure.py`, `python rev3_downstream.py analyze`, `python rev3_missing.py`
   - `python rev3_centre.py`, `rev3_centre2.py`, `rev3_centre3.py`
   - `python rev3_cpu.py audit`, `iou`, `friedman`
   - `python rev3_tables.py centre` (and `window`, `iou`, `deep`, `downstream`)
9. **Fourth revision**: `python rev4_blinkedge.py`.

## 5. Known limits of a rerun

- **Small numerical differences.** Retrained models, and inference on other GPUs or library versions, may differ slightly from the shipped values. Compare reruns with the per-seed and per-subject values in `results/`.
- **Not distributed, regenerated by the pipeline:**
  - validation predictions `runs/*/val_*_pred.npz` and `last.pt` (stage 2). The analyses that read them, `amodal_analyze.py`, `amodal_mechanism.py` and `rev_centre_bias.py`, therefore need level 4;
  - blink predictions `blink/*/preds*` (stage 4);
  - composite images `revision_20261107/ltb/*_images.npy` (stage 5);
  - `revision_20261107/downstream/episodes.csv` (stage 5);
  - per-recording selections `dkocc/<rec>.npz` (stage 1).
- **Order of output files:** `amodal_eval_deep.py` evaluates every run folder `runs/*_s[0-9]` it finds, so the set of runs present determines the content of its output.
- **Leftover files:** test scripts resume from a leftover `partial/` folder. Delete it before a clean rerun.
- **Timeline:** `rev_timeline.py` reads file modification times and an earlier audit folder that is not shipped. The timeline it produced is a record (`preregistration/revision_20261107__timeline.md`), not a recomputable result.
- **Smoke tests:** the short smoke-test runs (`*_s0_smoke`) were checks of the training code. Their commands are not shipped, and no result depends on them.
