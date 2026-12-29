# Reproducibility package: amodal pupil estimation under real eyelid occlusion

**Start with `REPRODUCE.md` and `reproduce.py` (added 2026-11-24): integrity check, headline numbers, data layout and the full pipeline in order.**

Contents: `code/` (all scripts), `preregistration/` (protocols and pre-specification files with their history; see `timeline.md`),
`splits/` (subject split, every evaluated test frame and DK-Occ frame), `config/` (training configuration, augmentation, losses, checkpoint rule),
`env/` (pip freeze, Python, GPU), `results/` (all result JSON files behind the tables and figures), `runs/` (run metadata and VAL histories).
Checkpoints (`best.pt`) and per-frame predictions are listed in `MANIFEST.json` (`large_files`) with SHA-256 and are distributed separately as release archives. Frame caches are not distributed; they are rebuilt from the raw data (corrected 2026-11-24).
Raw data: IREye4Task (IEEE DataPort, CC BY), TEyeD and LPW, from their authors.

## Regenerating tables and figures
| Item | Script | Output |
|---|---|---|
| Fig. 2 (label bias, visibility assumption) | amodal_mechanism.py, rev_fig3b.py | mechanism_val.json, revision_20261107/fig3b_motion.json |
| Table 2, Fig. 3 (main TEST) | amodal_test_eval.py, amodal_test_report.py, rev_ellseg_zs.py, rev_stats.py | test/test_results.json, test/test_report.json, revision_20261107/stats_main.json |
| Table 2, size priors and arc fit (P1) | rev_priors.py | revision_20261107/priors_test.json |
| Real-lid paste arm (H2b; Tables 2, 3, 6) | amodal_train3.py, rev_newarms.py, rev_paste_summary.py | revision_20261107/paste_summary.json, revision_20261107/stats_main.json |
| TTS + synthetic across references (post hoc, descriptive; Sections 6.2, 6.7, Tables 4, 6) | rev_tts_synth.py | revision_20261107/tts_synth_descriptive.json |
| EllSeg learning-rate check (N2) | amodal_train3.py, rev_newarms.py | runs/ellseg_*_lr*/history.json |
| Table 3, Fig. 4 (lid-transplant composites, L1-L5) and shift diagnostic | rev_ltb.py, rev_ltb_shift.py | revision_20261107/ltb/*_results.json, *_report.json, revision_20261107/ltb_shift_*.json |
| Table 4, Fig. 5 (deep occlusion) | amodal_eval_deep.py, rev_deep.py | deep_eval_test.json, revision_20261107/deep_rev.json |
| Fig. S1, Table S8 (risk-coverage, task rejection) | amodal_uncertainty_test.py, rev_uncert.py | uncertainty_test.json, revision_20261107/uncert_rev.json |
| Table 5, Fig. 6 (blinks) | amodal_blink_prepare.py, amodal_blink_eval.py, rev_blink.py | blink/test_results.json, revision_20261107/blink_rev.json |
| Task-evoked responses (DS1, Section 6.5) | rev_downstream.py | revision_20261107/downstream/downstream_results.json |
| Table 6, Fig. 7 (DK-Occ) | amodal_dik_*.py, rev_dk.py | dkocc/*.json, revision_20261107/dk_rev.json |
| Fig. S2 (scaling test, S1) | rev_scale.py | revision_20261107/scale_test.json |
| Classical detectors | amodal_classical.py, rev_classical.py | test/classical_results.json, dkocc/classical_results.json, revision_20261107/classical_split.json |
| Reference noise (Table S5) | amodal_baselines.py, rev_refnoise.py | baselines_val.json, revision_20261107/refnoise.json |
| Timeline (Table S6) | rev_timeline.py | revision_20261107/timeline.md |
| Figures | amodal_figures.py, rev_figures.py | paper/figs |
| Second revision: eye-motion compensation (Section 6.4, Table S7) | rev2_motion.py | revision2_20261108/motion.json |
| Second revision: Table S22 (pre-specified tests), task rejection (Table S8), blink accounting (Table S11), task-level agreement (Table S12), DK-Occ identity clusters (Table S10) | rev2_stats.py | revision2_20261108/registered_tests.json, table7.md, task_rejection.json, blink_accounting.json, downstream_agreement.json, dk_clusters.json |
| Second revision: supplementary tables S4-S14 | rev2_supp.py | revision2_20261108/supp_tables.md |
| Third device SE-Occ (Section 6.7, Tables 7, S13, S14): cache, one-shot evaluation, decisions, post hoc | amodal_se_prepare.py, amodal_se_eval.py (run, decide), amodal_se_posthoc.py | swifteye/se_results.json, se_report.json, se_posthoc.json; data: Swift-Eye test_data.zip (SHA-256 in swifteye_provenance.md) |
| Third revision: plan and amendments | - | revision3_20261108/revision3_plan.md |
| Third revision: depth covered by TTS targets and synthetic arms (Note S4, Table S15) | rev3_depth.py, amodal_train4.py --qa | revision3_20261108/depth_coverage.json, qa/synth_deep_qa.json |
| Third revision: deep synthetic occlusion arm on every reference (Section 6.3, Note S4, Table S16, Fig. 8) | amodal_train4.py, rev3_newarm.py (infer, report), rev3_figure.py | revision3_20261108/synth_deep.json, summary_figure.json |
| Third revision: downstream analysis with amodal baselines (Section 6.5, Note S5, Table S17) | rev3_downstream.py (infer, analyze) | revision3_20261108/downstream/downstream3.json, blocks.csv |
| Third revision: centre-offset diagnostics on SE-Occ (Section 6.7, Note S6, Tables S18, S19) | rev3_centre.py, rev3_centre2.py, rev3_tables.py | revision3_20261108/centre_diag.json, centre_window_readout.json |
| Third revision: region overlap vs published Swift-Eye values (Note S7, Table S20); count audits; exact Friedman test | rev3_cpu.py (iou, audit, friedman) | revision3_20261108/se_iou.json, audit.json, friedman_exact.json |
| Fourth revision: blink edge among amodal estimators (Section 6.5, Note S8, Table S21) | rev4_blinkedge.py | revision4_20261111/blink_edge.json |