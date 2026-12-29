"""R: timeline of decisions and data access for the amodal study, from file write times, logged start times and SHA-256 hashes.
Local file times are not a public registry; the hashes let a reader verify that the released files are the ones listed.
Writes revision_20261107/timeline.json and timeline.md."""
import sys, json, hashlib, os, re, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_common as C

O = C.OUT
ITEMS = [
    ('research/occlusion_audit_20261104/scope.json', 'Pre-study label audit: counts of state-5 and lid-contact frames per subject', 'labels of all 20 subjects (incl. TEST); no images, no models'),
    ('research/occlusion_audit_20261104/geometry_pilot.json', 'Pre-study label audit: diameter bias of state-5 labels vs neighbouring clean labels; arc-fit geometry', 'labels of all 20 subjects (incl. TEST); no images, no models'),
    ('research/occlusion_audit_20261104/pilot_models.json', 'Pre-study model pilot (EllSeg released weights, earlier network) on occluded frames', 'non-TEST subjects only (TEST never loaded)'),
    ('data/cache/amodal_ire/manifest.json', 'Subject split fixed and frame cache built (TEST 3,6,9,12,16,19; VAL 5,10,18). No model run.', 'labels and images of all 18 subjects decoded; no inference'),
    ('research/amodal_occlusion_20261104/protocol.json', 'Training protocol and VAL gates frozen before training', 'none'),
    ('research/amodal_occlusion_20261104/train_wave1.log', 'Wave 1 training (5 arms x 3 seeds) on TRAIN, checkpoints chosen on VAL', 'TRAIN, VAL'),
    ('research/amodal_occlusion_20261104/decision_wave1.json', 'Gate G1 decided on VAL', 'VAL'),
    ('research/amodal_occlusion_20261104/decision_wave2b.json', 'Wave 2b arms decided (synthetic occlusion, EllSeg)', 'VAL'),
    ('research/amodal_occlusion_20261104/train_wave2b.log', 'Wave 2b training finished', 'TRAIN, VAL'),
    ('research/amodal_occlusion_20261104/deep_eval_val.json', 'Deep-occlusion analysis on VAL (motivated H7)', 'VAL'),
    ('research/amodal_occlusion_20261104/test_hypotheses.json', 'Main TEST hypotheses H1-H7 written (H7 added after the VAL deep-occlusion analysis)', 'no test image passed to a model; test-subject labels audited earlier (first rows)'),
    ('research/amodal_occlusion_20261104/final_freeze.json', 'Freeze: 30 runs, checkpoint rule, code and weight hashes', 'no test image passed to a model; test-subject labels audited earlier (first rows)'),
    ('research/amodal_occlusion_20261104/test/test_results.json', 'One-shot TEST evaluation (near-occlusion reference)', 'TEST'),
    ('research/amodal_occlusion_20261104/deep_eval_test.json', 'Deep-occlusion TEST evaluation', 'TEST'),
    ('research/amodal_occlusion_20261104/test/test_report.md', 'H1-H7 decisions written', 'TEST results'),
    ('research/amodal_occlusion_20261104/dkocc/dkocc_hypotheses.json', 'DK-Occ hypotheses K1-K7 written (after two pilot recordings, before DK-Occ inference)', 'two DK pilot recordings'),
    ('research/amodal_occlusion_20261104/dkocc/dkocc_results.json', 'One-shot DK-Occ evaluation (restarted after two power losses without a results file; deterministic)', 'DK-Occ'),
    ('research/amodal_occlusion_20261104/classical_prereg.json', 'Classical-detector hypotheses B1-B3 written (after the main TEST results were known)', 'TEST results known'),
    ('research/amodal_occlusion_20261104/classical_val.json', 'Classical detectors: input scale chosen on VAL', 'VAL'),
    ('research/amodal_occlusion_20261104/test/classical_results.json', 'Classical detectors evaluated on TEST once', 'TEST'),
    ('research/amodal_occlusion_20261104/blink_prereg.json', 'Blink-analysis hypotheses D1-D2 written (after the main TEST results were known; developed on VAL)', 'TEST results known'),
    ('research/amodal_occlusion_20261104/blink/test_results.json', 'Blink analysis on TEST once', 'TEST'),
    ('research/amodal_occlusion_20261104/uncertainty_test.json', 'Uncertainty analysis on saved TEST predictions (descriptive)', 'TEST predictions'),
    ('research/amodal_occlusion_20261104/revision_20261107/revision_prereg.json', 'Revision analyses pre-specified (post hoc relative to all TEST evaluations above); amendments logged inside', 'TEST and DK-Occ results known'),
    ('research/amodal_occlusion_20261104/revision_20261107/tts_synth_descriptive.json', 'Summary of the frozen TTS + synthetic arm across references (NOT pre-specified; saved results only, no inference)', 'all TEST, composite and DK-Occ results known'),
    ('research/amodal_occlusion_20261104/revision2_20261108/revision2_plan.md', 'Second revision: analysis plan R2-A to R2-G written before these analyses (no training, no inference on test images)', 'all earlier results known'),
    ('research/amodal_occlusion_20261104/revision2_20261108/motion.json', 'R2-A: eye-motion compensation of the visibility assumption (validation subjects, labels only)', 'VAL labels'),
    ('research/amodal_occlusion_20261104/revision2_20261108/swifteye_provenance.md', 'Swift-Eye test data downloaded (user approval); provenance and label-only audit', 'labels of all 48 users; 8 annotated images; no model'),
    ('research/amodal_occlusion_20261104/swifteye/swifteye_hypotheses.json', 'SE-Occ hypotheses E0-E9 and fixed preprocessing written (third device)', 'labels only; no model run on these data'),
    ('data/cache/swifteye/manifest.json', 'SE-Occ frame cache built (labels and images; no model)', 'labels and images'),
    ('research/amodal_occlusion_20261104/swifteye/se_results.json', 'One-shot SE-Occ evaluation of all frozen models, paste arm, EllSeg released and classical detectors', 'SE-Occ'),
    ('research/amodal_occlusion_20261104/swifteye/se_report.json', 'SE-Occ decisions E0-E9 and pre-specified subsets', 'SE-Occ results'),
    ('research/amodal_occlusion_20261104/swifteye/se_posthoc.json', 'SE-Occ post hoc: open vs heavy by pupil size, centre offsets, EllSeg + TTS vs EllSeg clean (NOT pre-specified; saved predictions only)', 'SE-Occ results'),
    ('research/amodal_occlusion_20261104/revision2_20261108/registered_tests.json','R2-B to R2-F: subject-level task rejection, pre-specified-test summary, blink accounting, downstream agreement, DK-Occ identity clusters (saved results only)', 'saved TEST and DK-Occ results'),
    ('research/amodal_occlusion_20261104/revision3_20261108/revision3_plan.md', 'Third revision: plan R3-A to R3-H with decision rules, written before these analyses (time shown: file creation; amendments 1-5 appended 19:51-21:45 with their times inside; SHA-256 of the final file)', 'all earlier results known; label-only depth of TTS targets; one exploratory regression on saved SE-Occ predictions', 'created'),
    ('research/amodal_occlusion_20261104/revision3_20261108/audit.json', 'R3-F: count audits (SE-Occ identical axes, sample flow, frames outside task blocks)', 'labels and saved results'),
    ('research/amodal_occlusion_20261104/revision3_20261108/friedman_exact.json', 'R3-E: exact permutation Friedman test of task-type rejection', 'saved results'),
    ('research/amodal_occlusion_20261104/revision3_20261108/se_iou.json', 'R3-D: region overlap on SE-Occ for comparison with published Swift-Eye values (saved predictions only)', 'SE-Occ results'),
    ('research/amodal_occlusion_20261104/revision3_20261108/centre_diag.json', 'R3-B: centre-offset diagnostics, frozen U-Nets re-run on SE-Occ inputs (no outcome re-scored)', 'SE-Occ results'),
    ('research/amodal_occlusion_20261104/revision3_20261108/centre_window_readout.json', 'R3-B (amendment 2): windowed centre and size readout on SE-Occ (diagnostic)', 'SE-Occ results'),
    ('research/amodal_occlusion_20261104/revision3_20261108/depth_coverage.json', 'R3-C: occlusion depth covered by TTS targets and synthetic arms (TRAIN labels only)', 'TRAIN labels'),
    ('research/amodal_occlusion_20261104/runs/synth_deep_s0/complete.json', 'R3-C: synth_deep seed 0 trained on TRAIN, checkpoint on VAL (amendment 3: one seed)', 'TRAIN, VAL'),
    ('research/amodal_occlusion_20261104/revision3_20261108/synth_deep.json', 'R3-C: synth_deep evaluated post hoc on every reference; decision rule applied', 'all earlier results known'),
    ('research/amodal_occlusion_20261104/revision4_20261111/revision4_plan.md', 'Fourth revision: plan R4-A (blink edge among amodal estimators), written before the analysis', 'all earlier results known'),
    ('research/amodal_occlusion_20261104/revision4_20261111/blink_edge.json', 'R4-A: blink edge, subject-level comparison among amodal estimators (saved TEST blink predictions; no inference)', 'saved TEST predictions'),
    ('research/amodal_occlusion_20261104/revision3_20261108/downstream/downstream3.json', 'R3-A: downstream analysis with amodal baselines on the TEST recordings (amendment 1)', 'TEST recordings'),
]

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def main():
    rows = []
    for item in ITEMS:
        rel, what, seen = item[:3]; use_created = len(item) > 3 and item[3] == 'created'
        p = C.ROOT / rel
        if not p.exists(): rows.append(dict(file=rel, missing=True, event=what)); continue
        rows.append(dict(file=rel, modified=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_ctime if use_created else p.stat().st_mtime)), sha256=sha(p), event=what, data_seen=seen))
    fz = json.loads((O / 'final_freeze.json').read_text(encoding='utf8'))
    extra = dict(freeze_written=fz.get('written') or fz.get('time'), hypotheses_sha256_in_freeze=fz.get('hypotheses_sha256'),
                 prior_use='Before this study, earlier experiments in the same project used unoccluded (state-0) IREye4Task frames of all subjects, including the six test subjects. The present networks are initialised from ImageNet weights only (no weights from that work); the backbone family (ResNet-34 U-Net, 320x240 input) and the optimiser settings were carried over from that work. A label-only audit before the study (occlusion_audit_20261104) computed occlusion counts and the diameter bias of state-5 labels over all 20 subjects, including the test subjects; it motivated the study. No image of an occluded test frame was passed to any model, and no model, threshold or hyperparameter was chosen using test-subject data, before the one-shot TEST evaluation.')
    rows.sort(key=lambda r: r.get('modified', '9999'))
    C.jdump(dict(rows=rows, notes=extra), C.REV / 'timeline.json')
    L = ['# Timeline of decisions and data access', '', 'Times are local file write times, not entries in a public registry. SHA-256 hashes identify the released files; they do not by themselves prove when a file was written.', '',
         '| Time (file written) | Event | Data seen at that point | File | SHA-256 (first 12) |', '|---|---|---|---|---|']
    for r in rows:
        L.append(f"| {r.get('modified', 'missing')} | {r['event']} | {r.get('data_seen', '')} | {r['file'].split('/')[-1]} | {r.get('sha256', '')[:12]} |")
    L += ['', '**Prior use of data.** ' + extra['prior_use']]
    (C.REV / 'timeline.md').write_text('\n'.join(L), encoding='utf8'); print('\n'.join(L))

if __name__ == '__main__':
    main()
