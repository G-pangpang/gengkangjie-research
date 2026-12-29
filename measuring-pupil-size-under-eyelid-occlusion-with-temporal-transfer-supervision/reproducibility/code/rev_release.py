"""Build a reviewer-accessible reproducibility package (research/amodal_occlusion_20261104/release/). Copies code, protocols,
pre-registration files, split and frame lists, configurations, environment versions, result JSONs and figure scripts; lists large
files (checkpoints, per-frame predictions, frame caches) with SHA-256 so they can be uploaded separately. Does not modify sources."""
import sys, json, shutil, hashlib, subprocess, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev_common as C, amodal_train as M

REL = C.OUT / 'release'

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def cp(src, dst_rel):
    d = REL / dst_rel; d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, d); return dict(path=dst_rel, sha256=sha(d), bytes=d.stat().st_size)

def main():
    if REL.exists(): shutil.rmtree(REL)
    REL.mkdir(parents=True); man = dict(built=time.strftime('%Y-%m-%d %H:%M:%S'), files=[], large_files=[])
    E = C.ROOT / 'experiments'
    for p in sorted(E.glob('amodal_*.py')) + sorted(E.glob('rev_*.py')) + sorted(E.glob('rev2_*.py')) + sorted(E.glob('rev3_*.py')) + sorted(E.glob('rev4_*.py')) + sorted(E.glob('run_*.ps1')): man['files'].append(cp(p, f'code/{p.name}'))
    for rel in ['protocol.json', 'test_hypotheses.json', 'final_freeze.json', 'classical_prereg.json', 'blink_prereg.json', 'dkocc/dkocc_hypotheses.json',
                'revision_20261107/revision_prereg.json', 'revision_20261107/revision_plan.md', 'revision_20261107/timeline.md', 'revision_20261107/timeline.json',
                'revision2_20261108/revision2_plan.md', 'swifteye/swifteye_hypotheses.json', 'revision2_20261108/swifteye_provenance.md', 'revision3_20261108/revision3_plan.md', 'revision4_20261111/revision4_plan.md']:
        p = C.OUT / rel
        if p.exists(): man['files'].append(cp(p, f'preregistration/{rel.replace("/", "__")}'))
    for p in sorted(C.OUT.glob('*.json')) + sorted((C.OUT / 'test').glob('*.json')) + sorted((C.OUT / 'test').glob('*.md')) + sorted((C.OUT / 'dkocc').glob('*.json')) + sorted((C.OUT / 'blink').glob('*.json')) + sorted(C.REV.glob('*.json')) + sorted((C.REV / 'ltb').glob('*.json')) + sorted((C.REV / 'downstream').glob('*.json')) + sorted((C.OUT / 'revision2_20261108').glob('*.json')) + sorted((C.OUT / 'revision2_20261108').glob('*.md')) + sorted((C.OUT / 'swifteye').glob('se_*.json')) + sorted((C.OUT / 'revision3_20261108').glob('*.json')) + sorted((C.OUT / 'revision3_20261108/qa').glob('*.json')) + sorted((C.OUT / 'revision3_20261108/downstream').glob('*.json')) + sorted((C.OUT / 'revision3_20261108/downstream').glob('*.csv')) + sorted((C.OUT / 'revision4_20261111').glob('*.json')):
        if p.stat().st_size < 50e6: man['files'].append(cp(p, f'results/{p.relative_to(C.OUT).as_posix().replace("/", "__")}'))
    man['files'].append(cp(C.ROOT / 'data/cache/amodal_ire/manifest.json', 'splits/amodal_ire_manifest.json'))
    # frame lists: every evaluated TEST frame (subject, label row, state, category, reference gap)
    ds = C.dataset('test'); idx = np.load(C.OUT / 'test/tts_s0_pred.npz')['idx']
    fl = REL / 'splits/test_frames.csv'; fl.parent.mkdir(parents=True, exist_ok=True)
    with open(fl, 'w', encoding='utf8') as f:
        f.write('cache_index,subject,label_row,state,category,reference_gap\n')
        for i in idx: f.write(f"{i},{ds.m['subject'][i]},{ds.m['row'][i]},{ds.m['state'][i]},{M.CAT_NAMES[ds.cat[i]]},{ds.m['target_gap'][i]}\n")
    man['files'].append(dict(path='splits/test_frames.csv', sha256=sha(fl), bytes=fl.stat().st_size))
    z = np.load(C.ROOT / 'data/cache/dkocc/meta.npz')
    with open(REL / 'splits/dkocc_frames.csv', 'w', encoding='utf8') as f:
        f.write('index,recording,subject_unit,frame,kind,occlusion_fraction,reference_gap\n')
        for i in range(len(z['rec'])): f.write(f"{i},{z['rec'][i]},{z['subject'][i]},{z['frame'][i]},{z['kind'][i]},{z['occ'][i]:.4f},{z['gap'][i]}\n")
    man['files'].append(dict(path='splits/dkocc_frames.csv', sha256=sha(REL / 'splits/dkocc_frames.csv')))
    cfg = dict(CFG=M.CFG, ARMS=M.ARMS, SAMPLE_P=M.SAMPLE_P.tolist(), CAT_NAMES=M.CAT_NAMES,
               augmentation=dict(flip=0.5, scale='log-uniform 0.85-1.15', rotation_deg='uniform -10..10', translation_px='uniform -40..40 (640 scale)', gamma='log-uniform 0.7-1.4',
                                 contrast='uniform 0.8-1.2', brightness='uniform -20..20 (of 255)', blur='p=0.2, sigma 0.8', noise='p=0.3, sd 0.02'),
               losses=dict(seg='BCE + Dice on eye opening, visible pupil, visible iris', presence='0.2 * BCE', cond='BCE + Dice of rendered ellipse x opening vs visible mask (tau 2.0)',
                           ellipse='pseudo-Huber centre (scale 4 px) + 5 |rho| + 2 |e| ; clean weight 1, TTS weight 0.7 (gap 1) / 0.5 (gap 2)', uncertainty='0.1 * Laplace NLL on detached errors'),
               synthetic_band_remap='amodal_train2.synth_occlude (p 0.5 on clean frames, 30-75% of pupil height)', paste='amodal_train3 (revision): attempted on every clean frame, f in [0.2, 0.95]', synth_deep='amodal_train4 (third revision): as synthetic, 30-95% of pupil height, seed 0 only',
               checkpoint_rule='best VAL score (mean subject-macro C5 over clean, lid-contact, heavily occluded), evaluated every 3000 steps (U-Net arms) or 1500 steps (EllSeg fine-tuning)', seeds=[0, 1, 2])
    (REL / 'config/training_config.json').parent.mkdir(parents=True, exist_ok=True); (REL / 'config/training_config.json').write_text(json.dumps(cfg, indent=1), encoding='utf8')
    for venv in ['.venv-deep', '.venv-benchmark']:
        py = C.ROOT / venv / 'Scripts/python.exe'
        if py.exists():
            r = subprocess.run([str(py), '-m', 'pip', 'freeze'], capture_output=True, text=True); (REL / f'env/{venv}_pip_freeze.txt').parent.mkdir(parents=True, exist_ok=True)
            (REL / f'env/{venv}_pip_freeze.txt').write_text(r.stdout, encoding='utf8')
            r = subprocess.run([str(py), '-c', 'import sys, platform; print(sys.version); print(platform.platform())'], capture_output=True, text=True); (REL / f'env/{venv}_python.txt').write_text(r.stdout, encoding='utf8')
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], capture_output=True, text=True); (REL / 'env/gpu.txt').write_text(r.stdout, encoding='utf8')
    except Exception: pass
    for run in sorted((C.OUT / 'runs').glob('*')):
        for f in ['best.pt', 'complete.json', 'history.json']:
            p = run / f
            if p.exists(): man['large_files' if f == 'best.pt' else 'files'].append(dict(path=f'runs/{run.name}/{f}', sha256=sha(p), bytes=p.stat().st_size) if f == 'best.pt' else cp(p, f'runs/{run.name}/{f}'))
    for p in sorted((C.OUT / 'test').glob('*_pred.npz')) + sorted((C.OUT / 'dkocc/preds').glob('*.npy')) + sorted((C.REV / 'preds').glob('*')) + sorted((C.REV / 'ltb').glob('*.npz')) + sorted((C.OUT / 'swifteye/preds').glob('*.npy')) + sorted((C.OUT / 'revision3_20261108/preds').glob('*.npz')) + sorted((C.OUT / 'revision3_20261108/downstream').glob('*.npz')) + sorted((C.REV / 'downstream').glob('*.npz')):
        man['large_files'].append(dict(path=p.relative_to(C.OUT).as_posix(), sha256=sha(p), bytes=p.stat().st_size))
    (REL / 'MANIFEST.json').write_text(json.dumps(man, indent=1), encoding='utf8')
    readme = ['# Reproducibility package: amodal pupil estimation under real eyelid occlusion', '',
              'Contents: `code/` (all scripts), `preregistration/` (protocols and pre-specification files with their history; see `timeline.md`),',
              '`splits/` (subject split, every evaluated test frame and DK-Occ frame), `config/` (training configuration, augmentation, losses, checkpoint rule),',
              '`env/` (pip freeze, Python, GPU), `results/` (all result JSON files behind the tables and figures), `runs/` (run metadata and VAL histories).',
              'Checkpoints (`best.pt`), per-frame predictions and frame caches are listed in `MANIFEST.json` (`large_files`) with SHA-256 and are distributed separately.',
              'Raw data: IREye4Task (IEEE DataPort, CC BY), TEyeD and LPW, from their authors.', '',
              '## Regenerating tables and figures', '| Item | Script | Output |', '|---|---|---|',
              '| Fig. 2 (label bias, visibility assumption) | amodal_mechanism.py, rev_fig3b.py | mechanism_val.json, revision_20261107/fig3b_motion.json |',
              '| Table 2, Fig. 3 (main TEST) | amodal_test_eval.py, amodal_test_report.py, rev_ellseg_zs.py, rev_stats.py | test/test_results.json, test/test_report.json, revision_20261107/stats_main.json |',
              '| Table 2, size priors and arc fit (P1) | rev_priors.py | revision_20261107/priors_test.json |',
              '| Real-lid paste arm (H2b; Tables 2, 3, 6) | amodal_train3.py, rev_newarms.py, rev_paste_summary.py | revision_20261107/paste_summary.json, revision_20261107/stats_main.json |',
              '| TTS + synthetic across references (post hoc, descriptive; Sections 6.2, 6.7, Tables 4, 6) | rev_tts_synth.py | revision_20261107/tts_synth_descriptive.json |',
              '| EllSeg learning-rate check (N2) | amodal_train3.py, rev_newarms.py | runs/ellseg_*_lr*/history.json |',
              '| Table 3, Fig. 4 (lid-transplant composites, L1-L5) and shift diagnostic | rev_ltb.py, rev_ltb_shift.py | revision_20261107/ltb/*_results.json, *_report.json, revision_20261107/ltb_shift_*.json |',
              '| Table 4, Fig. 5 (deep occlusion) | amodal_eval_deep.py, rev_deep.py | deep_eval_test.json, revision_20261107/deep_rev.json |',
              '| Fig. S1, Table S8 (risk-coverage, task rejection) | amodal_uncertainty_test.py, rev_uncert.py | uncertainty_test.json, revision_20261107/uncert_rev.json |',
              '| Table 5, Fig. 6 (blinks) | amodal_blink_prepare.py, amodal_blink_eval.py, rev_blink.py | blink/test_results.json, revision_20261107/blink_rev.json |',
              '| Task-evoked responses (DS1, Section 6.5) | rev_downstream.py | revision_20261107/downstream/downstream_results.json |',
              '| Table 6, Fig. 7 (DK-Occ) | amodal_dik_*.py, rev_dk.py | dkocc/*.json, revision_20261107/dk_rev.json |', '| Fig. S2 (scaling test, S1) | rev_scale.py | revision_20261107/scale_test.json |',
              '| Classical detectors | amodal_classical.py, rev_classical.py | test/classical_results.json, dkocc/classical_results.json, revision_20261107/classical_split.json |',
              '| Reference noise (Table S5) | amodal_baselines.py, rev_refnoise.py | baselines_val.json, revision_20261107/refnoise.json |',
              '| Timeline (Table S6) | rev_timeline.py | revision_20261107/timeline.md |', '| Figures | amodal_figures.py, rev_figures.py | paper/figs |',
              '| Second revision: eye-motion compensation (Section 6.4, Table S7) | rev2_motion.py | revision2_20261108/motion.json |',
              '| Second revision: Table S22 (pre-specified tests), task rejection (Table S8), blink accounting (Table S11), task-level agreement (Table S12), DK-Occ identity clusters (Table S10) | rev2_stats.py | revision2_20261108/registered_tests.json, table7.md, task_rejection.json, blink_accounting.json, downstream_agreement.json, dk_clusters.json |',
              '| Second revision: supplementary tables S4-S14 | rev2_supp.py | revision2_20261108/supp_tables.md |',
              '| Third device SE-Occ (Section 6.7, Tables 7, S13, S14): cache, one-shot evaluation, decisions, post hoc | amodal_se_prepare.py, amodal_se_eval.py (run, decide), amodal_se_posthoc.py | swifteye/se_results.json, se_report.json, se_posthoc.json; data: Swift-Eye test_data.zip (SHA-256 in swifteye_provenance.md) |',
              '| Third revision: plan and amendments | - | revision3_20261108/revision3_plan.md |',
              '| Third revision: depth covered by TTS targets and synthetic arms (Note S4, Table S15) | rev3_depth.py, amodal_train4.py --qa | revision3_20261108/depth_coverage.json, qa/synth_deep_qa.json |',
              '| Third revision: deep synthetic occlusion arm on every reference (Section 6.3, Note S4, Table S16, Fig. 8) | amodal_train4.py, rev3_newarm.py (infer, report), rev3_figure.py | revision3_20261108/synth_deep.json, summary_figure.json |',
              '| Third revision: downstream analysis with amodal baselines (Section 6.5, Note S5, Table S17) | rev3_downstream.py (infer, analyze) | revision3_20261108/downstream/downstream3.json, blocks.csv |',
              '| Third revision: centre-offset diagnostics on SE-Occ (Section 6.7, Note S6, Tables S18, S19) | rev3_centre.py, rev3_centre2.py, rev3_tables.py | revision3_20261108/centre_diag.json, centre_window_readout.json |',
              '| Third revision: region overlap vs published Swift-Eye values (Note S7, Table S20); count audits; exact Friedman test | rev3_cpu.py (iou, audit, friedman) | revision3_20261108/se_iou.json, audit.json, friedman_exact.json |',
              '| Fourth revision: blink edge among amodal estimators (Section 6.5, Note S8, Table S21) | rev4_blinkedge.py | revision4_20261111/blink_edge.json |']
    (REL / 'README.md').write_text('\n'.join(readme), encoding='utf8')
    print('files', len(man['files']), 'large', len(man['large_files']), 'large GB', round(sum(f['bytes'] for f in man['large_files']) / 1e9, 2))
    review_copy()

def review_copy():
    """Third revision: reviewer copy (release_review/) with local absolute paths redacted. The original release/ and its hashes are
    kept unchanged; every changed file is listed in REDACTIONS.json with its original and new SHA-256."""
    import re
    RV = C.OUT / 'release_review'
    if RV.exists(): shutil.rmtree(RV)
    shutil.copytree(REL, RV)
    owner = ''.join(map(chr, (0x803F, 0x5EB7, 0x6770)))   # local drive folder name, built from code points so that no name appears in this file
    pats = [re.compile(r'[A-Za-z]:[\\/]+Users[\\/]+[^\s`"\'|]+'), re.compile('[A-Za-z]:[\\\\/]+' + owner + '[^\\s`"\'|]*'), re.compile(r'file:///[A-Za-z]:/[^\s`"\'|]+'),
            re.compile(owner), re.compile(r'(?<![A-Za-z])<local path removed>(?![A-Za-z])')]
    log = []
    for p in sorted(RV.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in ('.md', '.json', '.py', '.ps1', '.txt', '.csv', '.log'): continue
        try: s = p.read_text(encoding='utf8')
        except UnicodeDecodeError: continue
        n = 0; s2 = s
        for pat in pats: s2, k = pat.subn('<local path removed>', s2); n += k
        if n:
            old = sha(p); p.write_text(s2, encoding='utf8'); log.append(dict(path=p.relative_to(RV).as_posix(), replacements=n, sha256_original=old, sha256_redacted=sha(p)))
    (RV / 'REDACTIONS.json').write_text(json.dumps(dict(note='Local absolute paths replaced by "<local path removed>"; originals unchanged in the full package, hashes in MANIFEST.json refer to the originals.', files=log), indent=1), encoding='utf8')
    left = [p.relative_to(RV).as_posix() for p in RV.rglob('*') if p.is_file() and p.suffix.lower() in ('.md', '.json', '.py', '.ps1', '.txt', '.csv') and re.search(owner + r'|(?<![A-Za-z])<local path removed>(?![A-Za-z])', p.read_text(encoding='utf8', errors='ignore'))]
    print('review copy: redacted files', len(log), 'remaining matches', left)

if __name__ == '__main__':
    main()
