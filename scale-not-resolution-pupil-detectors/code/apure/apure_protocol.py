"""APURE pre-registration (direction A): builds research/apure_protocol/protocol.json ONCE (--freeze); afterwards asserts it is
unchanged. --preview prints the specification without writing anything.

  python -I apure_protocol.py --preview | --freeze | --verify
"""
import sys, json, hashlib, datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
ROOT = HERE.parent
PROT = ROOT / 'research' / 'apure_protocol'
BIN = Path(r'<workstation>\双目近红外')
V2 = BIN / 'experiments' / 'v2_geometry_consistency'
FROZEN_FILES = [V2 / n for n in ['mh_canon.py', 'backbones.py', 'backbone_ritnet.py', 'mh_canon_v11.py', 'v11_run.py', 'v11_track.py', 'mh_run.py', 'phase0_predict.py',
                                 'common.py', 'pure_baseline.py', 'pure_env.py', 'scale_sweep.py']] + \
               [BIN / 'research' / 'v2_phase1_20261104' / 'mh_canon_freeze.json', BIN / 'research' / 'v11_dev_20261111' / 'mh_canon_v11_freeze.json']


def H(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def spec():
    import apure_run as R, apure_eval as E
    v11 = json.loads((BIN / 'research' / 'v11_dev_20261111' / 'mh_canon_v11_freeze.json').read_text(encoding='utf8'))
    for n, h in v11['code_sha256'].items(): assert H(V2 / n) == h, f'v1.1 frozen code differs from its freeze record: {n}'
    v10 = json.loads((BIN / 'research' / 'v2_phase1_20261104' / 'mh_canon_freeze.json').read_text(encoding='utf8'))
    for n, h in v10['code_sha256'].items(): assert H(V2 / n) == h, f'v1.0 frozen code differs from its freeze record: {n}'
    pass1 = PROT / 'annotations' / 'A_pass1.jsonl'
    return dict(
        stage='APURE external test (direction A): pre-registration of arms, analyses and decision rules',
        status='Written before any detector touched APURE. Annotation pass 1 was completed before this freeze (the protocol waited for the MH-Canon v1.1 freeze); '
               'research team did not read any annotated value before the freeze (only file integrity: code/apure_check_annotations.py).',
        data=dict(source='APURE (La Rosa et al. 2024, Data 9:43; Zenodo 17914333, CC BY 4.0); F:/瞳孔数据集/APURE/extracted; archive MD5 d41af6ea8af20013605a73dcfa0e576d, 122/122 CRC',
                  structure='20 IDs (1F-10F, 1M-10M) x {audio, baseline} x {left, right} = 80 videos, 400x400, 60 fps',
                  facts=['20 IDs come from 16 persons; 4 persons were recorded under both illuminations and the IDs are not identified: ID-level resampling overstates independence (disclosed).',
                         'IDs 1-5: low light 8-12 lux; IDs 6-10: high light 95-115 lux.',
                         'Stimulus: 2000 Hz tone, 500 ms, every 4 s for about 4 min; onsets only in the per-subject tables ("audio" column).',
                         '4 videos contain corrupted h264 packets (1F audio left; 1M, 2M, 4F baseline left), 192-337 frames each undecodable; decoder v3 for every arm.']),
        annotation=dict(freeze_record=H(PROT / 'annotation_freeze.json'), amendments=H(PROT / 'annotation_freeze_amendments.json'),
                        rules='ANNOTATION_GUIDE.md (identical to PupilEXT rules); states visible / none / unusable; >= 6 boundary clicks; cv2.fitEllipse; annotator A blind to all outputs',
                        pass1=dict(complete_utc='2026-11-11T08:50:27', sha256=H(pass1), items=360),
                        pass2='50 repeat items, >= 12 h after pass 1 (not before 2026-11-11T20:50:27Z); repeatability only, pass 1 stays the reference'),
        annotation_set_sha256=H(PROT / 'annotation_set.json'),
        arms=dict(
            primary='MH-Canon v1.0 (frozen 2026-11-04, mh_canon_freeze.json), 3DeepVOG original weights: H0, H1, MH, MH_pupil, MH_centre_H0flag; '
                    'MH-Canon v1.1 (frozen 2026-11-11, mh_canon_v11_freeze.json): V1 static v11_run.make(m, "v11b") with found (default) and found_any (high recall, '
                    'reported separately), V2 video tracker Tracker(make("original","v11b"), redetect_every=30, rule="c") = "track". Both versions are cited from the monocular paper.',
            secondary=['v1.0 MH with replay_s0/s1/s2 (mean of 3) and RITnet (H0, MH)', 'v1.1 V1 with replay_s0 and RITnet',
                       'PuRe any / t066, PuRe-wide any / t066, ElSe any, ExCuSe any (PyPupilEXT 0.0.1, author defaults; raw and half-pixel-fixed coordinates, the better reported)',
                       'PuReST any / t066 (video, reset per video)', 'Pupil Labs 2D pipeline output in the per-subject tables (diameter, confidence, blink) for C6 and Z4 only'],
            frames=f'annotated frames for every arm; additionally every {R.DENSE_STRIDE}th decodable frame (15 Hz) for {R.DENSE_ARMS}; track and PuReST on every decodable frame (60 Hz)',
            decoder='apure_video.frames v3: OpenCV, index = round(pts * fps / 1000), resynchronisation after corrupted packets; annotated frames are asserted pixel-identical to the frozen PNGs'),
        run=dict(code_sha256=R.code_hashes(), command='python -I code/apure_run.py --workers 2', compute='about 13 GPU/CPU hours single process (dev timing), resumable per (arm, video)'),
        frozen_dependencies={str(p): H(p) for p in FROZEN_FILES},
        eval=dict(code_sha256=H(HERE / 'apure_eval.py'), helpers={n: H(HERE / n) for n in ['xlsx_dump.py', 'apure_video.py']},
                  synthetic_test='code/apure_eval_synthtest.py (fully synthetic data with implanted effects; recovered before the freeze)'),
        definitions=dict(D='annotated major axis = max(w, h) of the fitted ellipse (native px)', s=f'D * 0.6 / d_src, d_src = {E.D_SRC}',
                         M1='accepted and centre error <= 0.1 D over pass-1 visible frames; misses count as failures', diameter='every method: its major axis (native px)',
                         plausibility='diameter-based analyses keep an accepted sample only if its diameter lies within [0.5, 2] x the median accepted diameter of the same method '
                                      'in the same recording; annotated or method pairs with > 50 % change within 2 s are excluded (all methods and the human reference alike)',
                         reference='"track" (v1.1 V2) for proxy analyses; validity: M1 >= 0.95 on the annotations and >= 0.93 in each tertile of annotated s '
                                   '(replaces the draft criterion "own amplitude <= 0.03", which the synthetic test showed to be noise-dominated when the reference rarely fails)',
                         amplitude='ID fixed-effects logistic with log2(s / median s) and its square; amplitude = max - min over p5..p95 of x of the ID-averaged predicted probability'),
        hypotheses={
            'Y1-Y5': 'unchanged from 假设草案_解压前.md (sha256 81bfc32e...): Y1 mismatch stratum (recording median s < 0.6) MH - H0 >= 10 pp with ID-cluster CI lower > 0, "not testable" with < 3 IDs; '
                     'Y2 matched stratum (0.6-1.5) MH - H0 CI lower > -3 pp; Y3 MH >= PuRe any and t066; Y3b MH >= PuReST any and t066; Y4 MH_centre_H0flag false accepts on "none" frames '
                     'within 1 pp of H0; Y5 recording-level Spearman(s, MH - H0) < 0. MH = v1.0 original weights.',
            'Z1a': 'H0 M1 on the annotations: ID fixed-effects logistic with x, x^2, annotated aspect ratio and occlusion flag; LRT of (x, x^2) p < 0.05 (expected power 7-21 %, z1_power_sim.json).',
            'Z1b': 'amplitude A(H0) - A(method) for MH v1.0, v1.1 V1 and track: ID-cluster bootstrap CI lower bound > 0 (same covariates).',
            'Z1c': 'descriptive: H0 M1 low-light IDs minus high-light IDs, and the group coefficient with and without s.',
            'Z1d': 'powered test on every 15 Hz frame: H0 proxy-correct (centre within 0.1 x reference major of the track centre) ~ x + x^2 with ID fixed effects; holds if LRT p < 0.05 and '
                   'the ID-cluster CI lower bound of A(H0) > 0; "not interpretable" if the reference validity fails. MH v1.0 analysed alike (flattening CI reported).',
            'Z2': 'on annotated frames where H0 and track are both M1-correct: slope of log(D_H0 / D_track) on log2(D) with ID fixed effects; holds if the ID-cluster CI excludes 0. '
                  'Same for MH v1.0, v1.1 V1, PuReST (descriptive). Dense analogue reported. Own (D_hat - D)/D slopes descriptive only (errors-in-variables artefact).',
            'Z3': 'evoked dilation (mean 0.5-2.5 s after onset minus mean -0.5-0 s, % of baseline, epochs with >= 50 % valid samples in both windows, >= 5 epochs per recording, ID mean over eyes): '
                  'H0 minus track, ID bootstrap CI excludes 0; direction compared with Z2.',
            'C5a': 'inter-ocular correlation of relative diameter series (15 Hz, both eyes valid, same frame index, Fisher z per recording, ID mean): track minus H0 CI lower > 0.',
            'C5b': f'inter-ocular agreement flag (both accepted and |log(D_L/D_R) - ID median| <= {E.TAU_IO}) as a label-free indicator of "both eyes M1-correct": precision >= 0.90 for track.',
            'C6': 'descriptive with ID-bootstrap CIs: evoked dilation per method (H0, MH, track, PuRe any, Pupil Labs); missingness post minus pre window per method (MNAR); '
                  'human paired frames (member 0.5-2.5 s after the latest onset = post) as reference: method dilation minus human dilation on the same pairs.',
            'Z4': 'descriptive: Pupil Labs data loss (confidence < 0.8 or blink) ~ x + x^2 of the reference size with ID fixed effects (LRT, amplitude, CI).',
            'C3_P2_P3': 'descriptive checks of the frozen c3_prediction.json: median s low-light vs high-light IDs, within-ID p5-p95 span of annotated s. P1/P4 are background only (monocular paper).'},
        onset_and_alignment=dict(sheets='per-subject table, sheet whose name contains "audio" or "stim" (audio) / "baseline"; columns found by header substrings "millisec", "audio", "diam", "conf", "blink"',
                                 mapping='row order = video frame index if the row count is within 2 % of the container frame count, otherwise round(milliseconds * 60 / 1000)',
                                 onsets='rising edges of the "audio" flag; recording used for C6 / Z3 only if the median inter-onset interval is 3.5-4.5 s',
                                 alignment=f'lag maximising the correlation between the valid Pupil Labs diameter and the track major on the 15 Hz grid within +-{E.ALIGN_MAX_LAG} frames; '
                                           f'shift applied if |lag| >= {E.ALIGN_SHIFT_MIN} frames and r >= 0.5; a recording is excluded from C6 / Z3 / Z4 if the lags of its first and last third '
                                           f'differ by more than {E.DRIFT_MAX} frames',
                                 deviation_rule='any table that does not fit these rules is reported and excluded from C6 / Z3 / Z4; no ad hoc parsing'),
        statistics=dict(unit='ID cluster bootstrap (20 IDs)', reps=f'{E.NBOOT} (means, slopes); {E.NBOOT_REFIT} for analyses that refit a logistic model', seed=E.SEED, alpha=0.05,
                        model='IRLS logistic with ridge 1e-4 on non-intercept terms (statsmodels unavailable; no random effects)'),
        fallback=dict(rule='switch the main line to direction B (label-free deployment tool), C2 becomes secondary, if (i) the median within-ID p5-p95 span of annotated s < 1.15, '
                           'or (ii) Z1d is interpretable and fails, or (iii) Z1d is not interpretable and Z1a fails',
                      reason='the original rule "Z1a fails" would trigger regardless of the truth at 7-21 % power (z1_power_sim.json)'),
        deviations_from_draft=['sampling by stimulus-timing pairs + equidistant baseline frames (360 + 50) instead of per-video equidistant random frames (~300)',
                               'Z1-Z4, C5, C6 added after the 2026-11-11 redesign; Y1-Y5 unchanged',
                               'MH-Canon v1.1 (frozen 2026-11-11 by the monocular paper) added as an arm', 'IDs are not persons (disclosed above)',
                               'annotation pass 1 finished before the protocol freeze (protocol waited for v1.1); values not read before the freeze'],
        disclosures=json.loads((ROOT / 'research' / 'RESEARCH_STATE.json').read_text(encoding='utf8'))['apure_blindness'] +
                    ['Development-only analyses used to set this protocol: W0/W1 report, z1_power_sim.json, synthetic test of the evaluation code.'],
        division='Direction A contributions: C2 (within-recording size dependence and its measurement consequences), C5, C6. Cross-device audit, design chart and all method '
                 'development belong to the monocular paper and are cited.')


def main():
    dest = PROT / 'protocol.json'; mode = sys.argv[1] if len(sys.argv) > 1 else '--preview'
    if mode == '--verify':   # every hashed input must be unchanged (descriptive text is not rebuilt)
        rec = json.loads(dest.read_text(encoding='utf8')); s = spec()
        for k in ('run', 'frozen_dependencies', 'eval', 'annotation_set_sha256'): assert rec[k] == json.loads(json.dumps(s[k])), f'changed: {k}'
        assert rec['annotation']['pass1']['sha256'] == s['annotation']['pass1']['sha256'], 'pass-1 annotations changed'
        print('protocol verified', rec['frozen_utc']); return
    s = spec()
    if mode == '--preview': print(json.dumps(s, indent=1, ensure_ascii=False)); return
    assert mode == '--freeze' and not dest.exists(), 'already frozen (use --verify)'
    s['frozen_utc'] = datetime.datetime.utcnow().isoformat(timespec='seconds'); dest.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding='utf8')
    print('PROTOCOL FROZEN', s['frozen_utc'], H(dest))


if __name__ == '__main__':
    main()
