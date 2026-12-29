"""Write (once) the APURE annotation-set freeze record: hashes of every file that defines the sampling, the annotation tool and
the C3 prediction, plus the blindness disclosures. Afterwards asserts that none of these files changed.

  python -I apure_freeze_record.py
"""
import json, hashlib, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROT = ROOT / 'research' / 'apure_protocol'
FILES = ['code/apure_sampling.py', 'research/apure_protocol/annotation_set_core.json', 'code/apure_extract_frames.py', 'code/apure_annotate.py',
         'research/apure_protocol/ANNOTATION_GUIDE.md', 'code/apure_c3_prediction.py', 'research/apure_protocol/c3_prediction.json',
         'research/apure_protocol/mp4_container_probe.json', 'research/apure_protocol/audio_stimuli_dump.json']
DRAFT = '..\\双目近红外\\research\\v2_external2_apure_20261111\\假设草案_解压前.md'


def H(p): return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    dest = PROT / 'annotation_freeze.json'
    hashes = {f: H(f) for f in FILES}
    draft = (ROOT / DRAFT).resolve(); draft_sha = hashlib.sha256(draft.read_bytes()).hexdigest()
    expected = (draft.parent / (draft.stem + '.sha256.txt')).read_text(encoding='utf-8-sig').split()[0].lower()   # file carries a UTF-8 BOM
    if dest.exists():
        rec = json.loads(dest.read_text(encoding='utf8')); want = dict(rec['sha256'])
        amend = PROT / 'annotation_freeze_amendments.json'
        if amend.exists():
            for a in json.loads(amend.read_text(encoding='utf8')):
                assert want[a['file']] == a['old_sha256'], a; want[a['file']] = a['new_sha256']
        rec['sha256'] = want
        bad = {f: (rec['sha256'][f], h) for f, h in hashes.items() if rec['sha256'].get(f) != h}
        assert not bad, f'frozen files changed: {bad}'
        print('freeze record verified', rec['frozen_utc']); return
    rec = dict(frozen_utc=datetime.datetime.utcnow().isoformat(timespec='seconds'), stage='APURE annotation set + C3 prediction (direction A)',
               note='First written 2026-11-11T03:44:08Z with a BOM bug in the draft-hash comparison (reported False although the bytes match); rewritten '
                    'minutes later with the fix. No frame was decoded and no frozen input changed in between.',
               sha256=hashes, pre_extraction_draft=dict(path=DRAFT, sha256=draft_sha, matches_recorded_hash=(draft_sha == expected)),
               blindness=['Before this record: file names, sizes, CRC and container metadata (binocular session); audio_stimuli.xlsx (frequency and level only);',
                          'mp4 box structure (video track only, constant 60 fps, no audio, no per-frame timestamps); the published data descriptor (protocol information only; '
                          'its figures with diameters were not transcribed); public Pupil Core camera parameters.',
                          'No APURE frame has been decoded, no detector has been run, no per-subject table (*_dx.xlsx / *_sx.xlsx) has been opened.',
                          'After this record the annotation frames are decoded and written to research/apure_protocol/frames by apure_extract_frames.py; no pixel statistic is '
                          'computed and research team does not view the frames. The human annotator views them through apure_annotate.py only.'],
               deviations_from_draft=['Sampling: stimulus-timing pairs (t, t + 2 s) in the audio recordings + equidistant frames in the baseline recordings, both eyes, '
                                      '360 images + 50 repeats, replacing the draft\'s per-video equidistant random frames (~300). Reason: cover pupil states without viewing frames and '
                                      'give paired post-onset / baseline-phase frames for the downstream analysis; the stimulus onsets are not available before the freeze.',
                                      'Hypotheses Z1-Z3 and the C3 prediction are additions (see 协议修订草案_Z1-Z3.md); Y1-Y5 unchanged.'],
               known_dataset_facts=['20 IDs from 16 persons (4 persons recorded twice under both illuminations; which IDs is not stated): ID-level resampling overstates independence.',
                                    'IDs 1-5 (F and M): low light 8-12 lux; IDs 6-10: high light 95-115 lux.'])
    dest.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding='utf8'); print('freeze record written', rec['frozen_utc'], 'draft hash ok:', rec['pre_extraction_draft']['matches_recorded_hash'])


if __name__ == '__main__':
    main()
