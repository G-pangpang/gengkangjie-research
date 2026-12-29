"""Entry point of the reproducibility package (added 2026-11-24, after the package build of 2026-11-11).

Python 3.8+, standard library only. Run from the package folder:

    python reproduce.py verify                 # check every packaged file against MANIFEST.json (SHA-256)
    python reproduce.py verify --large DIR     # also check checkpoints/predictions unpacked under DIR (the study folder)
    python reproduce.py summary                # print the headline numbers of the paper from the shipped result files
    python reproduce.py setup ROOT [--results] [--runs]   # lay out code (and results, run metadata) as the scripts expect
    python reproduce.py pipeline               # print the ordered commands of the full pipeline (see REPRODUCE.md)

Nothing here trains or evaluates a model; `setup` only copies files and never overwrites existing ones unless --force is given.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
STUDY = 'research/amodal_occlusion_20261104'   # study folder relative to the project root, as used by every script
ADDENDUM = 'ADDENDUM_20261124.json'            # files added after the package build, with their SHA-256


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_json(name):
    return json.loads((PKG / name).read_text(encoding='utf8'))


# ---------------------------------------------------------------- verify
def cmd_verify(args):
    man = load_json('MANIFEST.json')
    red = {}
    if (PKG / 'REDACTIONS.json').exists():
        red = {r['path']: r['sha256_redacted'] for r in load_json('REDACTIONS.json')['files']}
    ok = redacted = 0
    bad, missing = [], []
    for f in man['files']:
        p = PKG / f['path']
        if not p.exists():
            missing.append(f['path'])
            continue
        s = sha256(p)
        if s == f['sha256']:
            ok += 1
        elif red.get(f['path']) == s:
            redacted += 1
        else:
            bad.append(f['path'])
    print(f'package files: {ok} match MANIFEST.json, {redacted} match their redacted hash (REDACTIONS.json), '
          f'{len(bad)} differ, {len(missing)} missing (of {len(man["files"])})')
    if (PKG / ADDENDUM).exists():
        add = load_json(ADDENDUM)['files']
        aok = 0
        for f in add:
            p = PKG / f['path']
            if not p.exists():
                missing.append(f['path'])
            elif sha256(p) == f['sha256']:
                aok += 1
            else:
                bad.append(f['path'])
        print(f'files added on 2026-11-24 ({ADDENDUM}): {aok} of {len(add)} match')
    for p in bad[:20]:
        print('  DIFFERS', p)
    for p in missing[:20]:
        print('  MISSING', p)
    lbad = []
    if args.large:
        root = Path(args.large)
        lok, lmiss = 0, []
        for f in man['large_files']:
            p = root / f['path']
            if not p.exists():
                lmiss.append(f['path'])
                continue
            if sha256(p) == f['sha256']:
                lok += 1
            else:
                lbad.append(f['path'])
        print(f'large files under {root}: {lok} match, {len(lbad)} differ, {len(lmiss)} not present (of {len(man["large_files"])})')
        for p in lbad[:20]:
            print('  DIFFERS', p)
        if lmiss and len(lmiss) < len(man['large_files']):
            print('  not present (first 10):', ', '.join(lmiss[:10]))
    return 1 if (bad or missing or lbad) else 0


# ---------------------------------------------------------------- summary
def get(obj, path):
    for k in path.split('/'):
        obj = obj[k]
    return obj


SUMMARY = [
    # (label, result file in results/, key path, value reported in the paper)
    ('Training device, heavily occluded frames: TTS', 'revision_20261107__stats_main.json', 'H/H1/absdiam/A_macro', '5.9'),
    ('Training device, heavily occluded frames: visibility-conditioned (CondSeg-style)', 'revision_20261107__stats_main.json', 'H/H1/absdiam/B_macro', '25.1'),
    ('  test subjects in which TTS was lower (H1)', 'revision_20261107__stats_main.json', 'H/H1/absdiam/n_favour', '6 of 6'),
    ('Released EllSeg weights, same frames', 'test__test_report.json', 'hypotheses/H3_tts_vs_ellseg_zeroshot/zs_state5_absdiam', '8.8'),
    ('EllSeg fine-tuned with TTS, same frames', 'revision_20261107__stats_main.json', 'H/H4/absdiam/A_macro', '5.7'),
    ('EllSeg fine-tuned on clean frames only, same frames', 'revision_20261107__stats_main.json', 'H/H4/absdiam/B_macro', '9.9'),
    ('Lid-transplant composites: TTS', 'revision_20261107__ltb__test_report.json', 'table/tts/heavy/absdiam', '6.8'),
    ('Lid-transplant composites: CondSeg-style', 'revision_20261107__ltb__test_report.json', 'table/cond/heavy/absdiam', '27.0'),
    ('Lid-transplant composites: synthetic occlusion', 'revision_20261107__ltb__test_report.json', 'table/synth/heavy/absdiam', '4.7'),
    ('Second device (DK-Occ): TTS', 'dkocc__dkocc_report.json', 'hypotheses/K1_tts_vs_cond/a', '14.8'),
    ('Second device (DK-Occ): CondSeg-style', 'dkocc__dkocc_report.json', 'hypotheses/K1_tts_vs_cond/b', '20.5'),
    ('Second device (DK-Occ): released EllSeg weights', 'dkocc__dkocc_report.json', 'hypotheses/K4_tts_vs_ellseg_zeroshot/b', '12.7'),
    ('Third device (SE-Occ): TTS', 'swifteye__se_report.json', 'hypotheses/E1_tts_vs_cond/a', '10.2'),
    ('Third device (SE-Occ): CondSeg-style', 'swifteye__se_report.json', 'hypotheses/E1_tts_vs_cond/b', '16.7'),
    ('Third device (SE-Occ): synthetic occlusion', 'swifteye__se_report.json', 'hypotheses/E5_tts_vs_synth/b', '11.6'),
    ('Third device (SE-Occ): released EllSeg weights', 'swifteye__se_report.json', 'hypotheses/E6_tts_vs_ellseg_zs/b', '12.2'),
    ('Third device (SE-Occ): PuRe', 'swifteye__se_report.json', 'hypotheses/E3_tts_vs_pure/b', '32.8'),
    ('Next to a closed eye (d = 1): TTS', 'revision4_20261111__blink_edge.json', 'd1/macro/tts', '7.1'),
    ('Next to a closed eye (d = 1): synthetic occlusion', 'revision4_20261111__blink_edge.json', 'd1/macro/synth', '14.5'),
    ('Next to a closed eye (d = 1): released EllSeg weights', 'revision4_20261111__blink_edge.json', 'd1/macro/ellseg_zeroshot', '12.8'),
    ('Next to a closed eye (d = 1): EllSeg fine-tuned, clean frames', 'revision4_20261111__blink_edge.json', 'd1/macro/ellseg_clean', '14.9'),
    ('  subjects in which TTS was lower than synthetic occlusion', 'revision4_20261111__blink_edge.json', 'd1/comparisons/tts_vs_synth/n_lower', '6 of 6'),
]


def cmd_summary(args):
    print('Median diameter error (%), averaged over test subjects (units, users), read from the shipped result files.')
    print(f'{"quantity":78s} {"file value":>10s} {"paper":>8s}  source')
    cache = {}
    for label, fname, key, paper in SUMMARY:
        try:
            if fname not in cache:
                cache[fname] = load_json('results/' + fname)
            v = get(cache[fname], key)
            shown = f'{v:.1f}' if isinstance(v, float) else str(v)
        except (KeyError, FileNotFoundError, TypeError) as exc:
            shown = 'n/a'
            key = f'{key} ({type(exc).__name__})'
        print(f'{label:78s} {shown:>10s} {paper:>8s}  results/{fname} :: {key}')
    bl = load_json('results/revision4_20261111__blink_edge.json')['d1']['macro']
    red = [1 - bl['tts'] / bl[k] for k in ('synth', 'ellseg_zeroshot', 'ellseg_clean')]
    print(f'Mean reduction next to a closed eye relative to the three amodal baselines: {min(red) * 100:.0f}-{max(red) * 100:.0f}%')
    return 0


# ---------------------------------------------------------------- setup
def place(src, dst, force, log):
    if dst.exists() and not force:
        log['skipped'] += 1
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    log['copied'] += 1


def cmd_setup(args):
    root = Path(args.root).resolve()
    study = root / STUDY
    log = dict(copied=0, skipped=0)
    for p in sorted((PKG / 'code').iterdir()):
        place(p, root / 'experiments' / p.name, args.force, log)
    # results/ and preregistration/ were flattened when packaged ('/' -> '__'); restore the original relative paths.
    # Pre-specification files are always restored: the test-set scripts check that they exist.
    subs = ['preregistration'] + (['results'] if args.results else [])
    for sub in subs:
        for p in sorted((PKG / sub).iterdir()):
            place(p, study / p.name.replace('__', '/'), args.force, log)
    if args.runs:
        for p in sorted((PKG / 'runs').rglob('*')):
            if p.is_file():
                place(p, study / 'runs' / p.relative_to(PKG / 'runs'), args.force, log)
    mapping = PKG / 'splits' / 'teyed_lpw_mapping.json'
    if mapping.exists():
        place(mapping, root / 'data/cache/teyed_lpw/lpw_mapping.json', args.force, log)
    for d in ('data/cache', 'data/raw', 'data/external', STUDY):
        (root / d).mkdir(parents=True, exist_ok=True)
    print(f'project root: {root}')
    print('  experiments/ <- code/')
    print(f'  {STUDY}/ <- preregistration/' + (', results/' if args.results else '') + (', runs/ (metadata)' if args.runs else '')
          + ' (original relative paths restored)')
    print(f'  files copied: {log["copied"]}, already present and kept: {log["skipped"]}')
    if args.results:
        print('  Note: with the shipped results in place, the single-evaluation test scripts refuse to run (they never overwrite a result).')
    print('Next: see REPRODUCE.md for the data layout and the pipeline.')
    return 0


# ---------------------------------------------------------------- pipeline
def cmd_pipeline(args):
    text = (PKG / 'REPRODUCE.md').read_text(encoding='utf8')
    start = text.find('## 4.')
    end = text.find('## 5.', start)
    print(text[start:end].strip() if start >= 0 else 'See REPRODUCE.md.')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    v = sub.add_parser('verify', help='check packaged files (and optionally large files) against MANIFEST.json')
    v.add_argument('--large', metavar='DIR', help='study folder containing the unpacked checkpoints and predictions')
    sub.add_parser('summary', help='print the headline numbers from the shipped result files')
    s = sub.add_parser('setup', help='lay out code and results in the folder structure expected by the scripts')
    s.add_argument('root', help='project root to create or complete')
    s.add_argument('--results', action='store_true', help='also restore the shipped result files (level 2: recompute from results)')
    s.add_argument('--runs', action='store_true', help='also restore run metadata (use with the released checkpoints, level 3)')
    s.add_argument('--force', action='store_true', help='overwrite files that already exist')
    sub.add_parser('pipeline', help='print the ordered pipeline commands')
    args = ap.parse_args()
    return dict(verify=cmd_verify, summary=cmd_summary, setup=cmd_setup, pipeline=cmd_pipeline)[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
