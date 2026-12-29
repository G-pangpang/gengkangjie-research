"""Supplementary Table S1: audit trail of every frozen protocol, annotation set and scoring run (read-only).

  python paper_s1_audit.py --out <json>
For each item: SHA-256 now, the hash recorded at freeze time (where one was recorded) and whether they match, the
freeze time recorded inside the record (or the file's modification time, marked as such), the UTC window of annotation
passes 1 and 2 (from the per-record 'utc' fields), and the modification time of the single scoring output.
Local times are UTC+8.
"""
import json, hashlib, argparse, datetime as dt, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; R = ROOT / 'research'
A = ROOT.parent / '方向A_瞳孔尺度偏差' / 'research' / 'apure_protocol'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def mtime(p): return dt.datetime.fromtimestamp(Path(p).stat().st_mtime).strftime('%Y-%m-%d %H:%M:%S') + ' (file mtime, UTC+8)'


def rec_sha(p):
    if not Path(p).exists(): return None
    t = Path(p).read_text(encoding='utf-8-sig').split()
    return t[0] if t else None


def window(p):
    if not Path(p).exists(): return None
    rows = [json.loads(l) for l in Path(p).read_text(encoding='utf8').splitlines() if l.strip()]
    ts = sorted(r.get('utc') for r in rows if r.get('utc'))
    return dict(records=len(rows), items=len({r['item'] for r in rows}), first_utc=ts[0] if ts else None, last_utc=ts[-1] if ts else None)


def find_time(obj):
    s = json.dumps(obj, ensure_ascii=False)
    m = re.search(r'"(frozen_utc|frozen|frozen_at|date|time|written_utc|created_utc)":\s*"([^"]+)"', s)
    return f'{m.group(2)} (recorded field {m.group(1)})' if m else None


def item(name, path, recorded=None, kind='protocol'):
    p = Path(path); d = dict(name=name, kind=kind, path=str(p.relative_to(ROOT.parent)), sha256=sha(p))
    if recorded: d['recorded_sha256'] = recorded; d['match'] = recorded == d['sha256']
    t = None
    if p.suffix == '.json':
        try: t = find_time(json.loads(p.read_text(encoding='utf-8-sig')))
        except Exception: t = None
    d['time'] = t or mtime(p)
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
    S = R / 'v2_external3_spectrosense_20261111'; AR = R / 'v2_external4_aria_20261112'; P = R / 'v2_external_20261105' / 'pupilext'; V = R / 'v11_dev_20261111'; P1 = R / 'v2_phase1_20261104'
    out = dict(method=[
        item('MH-Canon v1.0 freeze record', P1 / 'mh_canon_freeze.json', kind='freeze'),
        item('Controlled scale sweep protocol (3DeepVOG)', P1 / 'scale_sweep' / 'scale_sweep_protocol.json'),
        item('Controlled scale sweep protocol (RITnet)', P1 / 'scale_sweep' / 'ritnet' / 'protocol.json'),
        item('Rule-based baseline protocol (PuRe, ElSe, ExCuSe)', P1 / 'pure_baseline' / 'pure_protocol.json'),
        item('MH-Canon v1.1 development protocol', V / 'v11_开发协议.md', rec_sha(V / 'v11_开发协议.sha256.txt')),
        item('MH-Canon v1.1 freeze record', V / 'mh_canon_v11_freeze.json', kind='freeze')], external={})
    out['external']['PupilEXT'] = dict(files=[item('protocol', P / 'protocol.json'), item('protocol amendments', P / 'protocol_amendments.json'),
                                              item('annotation set', P / 'annotation_set.json', kind='annotation set'),
                                              item('scoring output (pass 1)', P / 'results_A_before_pass2.json', kind='score')],
                                       pass1=window(P / 'annotations' / 'A_pass1.jsonl'), pass2=window(P / 'annotations' / 'A_pass2.jsonl'))
    apure_prot = json.loads((A / 'protocol.json').read_text(encoding='utf-8-sig'))
    out['external']['APURE'] = dict(files=[item('protocol', A / 'protocol.json'), item('annotation-set freeze record', A / 'annotation_freeze.json', kind='annotation set'),
                                           item('annotation set (core)', A / 'annotation_set_core.json', kind='annotation set'),
                                           item('scoring output', A / 'results_A.json', kind='score')],
                                    protocol_time_field=find_time(apure_prot), pass1=window(A / 'annotations' / 'A_pass1.jsonl'), pass2=window(A / 'annotations' / 'A_pass2.jsonl'))
    for name, D in [('SpectroSense', S), ('Aria', AR)]:
        out['external'][name] = dict(files=[item('protocol', D / '协议_冻结.md', rec_sha(D / '协议_冻结.sha256.txt')),
                                            item('annotation set', D / 'annotation' / 'annotation_set.json', rec_sha(D / 'annotation' / 'annotation_set.sha256.txt'), kind='annotation set'),
                                            item('scoring output', D / 'results_A.json', kind='score')],
                                     protocol_recorded_time=(D / '协议_冻结.sha256.txt').read_text(encoding='utf-8-sig').split(None, 1)[1].strip(),
                                     pass1=window(D / 'annotation' / 'annotations' / 'A_pass1.jsonl'), pass2=window(D / 'annotation' / 'annotations' / 'A_pass2.jsonl'))
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf8'); print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
