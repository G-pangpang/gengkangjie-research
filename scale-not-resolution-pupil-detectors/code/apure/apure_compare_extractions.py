"""Compare the first extraction (read-count indexing, stops at the first corrupted packet) with the v3 extraction (pts-indexed,
resync). For every item written by both, the PNG sha256 must be identical; otherwise the two indexings disagree.
  python -I apure_compare_extractions.py
"""
import json
from pathlib import Path

PROT = Path(__file__).resolve().parent.parent / 'research' / 'apure_protocol'


def load(p):
    out = {}; vids = {}
    for l in p.read_text(encoding='utf8').splitlines():
        if not l.strip(): continue
        r = json.loads(l); vids[r['video']] = r
        for k, w in r['written'].items(): out[int(k)] = w
    return out, vids


def main():
    a, va = load(PROT / 'frames_v1_readcount' / 'extract_log.jsonl'); b, vb = load(PROT / 'frames' / 'extract_log.jsonl')
    both = sorted(set(a) & set(b)); diff = [k for k in both if a[k]['sha256'] != b[k]['sha256'] or a[k]['frame'] != b[k]['frame']]
    res = dict(items_v1=len(a), items_v3=len(b), compared=len(both), differing=diff, only_v3=sorted(set(b) - set(a)),
               v3_videos_with_failures={v: dict(failed_reads=r['failed_reads'], first_failure_after=r['first_failure_after'], decoded=r['decoded'], container=r['container'])
                                        for v, r in vb.items() if r['failed_reads']},
               v3_pts_mismatch_before_failure={v: r['pts_index_mismatch_before_failure'] for v, r in vb.items() if r['pts_index_mismatch_before_failure']},
               v3_duplicates={v: r['duplicate_indices'] for v, r in vb.items() if r['duplicate_indices']},
               v3_missing={v: r['missing'] for v, r in vb.items() if r['missing']},
               v3_written_after_failure=sorted(int(k) for v, r in vb.items() for k, w in r['written'].items() if w['after_first_failure']))
    (PROT / 'extraction_comparison.json').write_text(json.dumps(res, indent=1), encoding='utf8'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
