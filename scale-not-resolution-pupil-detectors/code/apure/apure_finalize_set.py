"""After frame extraction: build research/apure_protocol/annotation_set.json = frozen core + per-item PNG sha256 (used by the
annotation tool to verify each frame). Checks that every video decoded to its container frame count and that no item is missing.
Writes once; afterwards asserts unchanged.   python -I apure_finalize_set.py
"""
import json
from pathlib import Path

PROT = Path(__file__).resolve().parent.parent / 'research' / 'apure_protocol'


def main():
    core = json.loads((PROT / 'annotation_set_core.json').read_text(encoding='utf8'))
    logs = [json.loads(l) for l in (PROT / 'frames' / 'extract_log.jsonl').read_text(encoding='utf8').splitlines() if l.strip()]
    by_v = {r['video']: r for r in logs}
    vids = {it['video'] for it in core['items']}
    assert vids <= set(by_v), f'videos not extracted: {sorted(vids - set(by_v))}'
    mism = {v: (by_v[v]['decoded'], by_v[v]['container']) for v in vids if by_v[v]['decoded'] != by_v[v]['container']}
    sha = {}
    for v in vids:
        assert not by_v[v]['missing'], (v, by_v[v]['missing'])
        for k, w in by_v[v]['written'].items(): sha[int(k)] = w
    items = []
    for it in core['items']:
        w = sha[it['item']]; assert w['frame'] == it['frame'] and w['shape'] == [400, 400], (it, w)
        items.append(dict(it, png_sha256=w['sha256']))
    out = dict(core, items=items, extraction=dict(decoder='OpenCV VideoCapture sequential read, BGR->grey, PNG lossless', decoded_vs_container_mismatch=mism,
                                                  log_sha256=__import__('hashlib').sha256((PROT / 'frames' / 'extract_log.jsonl').read_bytes()).hexdigest()))
    dest = PROT / 'annotation_set.json'
    if dest.exists(): assert json.loads(dest.read_text(encoding='utf8')) == json.loads(json.dumps(out)), 'annotation_set.json changed'
    else: dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf8')
    print('items', len(items), 'videos', len(vids), 'decoded!=container:', mism or 'none')


if __name__ == '__main__':
    main()
