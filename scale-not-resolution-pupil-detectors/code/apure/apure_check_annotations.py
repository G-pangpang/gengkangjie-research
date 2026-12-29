"""Integrity check of the annotation files WITHOUT reading their content values (no sizes, no states are printed):
parseable lines, truncated last line, duplicates, adherence to the frozen presentation order, tool hash, and PNG frame hashes.
Before the protocol freeze research team must not look at annotated pupil sizes or state counts.
  python -I apure_check_annotations.py [--repair-truncated]
--repair-truncated: if (and only if) the LAST line is an incomplete JSON fragment (power loss mid-write), move it to
  annotations/<file>.truncated_<utc>.txt so that the tool can resume; the image is then simply annotated again.
"""
import sys, json, hashlib, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROT = HERE.parent / 'research' / 'apure_protocol'


def check(path, order, repair):
    raw = path.read_bytes(); lines = raw.split(b'\n'); recs = []; bad = []
    for i, l in enumerate(lines):
        if not l.strip(): continue
        try: recs.append(json.loads(l.decode('utf8')))
        except Exception: bad.append(i)
    items = [r['item'] for r in recs]
    info = dict(file=path.name, parsed=len(recs), bad_line_indices=bad, ends_with_newline=raw.endswith(b'\n'), duplicates=len(items) - len(set(items)),
                follows_order=items == order[:len(items)], remaining=len(order) - len(set(items)), tool_sha=sorted({r.get('tool_sha256', '')[:12] for r in recs}),
                first_utc=recs[0].get('utc') if recs else None, last_utc=recs[-1].get('utc') if recs else None)
    nonempty = [i for i, l in enumerate(lines) if l.strip()]
    if repair and bad and bad == [nonempty[-1]]:
        frag = lines[bad[0]]; stamp = datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%S')
        (path.parent / f'{path.stem}.truncated_{stamp}.txt').write_bytes(frag)
        good = b''.join(l + b'\n' for i, l in enumerate(lines) if l.strip() and i != bad[0]); path.write_bytes(good); info['repaired'] = True
    return info


def main():
    aset = json.loads((PROT / 'annotation_set.json').read_text(encoding='utf8'))
    out = {}
    for k, order in ((1, aset['pass1_order']), (2, aset['pass2_order'])):
        p = PROT / 'annotations' / f'A_pass{k}.jsonl'
        if p.exists(): out[f'pass{k}'] = check(p, order, '--repair-truncated' in sys.argv)
    out['current_tool_sha'] = hashlib.sha256((HERE / 'apure_annotate.py').read_bytes()).hexdigest()[:12]
    out['png_hash_mismatches'] = [it['item'] for it in aset['items'] if hashlib.sha256((PROT / 'frames' / f"{it['item']:04d}.png").read_bytes()).hexdigest() != it['png_sha256']]
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
