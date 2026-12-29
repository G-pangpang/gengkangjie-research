"""Step 8 (helper for Table S1 of the v5 supplement): recompute the SHA-256 of every file named in the hash records of the
IMVIA-NIR protocol, the EV-Eye protocol and analysis W, and of the files cited in rows A2, A3, A4 and A6, and compare with the record.
Only reads files; EV-Eye test_run is never touched (the EV-Eye record lists protocol, scripts, manifest and pilot files only).
  C:\\scale_rt\\python\\python.exe -I s8_audit_check.py      -> out/audit_check_v5.json, out/manifest_s8.json
"""
import sys, hashlib, re, datetime
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

P = C.ROOT


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest().upper()


def record(rec, base):
    rows = []
    for ln in rec.read_text(encoding='utf8').splitlines():
        m = re.match(r'^([0-9A-Fa-f]{64})\s+(.+)$', ln.strip())
        if not m: continue
        f = re.sub(r'\s+\(.*\)$', '', m.group(2).strip())
        cands = [Path(f)] if re.match(r'^[A-Za-z]:\\', f) else [base / f, P / f]
        q = next((c for c in cands if c.is_file()), None)
        if q is None:   # e.g. OpenCV cascade files recorded by package version, not stored in the project
            rows.append(dict(file=f, recorded=m.group(1).upper()[:16], now=None, note='not stored in the project; not re-checked')); continue
        assert 'test_run' not in str(q), q
        rows.append(dict(file=str(q.relative_to(P)) if str(q).startswith(str(P)) else str(q), recorded=m.group(1).upper()[:16], now=sha(q)[:16]))
    return rows


def main():
    out = dict(note='hash re-check for Table S1 rows A2, A3, A4, A5 (protocol only), A6', checked_at=datetime.datetime.now().isoformat(timespec='seconds'), records={}, cited={})
    out['records']['imvia_protocol'] = record(P / 'external_imvia_20261209' / '协议_冻结.sha256.txt', P / 'external_imvia_20261209')
    out['records']['evye_protocol'] = record(P / 'external_evye_20261211' / '协议_冻结.sha256.txt', P / 'external_evye_20261211')
    out['records']['W_protocol'] = record(P / 'footprint_public_20261211' / '协议_W.sha256.txt', P / 'footprint_public_20261211')
    a2 = 'pkg/project/research/v2_external6_aria2_20261129/'
    cited = {'A2': {a2 + '协议_冻结.md': 'F1955AE5', a2 + 'annotation/annotation_set.json': 'D3F6FB6B', a2 + 'results_B.json': '7AAB9D8B'},
             'A3': {'external_mrnirp_20261208/协议_冻结.md': 'CD6FBF0F', 'external_mrnirp_20261208/data_manifest.json': '3D44F643',
                    'external_mrnirp_20261208/test/annotation/annotation_set.json': 'D0A5B99D', 'external_mrnirp_20261208/test/pred/predictions.npz': '526AC45F',
                    'external_mrnirp_20261208/test/results/results.json': 'E466479A'},
             'A4': {'external_imvia_20261209/imvia_manifest.json': '47985602', 'external_imvia_20261209/协议_冻结.md': '5F0F0343',
                    'external_imvia_20261209/test/annotation/annotation_set.json': '7C565705', 'external_imvia_20261209/test/frames.npz': 'D4A974B8',
                    'external_imvia_20261209/test/pred/predictions.npz': '8F1A334D', 'external_imvia_20261209/test/annotation/annotations/E_pass1.jsonl': '435CEBBC',
                    'external_imvia_20261209/test/annotation/annotations/E_pass2.jsonl': '2C0E2F3C', 'external_imvia_20261209/test/results/results.json': '91737149'},
             'A5': {'external_evye_20261211/协议_冻结.md': '2E6490DD'},
             'A6': {'footprint_public_20261211/协议_W.md': 'EA890AAA', 'footprint_public_20261211/results_W.json': '985D95DA'}}
    for row, d in cited.items():
        out['cited'][row] = {f: dict(cited=v, now=sha(P / f)[:8], mtime=datetime.datetime.fromtimestamp((P / f).stat().st_mtime).isoformat(timespec='seconds')) for f, v in d.items()}
    bad = [r for k in out['records'].values() for r in k if r['now'] is not None and r['recorded'] != r['now']] + \
          [(f, v) for d in out['cited'].values() for f, v in d.items() if v['cited'] != v['now']]
    out['all_match'] = not bad; out['mismatches'] = bad
    for k, v in out['records'].items(): print(k, len(v), 'files', all(r['recorded'] == r['now'] for r in v if r['now']), 'not checked:', [r['file'] for r in v if not r['now']])
    for row, d in out['cited'].items(): print(row, {Path(f).name: (v['now'], v['mtime'][5:16]) for f, v in d.items()})
    print('ALL MATCH', out['all_match'], bad)
    C.save_json(C.OUT / 'audit_check_v5.json', out); C.finish('s8', __file__)


if __name__ == '__main__':
    main()
