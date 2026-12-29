"""Select AEA sequences for external validation 4 (content-blind: uses only sequence names and file sizes).

  python -I aria_select.py <urls.json> <out_json>

Rule (fixed before any test-sequence frame is decoded): exclude the two pilot sequences that were viewed
(loc2_script5_seq4_rec1, loc4_script2_seq6_rec1); within each location, draw 5 sequences uniformly at random
(seed 20261112), so 5 locations x 5 = 25 sequences. Writes names + sizes + sha1 (no URLs).
(6 per location gave 73.9 GB, above the 50-65 GB the user approved; changed to 5 before any download.)
"""
import json, sys, collections
import numpy as np

PILOT = {'loc2_script5_seq4_rec1', 'loc4_script2_seq6_rec1'}; PER_LOC = 5; SEED = 20261112


def main(js, out):
    seqs = json.load(open(js, encoding='utf8'))['sequences']; rng = np.random.default_rng(SEED)
    by = collections.defaultdict(list)
    for n in sorted(seqs):
        if n in PILOT or 'main_vrs' not in seqs[n]: continue
        by[n.split('_')[0]].append(n)
    pick = []
    for loc in sorted(by):
        k = min(PER_LOC, len(by[loc])); pick += sorted(rng.choice(by[loc], k, replace=False).tolist())
    rows = [dict(name=n, bytes=seqs[n]['main_vrs']['file_size_bytes'], sha1=seqs[n]['main_vrs']['sha1sum']) for n in pick]
    json.dump(dict(rule=__doc__, per_location={l: len(v) for l, v in by.items()}, selected=rows, total_GB=round(sum(r['bytes'] for r in rows) / 1e9, 1)),
              open(out, 'w', encoding='utf8'), indent=1, ensure_ascii=False)
    print('available per location', {l: len(v) for l, v in sorted(by.items())}); print('selected', len(rows), 'total GB', round(sum(r['bytes'] for r in rows) / 1e9, 1))
    print(','.join(r['name'] for r in rows))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
