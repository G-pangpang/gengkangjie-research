"""Select NEW AEA sequences for the second Aria test (content-blind: uses only sequence names and file sizes).

  python -I aria2_select.py <urls.json> <first_selection.json> <out_json>

Rule (fixed before any new sequence is downloaded or decoded): exclude the 25 sequences of the first Aria test
(research/v2_external4_aria_20261112/selection.json) and the two pilot sequences that were viewed; within each location,
draw 5 of the remaining sequences uniformly at random (seed 20261129), so 5 locations x 5 = 25 new sequences.
Writes names + sizes + sha1 (no URLs).
"""
import json, sys, collections
import numpy as np

PILOT = {'loc2_script5_seq4_rec1', 'loc4_script2_seq6_rec1'}; PER_LOC = 5; SEED = 20261129


def main(js, first, out):
    seqs = json.load(open(js, encoding='utf8'))['sequences']; used = {r['name'] for r in json.load(open(first, encoding='utf8'))['selected']}; assert len(used) == 25
    rng = np.random.default_rng(SEED); by = collections.defaultdict(list)
    for n in sorted(seqs):
        if n in PILOT or n in used or 'main_vrs' not in seqs[n]: continue
        by[n.split('_')[0]].append(n)
    pick = []
    for loc in sorted(by):
        k = min(PER_LOC, len(by[loc])); pick += sorted(rng.choice(by[loc], k, replace=False).tolist())
    rows = [dict(name=n, bytes=seqs[n]['main_vrs']['file_size_bytes'], sha1=seqs[n]['main_vrs']['sha1sum']) for n in pick]
    json.dump(dict(rule=__doc__, excluded_first_test=sorted(used), excluded_pilot=sorted(PILOT), available_per_location={l: len(v) for l, v in sorted(by.items())}, selected=rows,
                   total_GB=round(sum(r['bytes'] for r in rows) / 1e9, 1)), open(out, 'w', encoding='utf8'), indent=1, ensure_ascii=False)
    print('available per location', {l: len(v) for l, v in sorted(by.items())}); print('selected', len(rows), 'total GB', round(sum(r['bytes'] for r in rows) / 1e9, 1))
    for r in rows: print(' ', r['name'], round(r['bytes'] / 1e9, 2), 'GB')


if __name__ == '__main__':
    main(*sys.argv[1:4])
