"""Second Aria test (research/v2_external6_aria2_20261129): label-free step 0 and the stratified annotation set.

  python -I aria2_step0.py sample     decode the step-0 frames (content-blind; nobody views them)
  python    aria2_step0.py diag       frozen MH-Canon v1.0 (3DeepVOG original weights) on every step-0 image -> s_hat
  python -I aria2_step0.py build      stratified annotation set from the step-0 output (no labels exist yet)

Every sub-command first checks the frozen protocol hash, so nothing is decoded before the protocol is frozen.

sample: per sequence the eye-tracking records (VRS stream 211-1, headers only) are split into 60 equal index bins and one
        record per bin is drawn (seed 20261130); each 640x240 frame gives a left and a right 320x240 eye image:
        25 x 60 x 2 = 3,000 images, written as lossless PNG with sha256.
diag:   s_hat = D_hat x s1 / d_src with s1 = 1 (320x240 image, 320x240 view), d_src = 43.9257; D_hat = larger axis of the
        candidate selected by v1.0. An image has an estimate when v1.0 reports a pupil and that axis pair is finite
        (same rule as paper_scale_diagnosis.py); otherwise it is 'none'.
build:  per sequence 12 images: 5 with s_hat < 0.6 ('low'), 5 with s_hat >= 0.6 ('high'), 2 'none' (seed 20261202).
        A stratum that is short is filled from strata with images left, in the order low, high, none; an image always
        keeps its own stratum. Population and sample counts per (sequence, stratum) are stored for weighting.
        50 repeat items; shuffled pass orders. Strata are stored in strata.json, not in annotation_set.json.
"""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I drops the script directory
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'research' / 'v2_external6_aria2_20261129'
S0 = D / 'step0'; ANN = D / 'annotation'; VRS = Path(r'F:\瞳孔数据集\Aria\vrs')
SEED_SAMPLE = 20261130; SEED_BUILD = 20261202; BINS = 60; QUOTA = dict(low=5, high=5, none=2); ORDER = ['low', 'high', 'none']; REPEAT = 50
D_SRC = 43.925716400146484; THR = 0.6


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen():
    assert sha(D / '协议_冻结.md') == (D / '协议_冻结.sha256.txt').read_text(encoding='utf-8-sig').split()[0], 'protocol not frozen or changed'


def dump(p, obj):
    Path(p).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding='utf8')
    h = sha(p); Path(str(p).rsplit('.', 1)[0] + '.sha256.txt').write_text(h + '\n', encoding='utf8'); print(Path(p).name, 'sha256', h, flush=True)


def sample():
    import cv2, aria_set as AS
    dest = S0 / 'step0_items.json'; assert not dest.exists(), 'step-0 sample already drawn'
    names = [r['name'] for r in json.loads((D / 'selection.json').read_text(encoding='utf8'))['selected']]; assert len(names) == 25
    rng = np.random.default_rng(SEED_SAMPLE); fr = S0 / 'frames'; fr.mkdir(parents=True, exist_ok=True); items = []
    for i, n in enumerate(names):
        p = VRS / f'{n}.vrs'; idx = AS.et_index(p)
        for b in np.array_split(np.arange(len(idx)), BINS):
            k = int(rng.choice(b)); off, size, ts, comp, usize = idx[k]
            img = AS.decode(p, off, size, comp, usize); assert img is not None and img.shape == (240, 640), (n, k)
            for half, sl in [('L', slice(0, 320)), ('R', slice(320, 640))]:
                it = dict(item=len(items), seq=n, loc=n.split('_')[0], record=k, n_records=len(idx), timestamp=ts, half=half); fn = f"{it['item']:05d}.png"
                (fr / fn).write_bytes(cv2.imencode('.png', np.ascontiguousarray(img[:, sl]))[1].tobytes())
                it['file'] = fn; it['file_sha256'] = sha(fr / fn); items.append(it)
        print(f'sequence {i + 1}/{len(names)}', n, 'ET records', len(idx), flush=True)
    dump(dest, dict(seed=SEED_SAMPLE, bins=BINS, n_items=len(items), items=items))


def diag():
    import cv2, torch
    import mh_canon as MH, backbones as BB, mh_run as MR
    dest = S0 / 'step0_v10.npz'; assert not dest.exists(), 'step-0 diagnosis already run'
    assert sha(S0 / 'step0_items.json') == (S0 / 'step0_items.sha256.txt').read_text(encoding='utf8').split()[0]
    items = json.loads((S0 / 'step0_items.json').read_text(encoding='utf8'))['items']; torch.set_num_threads(2)
    assert abs(MR.d_src() - D_SRC) < 1e-3, MR.d_src()
    m = MH.MHCanon(BB.DeepVOG('original'), MR.d_src()); acc = {k: [] for k in MH.MHCanon.FIELDS}
    for j, it in enumerate(items):
        b = (S0 / 'frames' / it['file']).read_bytes(); assert hashlib.sha256(b).hexdigest() == it['file_sha256'], it['file']
        r = m(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE))
        for k in acc: acc[k].append(r[k])
        if (j + 1) % 100 == 0: print(f'done {j + 1}/{len(items)}', flush=True)
    z = {k: np.array(v) for k, v in acc.items()}; n = len(items)
    ax = z['axes3'][np.arange(n), z['pick']]; maj = np.where(np.isfinite(ax).all(-1), np.nanmax(ax, -1), np.nan)
    est = z['found'].astype(bool) & np.isfinite(maj); shat = np.where(est, maj / D_SRC, np.nan)
    here = Path(__file__).parent; code = json.dumps({f: sha(here / f) for f in ['aria2_step0.py', 'aria_set.py', 'mh_canon.py', 'mh_run.py', 'backbones.py']})
    np.savez_compressed(dest, has_estimate=est, s_hat=shat, code_sha256=code, **z)
    (S0 / 'step0_v10.sha256.txt').write_text(sha(dest) + '\n', encoding='utf8')
    print('step0 images', n, 'with estimate', int(est.sum()), 'none', int((~est).sum()), flush=True)   # counts only; no stratum shares are printed before the set is built


def build():
    dest = ANN / 'annotation_set.json'; assert not dest.exists(), 'annotation set already built'
    assert sha(S0 / 'step0_v10.npz') == (S0 / 'step0_v10.sha256.txt').read_text(encoding='utf8').split()[0]
    items = json.loads((S0 / 'step0_items.json').read_text(encoding='utf8'))['items']; z = np.load(S0 / 'step0_v10.npz')
    est, shat = z['has_estimate'], z['s_hat']; strat = np.where(~est, 'none', np.where(shat < THR, 'low', 'high'))
    rng = np.random.default_rng(SEED_BUILD); fr = ANN / 'frames'; fr.mkdir(parents=True, exist_ok=True); out = []; meta = []; counts = {}
    for n in sorted({it['seq'] for it in items}):
        pool = {s: [it['item'] for it in items if it['seq'] == n and strat[it['item']] == s] for s in ORDER}
        pool = {s: rng.permutation(v).tolist() for s, v in pool.items()}; take = {s: pool[s][:QUOTA[s]] for s in ORDER}; rest = {s: pool[s][QUOTA[s]:] for s in ORDER}
        short = sum(QUOTA.values()) - sum(len(v) for v in take.values())
        for s in ORDER:
            k = min(short, len(rest[s])); take[s] += rest[s][:k]; short -= k
        assert short == 0, n
        counts[n] = {s: dict(population=len(pool[s]), sampled=len(take[s])) for s in ORDER}
        for s in ORDER:
            for src in take[s]:
                it = items[src]; new = len(out); fn = f'{new:04d}.png'; shutil.copyfile(S0 / 'frames' / it['file'], fr / fn); assert sha(fr / fn) == it['file_sha256']
                out.append(dict(item=new, seq=n, loc=it['loc'], record=it['record'], n_records=it['n_records'], timestamp=it['timestamp'], half=it['half'], file=fn, file_sha256=it['file_sha256']))
                meta.append(dict(item=new, step0_item=src, stratum=s, s_hat=None if not est[src] else float(shat[src]), weight=len(pool[s]) / len(take[s])))
    order = rng.permutation(len(out)).tolist(); out = [dict(out[j], item=i) for i, j in enumerate(order)]; meta = [dict(meta[j], item=i) for i, j in enumerate(order)]   # item ids carry no stratum order
    for i, it in enumerate(out):
        tmp = fr / f'tmp_{i:04d}.png'; (fr / it['file']).rename(tmp); it['file'] = tmp.name
    for i, it in enumerate(out):
        fn = f'{i:04d}.png'; (fr / it['file']).rename(fr / fn); it['file'] = fn; assert sha(fr / fn) == it['file_sha256']
    rep = sorted(rng.choice(len(out), REPEAT, replace=False).tolist())
    dump(dest, dict(dataset='Aria Everyday Activities 1.0.0 (Project Aria Gen 1), eye-tracking stream 211-1; second test', seed=SEED_BUILD, n_sequences=len(counts), n_items=len(out),
                    items=out, repeat_items=rep, pass1_order=rng.permutation(len(out)).tolist(), pass2_order=rng.permutation(rep).tolist()))
    dump(ANN / 'strata.json', dict(threshold=THR, quota=QUOTA, fill_order=ORDER, counts=counts, items=meta))
    print('annotation items', len(out), flush=True)


if __name__ == '__main__':
    frozen(); dict(sample=sample, diag=diag, build=build)[sys.argv[1]]()
