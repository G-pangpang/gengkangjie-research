"""Direction One: build the DK-Occ frame cache from TEyeD-Dikablis (cross-device occlusion benchmark). NO models.
Units: subject = '<group>_<number>' (e.g. DikablisT_12). Pilot recordings and recordings with unreadable labels excluded.
Per subject (seed 2026): up to 300 occluded frames (valid pupil, TEyeD upper-lid occ >= 0.25, clean frame within +-2) and up to
150 clean frames (valid, margin >= 8 px). Reference for occluded frames = TEyeD ellipse of the nearest clean frame (gap 1 before 2).
Videos are streamed read-only from the 7z volumes, written to a temp file one at a time, the needed frames are decoded
(gray, INTER_AREA 384x288 -> 320x240) and the temp video is removed. Output: data/cache/dkocc/{images.npy, meta.npz, manifest.json}
"""
import json, lzma, struct, time, os, zlib
from pathlib import Path
import numpy as np, cv2
from teyed_label_audit import read
ROOT = Path(__file__).resolve().parents[1]; SEL = ROOT / 'research/amodal_occlusion_20261104/dkocc'; ANN = ROOT / 'data/cache/teyed_peek/Dikablis/ANNOTATIONS'
DST = ROOT / 'data/cache/dkocc'; TMP = DST / 'tmp'; SRC = Path(r'F:\瞳孔数据集\TEyeD\TEyeDS_7z'); VOL = 4290772992
N_OCC, N_CLEAN, SEED = 300, 150, 2026

def plan():
    S = json.loads((SEL / 'selection.json').read_text(encoding='utf8')); rng = np.random.default_rng(SEED); by_subj = {}
    for rec, v in sorted(S.items()):
        if 'error' in v or v['pilot']: continue
        z = np.load(SEL / f'{rec}.npz'); by_subj.setdefault(v['subject'], []).append((rec, z['ev'], np.where(z['clean'])[0]))
    want = {}
    for subj, recs in sorted(by_subj.items()):
        occ = [(r, int(i)) for r, ev, _ in recs for i in ev]; cl = [(r, int(i)) for r, _, c in recs for i in c]
        if not occ: continue
        for kind, pool, k in [('occ', occ, N_OCC), ('clean', cl, N_CLEAN)]:
            for j in rng.choice(len(pool), min(k, len(pool)), replace=False): r, i = pool[j]; want.setdefault(r, {})[i] = (kind, subj)
    return want

def stream():
    v, off = 1, 32
    while True:
        p = SRC / f'TEyeDSComplete.7z.{v:03d}'
        with open(p, 'rb') as f:
            f.seek(off)
            while True:
                b = f.read(16 << 20)
                if not b: break
                yield b
        v += 1; off = 0

def frames_from(path, rec, need):
    st = str(ANN / f'{rec}.mp4'); E = np.array([r[1:6] for r in read(st + 'pupil_eli.txt')]); cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS)
    clean = np.load(SEL / f'{rec}.npz')['clean']; occ = np.load(SEL / f'{rec}.npz')['occ']; ims, meta = [], []
    for i in sorted(need):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, im = cap.read()
        if not ok: continue
        kind, subj = need[i]; gap = 0; j = i
        if kind == 'occ':
            for g in (1, -1, 2, -2):
                if 0 <= i + g < len(clean) and clean[i + g]: j = i + g; gap = g; break
        a, cx, cy, w, h = E[j]; la, lcx, lcy, lw, lh = E[i]
        ims.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (320, 240), interpolation=cv2.INTER_AREA))
        meta.append(dict(rec=rec, subject=subj, frame=i, kind=kind, occ=float(occ[i]), gap=gap, fps=fps, ref=[cx, cy, w / 2, h / 2, a], label=[lcx, lcy, lw / 2, lh / 2, la], hw=[im.shape[1], im.shape[0]]))
    cap.release(); return ims, meta

def main():
    DST.mkdir(parents=True, exist_ok=True); TMP.mkdir(exist_ok=True); want = plan(); left = set(want); print('recordings', len(want), 'frames', sum(len(v) for v in want.values()), flush=True)
    dec = lzma.LZMADecompressor(format=lzma.FORMAT_RAW, filters=[{'id': lzma.FILTER_LZMA2, 'dict_size': 64 << 20}])
    pend = bytearray(); state = 'hdr'; cur = None; ims, meta = [], []; t0 = time.time(); z = 0
    for blk in stream():
        out = dec.decompress(blk); mv = memoryview(out); i = 0
        while i < len(mv):
            if state == 'data':
                k = min(cur['rem'], len(mv) - i)
                if cur['fh'] is not None: cur['fh'].write(cur['dec'].decompress(mv[i:i + k]) if cur['dec'] else bytes(mv[i:i + k]))
                i += k; z += k; cur['rem'] -= k
                if cur['rem'] == 0:
                    if cur['fh'] is not None:
                        if cur['dec']: cur['fh'].write(cur['dec'].flush())
                        cur['fh'].close(); rec = cur['rec']; a, b = frames_from(cur['path'], rec, want[rec]); ims += a; meta += b; os.remove(cur['path']); left.discard(rec)
                        if len(left) % 25 == 0: print(f'{z / 2**30:.0f} GiB {time.time() - t0:.0f}s left {len(left)} frames {len(ims)}', flush=True)
                    state = 'hdr'; cur = None
            else:
                need = 30 if len(pend) < 30 else 30 + struct.unpack('<H', pend[26:28])[0] + struct.unpack('<H', pend[28:30])[0]
                k = min(need - len(pend), len(mv) - i); pend += mv[i:i + k]; i += k; z += k
                if len(pend) >= 30 and len(pend) == 30 + struct.unpack('<H', pend[26:28])[0] + struct.unpack('<H', pend[28:30])[0]:
                    method = struct.unpack('<H', pend[8:10])[0]; crc, cs, us, nl, xl = struct.unpack('<IIIHH', pend[14:30]); name = bytes(pend[30:30 + nl]).decode('utf8', 'replace')
                    x = bytes(pend[30 + nl:]); q = 0
                    while q + 4 <= len(x):
                        hid, hl = struct.unpack('<HH', x[q:q + 4])
                        if hid == 1 and hl >= 16 and (us == 0xFFFFFFFF or cs == 0xFFFFFFFF): us, cs = struct.unpack('<QQ', x[q + 4:q + 20])
                        q += 4 + hl
                    rec = name.split('/')[-1][:-4] if name.startswith('Dikablis/VIDEOS/') and name.endswith('.mp4') else None
                    fh = None; path = None
                    if rec in left:
                        assert method in (0, 8), (name, method); path = TMP / f'{rec}.mp4'; fh = open(path, 'wb')
                    cur = dict(rem=cs, fh=fh, rec=rec, path=path, dec=zlib.decompressobj(-15) if (fh is not None and method == 8) else None); pend = bytearray(); state = 'data'
                    if cs == 0: state = 'hdr'; cur = None
        if not left: break
    np.save(DST / 'images.npy', np.stack(ims)); keys = ['rec', 'subject', 'frame', 'kind', 'occ', 'gap', 'fps']
    np.savez(DST / 'meta.npz', **{k: np.array([m[k] for m in meta]) for k in keys}, ref=np.array([m['ref'] for m in meta], np.float32), label=np.array([m['label'] for m in meta], np.float32), hw=np.array([m['hw'] for m in meta]))
    (DST / 'manifest.json').write_text(json.dumps(dict(n=len(ims), subjects=len({m['subject'] for m in meta}), recordings_missing=sorted(left), seed=SEED, n_occ_cap=N_OCC, n_clean_cap=N_CLEAN,
                                                      kinds={k: sum(m['kind'] == k for m in meta) for k in ['occ', 'clean']}, fps=sorted({round(m['fps'], 2) for m in meta})), indent=1), encoding='utf8')
    print('done', len(ims), flush=True)

if __name__ == '__main__':
    main()
