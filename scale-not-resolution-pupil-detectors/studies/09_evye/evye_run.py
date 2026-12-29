"""EV-Eye: predictions of all whole-image methods (protocol 协议_冻结.md).  Near-eye camera: no eye locator.

  run_local_rt.ps1 -Pkg <pkg> -Script evye_run.py -ScriptArgs <EV-Eye dir> <out dir> <test|pilot>

test  = users 3-48 (all 8,6xx labelled images; run once, refuses if predictions exist);
pilot = users 1-2 (pipeline sanity check before the freeze; prints accuracy for the pilot only).
Every h5 file is checked against evye_manifest.json (bytes and sha256) before use.  Only /data is read here; /label (the
authors' masks) is never read by this script, except in pilot mode for the sanity print.

Methods (key = <detector>:whole:<member>), adapted from external_imvia_20261209/imvia_run.py (whole-image part, unchanged):
  base:whole:{H0,v10,v11,ms_seed,recrop_z3}; ritnet:whole:{H0,v11,ms_seed}; pure:whole:{H0,L}; ellseg_all:whole:H0
"""
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, cv2, torch, h5py
pkg = Path(sys.argv[1]).resolve(); SRC = Path(sys.argv[2]).resolve(); OUT = Path(sys.argv[3]).resolve(); mode = sys.argv[4]
assert mode in ('test', 'pilot')
HERE = Path(__file__).resolve().parent
USERS = (1, 2) if mode == 'pilot' else tuple(range(3, 49))
assert not (OUT / 'predictions.npz').exists(), 'predictions exist; run once'
sys.path.insert(0, str(pkg))
from portable_runtime import install
install(pkg, 'scale')
torch.set_num_threads(2); cv2.setNumThreads(2); torch.backends.cudnn.benchmark = False
OUT.mkdir(parents=True, exist_ok=True)

man = json.loads((HERE / 'evye_manifest.json').read_text(encoding='utf8'))
files = [r for r in man['files'] if r['user'] in USERS]
files.sort(key=lambda r: (r['user'], r['eye'], r['session']))
ims, items = [], []
for r in files:
    p = SRC / r['file']; b = p.read_bytes()
    assert len(b) == r['bytes'] and hashlib.sha256(b).hexdigest() == r['sha256'], f'changed: {p}'
    with h5py.File(p, 'r') as f:
        d = f['data'][...]
    assert d.shape == (346, 260, r['n'])
    for k in range(r['n']):
        ims.append(np.ascontiguousarray(d[:, :, k].T)); items.append(dict(file=r['file'], idx=k, user=r['user'], eye=r['eye'], session=r['session']))
n = len(ims); print('images', n, 'files', len(files), flush=True)

res = {}


def put(key, k, found, centre, major=np.nan):
    d = res.setdefault(key, dict(found=np.zeros(n, bool), centre=np.full((n, 2), np.nan), major=np.full(n, np.nan)))
    d['found'][k] = bool(found); d['centre'][k] = centre; d['major'][k] = major if found else np.nan


t0 = time.time()
import scale_baselines as SB, pure_baseline as PB, pure_canon as PC, pure_canon_eval as PV
WHOLE = {'base': ['H0', 'v10', 'v11', 'ms_seed', 'recrop_z3'], 'ritnet': ['H0', 'v11', 'ms_seed']}
ax = lambda r: float(np.nanmax(r['axes'])) if r['found'] else np.nan
for bb in ('base', 'ritnet'):
    b, dsrc = SB.backbone(bb); run = SB.make_all(b, dsrc, WHOLE[bb])
    for k, im in enumerate(ims):
        r = run(im)
        for m in WHOLE[bb]: put(f'{bb}:whole:{m}', k, r[m]['found'], np.asarray(r[m]['centre'], float), ax(r[m]))
        if (k + 1) % 200 == 0: print(f'{bb} done {k + 1}/{n}', round(time.time() - t0), 's', flush=True)
    del b, run; torch.cuda.empty_cache()

det = PB.make('pure'); rows = []
for k, im in enumerate(ims):
    rows.append(PC.detect(det, im))
    if (k + 1) % 500 == 0: print(f'pure done {k + 1}/{n}', round(time.time() - t0), 's', flush=True)
Mw = PV.methods(PC.pack(rows, (n,)))
for m in ('H0', 'L'):
    f, c = Mw[m]
    for k in range(n): put(f'pure:whole:{m}', k, f[k], np.asarray(c[k], float))

src = pkg / 'shared' / 'third_party' / 'ellseg_source' / 'EllSeg-master'; sys.path.insert(0, str(src)); np.int = int
from models.RITnet_v3 import DenseNet2D
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
net = DenseNet2D(); net.load_state_dict(torch.load(src / 'weights' / 'all.git_ok', map_location='cpu', weights_only=True)['state_dict'], strict=True); net.to(DEV).eval()


@torch.inference_mode()
def ell(im):
    H, W = im.shape; s = min(320 / W, 240 / H); w2, h2 = int(round(W * s)), int(round(H * s))
    g = cv2.resize(im, (w2, h2), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4); left, top = (320 - w2) // 2, (240 - h2) // 2
    g = cv2.copyMakeBorder(g, top, 240 - h2 - top, left, 320 - w2 - left, cv2.BORDER_REPLICATE)
    x = torch.from_numpy(((g.astype(np.float32) - float(g.mean())) / max(float(g.std()), 1e-6))[None, None]).to(DEV)
    bm = (net.dec(*net.enc(x)).argmax(1)[0] == 2).to(torch.uint8).cpu().numpy(); nc, lab, st, _ = cv2.connectedComponentsWithStats(bm, 8)
    if nc < 2: return False, np.full(2, np.nan), np.nan
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    if len(c) < 5: return False, np.full(2, np.nan), np.nan
    (cx, cy), axs, _ = cv2.fitEllipse(c); return True, np.array([(cx - left + .5) / s - .5, (cy - top + .5) / s - .5]), float(max(axs)) / s


for k, im in enumerate(ims):
    f, c, a = ell(im); put('ellseg_all:whole:H0', k, f, c, a)
print('ellseg done', round(time.time() - t0), 's', flush=True)

save = {f"{key.replace(':', '__')}__{f}": v for key, d in res.items() for f, v in d.items()}
np.savez(OUT / 'predictions.npz', **save)
(OUT / 'items.json').write_text(json.dumps(items), encoding='utf8')
info = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), mode=mode, users=list(USERS), n=n, methods=sorted(res), seconds=round(time.time() - t0),
            torch=torch.__version__, cv2=cv2.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
            manifest_sha256=hashlib.sha256((HERE / 'evye_manifest.json').read_bytes()).hexdigest(),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(OUT / 'run_info.json').write_text(json.dumps(info, indent=1), encoding='utf8')
h = hashlib.sha256((OUT / 'predictions.npz').read_bytes()).hexdigest()
(OUT / 'predictions.sha256.txt').write_text(f'{h}  predictions.npz\n', encoding='utf8')
print('saved', h, 'methods', len(res), flush=True)

if mode == 'pilot':   # sanity check of coordinates on the pilot users only
    lab = []
    for r in files:
        with h5py.File(SRC / r['file'], 'r') as f:
            L = f['label'][...]
        for k in range(r['n']):
            m = (L[:, :, k].T > .5).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            (cx, cy), a, _ = cv2.fitEllipse(max(cs, key=cv2.contourArea)); lab.append((cx + .5, cy + .5, max(a)))
    lab = np.array(lab)
    for key, d in sorted(res.items()):
        e = np.hypot(*(d['centre'] - lab[:, :2]).T); ok = d['found'] & (e <= .1 * lab[:, 2])
        e0 = np.hypot(*(d['centre'] - lab[:, :2] + .5).T); ok0 = d['found'] & (e0 <= .1 * lab[:, 2])
        print('PILOT', key, 'M1 %.1f' % (ok.mean() * 100), '(no +0.5 shift %.1f)' % (ok0.mean() * 100),
              'median err %.2f' % np.nanmedian(np.where(d['found'], e, np.nan)), 'ratio %.3f' % np.nanmedian(d['major'] / lab[:, 2]), flush=True)
