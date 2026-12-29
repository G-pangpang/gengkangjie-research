"""Shared helpers for posthoc_v5_20261211 (POST HOC; frozen predictions and pass-1 annotations only; nothing is re-run).

Every file read goes through read_bytes()/load_npz()/load_json() so that its sha256 is recorded; every file written goes through
save_json()/save_npz()/save_fig(). finish() writes out/manifest_<step>.json with both lists.
Nothing outside posthoc_v5_20261211 is written. Bytecode writing is disabled so that importing the frozen eval modules does not
create __pycache__ folders next to them.
"""
import sys
sys.dont_write_bytecode = True
import json, hashlib, importlib.util, io, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; V5 = HERE.parent; ROOT = V5.parent
OUT = V5 / 'out'; FIG = V5 / 'figs'
EL = ROOT / 'elevation_20261207'; A1 = EL / 'A1_real_curve'; PDIR = EL / 'P_ellseg'; A4 = EL / 'A4_real_fov'
BAND = EL / 'A_band_law' / 'band_law.json'
MR = ROOT / 'external_mrnirp_20261208'; IM = ROOT / 'external_imvia_20261209'; WDIR = ROOT / 'footprint_public_20261211'
ARIA2_B = ROOT / 'pkg' / 'project' / 'research' / 'v2_external6_aria2_20261129' / 'results_B.json'
FORBIDDEN = ROOT / 'external_evye_20261211' / 'test_run'      # must not be read before its single scoring
D_SRC = 43.9257
INPUTS, OUTPUTS = {}, {}


def sha256_bytes(b): return hashlib.sha256(b).hexdigest()


def _guard_in(p):
    p = Path(p).resolve()
    # released 2026-12-11 after the single scoring run: only the scored results.json may be read, nothing before it existed
    if FORBIDDEN == p or FORBIDDEN in p.parents:
        assert p == FORBIDDEN / 'results.json' and p.exists(), f'refusing to read {p} (only the scored EV-Eye results.json is allowed)'
    return p


def _guard_out(p):
    p = Path(p).resolve(); assert V5 in p.parents, f'refusing to write outside {V5}: {p}'
    return p


def rel(p):
    p = Path(p).resolve()
    try: return str(p.relative_to(ROOT)).replace('\\', '/')
    except ValueError: return str(p)


def read_bytes(p):
    p = _guard_in(p); b = p.read_bytes(); INPUTS[rel(p)] = sha256_bytes(b); return b


def load_json(p): return json.loads(read_bytes(p).decode('utf-8-sig'))


def load_npz(p):
    b = read_bytes(p); return np.load(io.BytesIO(b), allow_pickle=False)


def register_input(p): read_bytes(p)


def load_module(path, name):
    """Import a frozen script as a module (its main() is not executed). Records its sha256."""
    register_input(path)
    spec = importlib.util.spec_from_file_location(name, str(path)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def save_json(p, obj):
    p = _guard_out(p); p.parent.mkdir(parents=True, exist_ok=True)
    b = json.dumps(obj, indent=1, ensure_ascii=False).encode('utf8'); p.write_bytes(b); OUTPUTS[rel(p)] = sha256_bytes(b); return p


def save_npz(p, **arrs):
    p = _guard_out(p); p.parent.mkdir(parents=True, exist_ok=True); buf = io.BytesIO(); np.savez(buf, **arrs)
    b = buf.getvalue(); p.write_bytes(b); OUTPUTS[rel(p)] = sha256_bytes(b); return p


def save_fig(fig, stem, **kw):
    for ext in ('pdf', 'png'):
        p = _guard_out(FIG / f'{stem}.{ext}'); p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, **({'dpi': 300} if ext == 'png' else {}), **kw); OUTPUTS[rel(p)] = sha256_bytes(p.read_bytes())


def finish(step, script_file, extra=None):
    register_input(script_file)
    man = dict(step=step, note='POST HOC on frozen data; written by posthoc_v5_20261211', utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()),
               python=sys.version.split()[0], numpy=np.__version__, inputs=dict(sorted(INPUTS.items())), outputs=dict(sorted(OUTPUTS.items())))
    if extra: man.update(extra)
    p = _guard_out(OUT / f'manifest_{step}.json'); p.write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding='utf8'); print('MANIFEST', p.name)


# ------------------------------------------------------------------ public low-end tests (frames with two eyes)
PUBLIC = {'mrnirp': dict(dir=MR, script='mrnirp_eval.py', annot='D'), 'imvia': dict(dir=IM, script='imvia_eval.py', annot='E')}


def public_test(name):
    """Re-derive per-frame inclusion, footprint, M1 and diameter ratio with the frozen eval module's own functions, from the
    frozen predictions and the pass-1 annotations, and check them against the frozen results/per_frame.npz."""
    cfg = PUBLIC[name]; T = cfg['dir'] / 'test'
    E = load_module(cfg['dir'] / cfg['script'], f'{name}_eval_frozen')
    items = load_json(T / 'items_meta.json')['items']; key = load_json(T / 'annotation_key.json')
    ANN = T / 'annotation'; want = read_bytes(ANN / 'annotation_set.sha256.txt').decode('utf8').split()[0]
    assert sha256_bytes(read_bytes(ANN / 'annotation_set.json')) == want
    pj = ANN / 'annotations' / f"{cfg['annot']}_pass1.jsonl"; register_input(pj)
    ann1 = E.load_jsonl(pj, len(key))
    register_input(T / 'pred' / 'predictions.npz'); register_input(T / 'pred' / 'predictions.sha256.txt')
    P, loc = E.load_preds(T)                                        # verifies the hash-locked predictions
    eyes = E.frame_table(items, key, ann1); inc, D, ok, ratio, nopupil, vis = E.per_frame(eyes, P)
    subj = np.array([it['subject'] for it in items]); fp = D * E.S1
    pf = load_npz(T / 'results' / 'per_frame.npz')                  # frozen output of the single scoring run
    assert (pf['inc'] == inc).all() and (pf['subj'] == subj).all()
    assert np.allclose(pf['footprint'], fp, equal_nan=True)
    for m in E.METHODS: assert (pf[f'ok__{m}'] == ok[m]).all(), m
    res = load_json(T / 'results' / 'results.json')
    for m in E.METHODS:
        x = res['D']['methods'][m]['M1_pct']; y = round(float(ok[m][inc].mean()) * 100, 2); assert abs(x - y) < 1e-9, (m, x, y)
    novis = np.array([len(v) == 0 for v in vis])
    return dict(E=E, name=name, inc=inc, D=D, fp=fp, ok=ok, ratio=ratio, P=P, subj=subj, vis=vis, nopupil=nopupil, novis=novis,
                subjects=list(E.TEST_SUBJ), S1=E.S1, results=res)


def mkey(m):
    """MR-NIRP/IMVIA method key -> pooled-npz column name (same spelling as pool_real.py for the own devices)."""
    bb, where, how = m.split(':'); bb = {'base': 'original'}.get(bb, bb); where = {'P': 'crop'}.get(where, where)
    return f'{bb}_{where}_{how}'
