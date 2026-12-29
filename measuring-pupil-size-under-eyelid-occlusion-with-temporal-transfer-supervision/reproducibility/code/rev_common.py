"""Shared helpers for the revision analyses (2026-11-07). Read-only on data, frozen runs and saved predictions."""
import glob, json, math, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M

ROOT = M.ROOT; OUT = M.OUT; REV = OUT / 'revision_20261107'; REV.mkdir(exist_ok=True)
LAB = ROOT / 'data/cache/IREye4Task_labels'; VID = ROOT / 'data/cache/IREye4Task'
TEST = [3, 6, 9, 12, 16, 19]; VAL = [5, 10, 18]
MAIN_ARMS = ['modal', 'cond', 'cond_clean', 'tts', 'tts_couple', 'tts_only', 'synth', 'tts_synth', 'ellseg_clean', 'ellseg_tts']
RNG_SEED = 2026

# ------------------------------------------------------------------ geometry
def p2ab(P):
    """(cx,cy,rho,ex,ey) -> cx, cy, a, b (semi-axes, a >= b)."""
    P = np.asarray(P, np.float64); eps = np.clip(np.hypot(P[..., 3], P[..., 4]), 0, 0.95); R = np.exp(P[..., 2])
    return P[..., 0], P[..., 1], R / np.sqrt(1 - eps), R * np.sqrt(1 - eps)

def diam(P): return 2 * np.exp(np.asarray(P, np.float64)[..., 2])
def major(P): return 2 * p2ab(P)[2]

def label_param(L):
    try: return M.to_param(M.fit5(L[20:28]))
    except cv2.error: return np.full(5, np.nan, np.float32)

# ------------------------------------------------------------------ full label files (every row)
def _lm(a): return (np.stack([a[:, 2:30], a[:, 30:58]], -1) - 1.0).astype(np.float32)

_FL = {}
def full_labels(s):
    """Per-row arrays for subject s: ts, state, landmarks (N,28,2), margin, clean, pupil param, episode id (-1 for clean rows). Memoised."""
    s = int(s)
    if s not in _FL: _FL[s] = _full_labels(s)
    return _FL[s]

def _full_labels(s):
    cache = REV / 'cache' / f'labels_sub{s}.npz'
    if cache.exists():
        z = np.load(cache); return {k: z[k] for k in z.files}
    f = glob.glob(str(LAB / f'eye*_sub{s}.txt')); assert len(f) == 1
    a = np.loadtxt(f[0], skiprows=1); st = a[:, 1].astype(int); L = _lm(a); n = len(a)
    mg = np.full(n, np.nan, np.float32); par = np.full((n, 5), np.nan, np.float32); ipar = np.full((n, 5), np.nan, np.float32)
    for i in np.where((st == 0) | (st == 5))[0]:
        x = L[i]
        if not np.isfinite(x).all(): continue
        poly = x[0:12].reshape(-1, 1, 2)
        mg[i] = min(cv2.pointPolygonTest(poly, (float(px), float(py)), True) for px, py in x[20:28])
        par[i] = label_param(x)
        try: ipar[i] = M.to_param(M.fit5(x[12:20]))
        except cv2.error: pass
    clean = (st == 0) & (mg >= 8)
    ep = np.full(n, -1, np.int32); k = -1; prev = True
    for i in range(n):
        if clean[i]: prev = True; continue
        if prev: k += 1
        ep[i] = k; prev = False
    d = dict(ts=a[:, 0], state=st.astype(np.int8), landmarks=L, margin=mg, clean=clean, pupil=par, iris=ipar, episode=ep)
    cache.parent.mkdir(exist_ok=True); np.savez_compressed(cache, **d); return d

# ------------------------------------------------------------------ TEST cache, references, predictions
_DS = {}
def dataset(split):
    if split not in _DS: _DS[split] = M.Frames(split, False)
    return _DS[split]

def reference(ds, idx):
    return np.stack([M.to_param(t) if np.isfinite(t).all() else np.full(5, np.nan, np.float32) for t in ds.m['amodal_target'][idx]])

def load_pred(name, split='test'):
    z = np.load(OUT / split / f'{name}_pred.npz') if split == 'test' else np.load(name)
    return {k: z[k] for k in z.files}

def episode_of(ds, idx):
    """Episode id per cached frame (subject-specific ids; -1 for clean rows)."""
    out = np.full(len(idx), -1, np.int64)
    for s in np.unique(ds.m['subject'][idx]):
        F = full_labels(int(s)); mk = ds.m['subject'][idx] == s
        out[mk] = F['episode'][ds.m['row'][idx][mk]]
    return out

def frame_errors(P, R):
    ce = np.linalg.norm(P[:, :2] - R[:, :2], axis=1)
    de = np.exp(P[:, 2] - R[:, 2]) - 1
    me = major(P) / major(R) - 1
    return ce, de, me

# ------------------------------------------------------------------ subject-level statistics
def subj_stat(values, subj, mask, fn):
    return {int(s): float(fn(values[mask & (subj == s)])) for s in np.unique(subj[mask]) if (mask & (subj == s)).sum() >= 5}

def paired_inference(d, alternative='less', nboot=10000, seed=RNG_SEED):
    """d: per-subject paired differences (A - B). alternative='less' tests A < B (e.g. error)."""
    from scipy import stats
    d = np.asarray(d, float); n = len(d); m = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float('nan'); tq = stats.t.ppf(0.975, n - 1) if n > 1 else float('nan')
    r = np.random.default_rng(seed); bs = r.choice(d, (nboot, n), replace=True).mean(1)
    k = int((d < 0).sum()) if alternative == 'less' else int((d > 0).sum())
    sign_p = float(stats.binomtest(k, n, 0.5, alternative='greater').pvalue)
    try: w_p = float(stats.wilcoxon(d, alternative=alternative, method='exact').pvalue)
    except ValueError: w_p = float('nan')
    return dict(n=n, mean=m, ci_t=[m - tq * se, m + tq * se], ci_boot=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                n_favour=k, sign_p=sign_p, wilcoxon_p=w_p, per_subject=[float(x) for x in d])

def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); out = np.empty_like(ps); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); out[i] = run
    return [float(x) for x in out]

def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)), encoding='utf8')
