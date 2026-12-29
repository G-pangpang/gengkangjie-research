"""Phase-1 item 6: label-free per-device acceptance threshold for closed-eye rejection.

Each device stream = all frames of that device (open + closed, labels hidden).  A threshold on
the MH-Canon arbitrated confidence is set from that stream alone, then scored with the labels.
Devices: PopEYE, MRL sensor 01/02/03 (open set + closed set of the same sensor).
Rules (fixed before scoring, see closed_calib_protocol.json):
  U-otsu : Otsu threshold on logit(confidence) of frames the method accepts
  U-q5   : reject the 5% least-confident accepted frames
  U-gap  : largest gap in sorted logit(confidence) within the lower 30% of accepted frames
Baselines: default flag; cross-device transfer (Phase 0) for reference.
"""
import common
import json, hashlib
from pathlib import Path
import numpy as np
import phase0_eval as E
import mh_run as MR
OUT = MR.OUT1 / 'closed_calib'


def logit(c):
    c = np.clip(c, 1e-6, 1 - 1e-6); return np.log(c / (1 - c))


def otsu(v, bins=128):
    h, e = np.histogram(v, bins); m = (e[1:] + e[:-1]) / 2; w = h / h.sum()
    best, t = -1, m[0]
    for k in range(1, bins):
        w0, w1 = w[:k].sum(), w[k:].sum()
        if w0 == 0 or w1 == 0: continue
        mu0, mu1 = (w[:k] * m[:k]).sum() / w0, (w[k:] * m[k:]).sum() / w1; s = w0 * w1 * (mu0 - mu1) ** 2
        if s > best: best, t = s, e[k]
    return t


def gap(v):
    s = np.sort(v); lo = s[:max(2, int(.3 * len(s)))]; d = np.diff(lo); k = int(np.argmax(d)); return (lo[k] + lo[k + 1]) / 2


RULES = {'U-otsu': otsu, 'U-q5': lambda v: np.quantile(v, .05), 'U-gap': gap}


def conf_sel(z):
    k = z['pick']; c = z['conf3'][np.arange(len(k)), k]; p = z['pv3'][np.arange(len(k)), k]
    return np.where(p, np.nan_to_num(c, nan=0.), 0.)


def devices(folder, model, flag):
    L = lambda ds: dict(np.load(folder / model / f'{ds}.npz'))
    out = {}
    z = L('popeye'); cl = E.popeye_classes(); keep = (cl == 'correct') | (cl == 'closed')
    out['popeye'] = dict(acc=z[flag][keep], conf=conf_sel(z)[keep], closed=(cl == 'closed')[keep], group=np.zeros(keep.sum(), int))
    zo = L('mrl'); zc = L('closed'); ref, sub, sen = E.R.V.cohort('mrl'); csen, csub = E.closed_meta()
    for s in np.unique(csen):
        o = (sen == s) & ref['valid']; c = csen == s
        out['mrl' + s] = dict(acc=np.r_[zo[flag][o], zc[flag][c]], conf=np.r_[conf_sel(zo)[o], conf_sel(zc)[c]], closed=np.r_[np.zeros(o.sum(), bool), np.ones(c.sum(), bool)],
                              group=np.r_[sub[o], csub[c]])
    return out


def pm(mask, grp, sel):
    """person macro (MRL protocol); PopEYE has one group -> frame rate."""
    return float(np.mean([mask[sel & (grp == p)].mean() for p in np.unique(grp[sel])]))


def evaluate(folder, model, flag='found'):
    res = {}
    for dev, d in devices(folder, model, flag).items():
        acc, v, cl, g = d['acc'], logit(d['conf']), d['closed'], d['group']
        r = dict(default=dict(open_missing=pm(~acc, g, ~cl), closed_fa=pm(acc, g, cl)), n_open=int((~cl).sum()), n_closed=int(cl.sum()))
        for name, rule in RULES.items():
            t = float(rule(v[acc])); a = acc & (v >= t)
            r[name] = dict(threshold_logit=t, open_missing=pm(~a, g, ~cl), closed_fa=pm(a, g, cl))
        res[dev] = r
    return res


def protocol():
    spec = dict(date='2026-11-04', status='fixed before scoring; development data (PopEYE, MRL seen in Phase 0)', rules=list(RULES), score='MH-Canon arbitrated confidence (0 if no pupil)',
                flags=['found', 'found_pupil'], models=['original', 'replay_s0', 'replay_s1', 'replay_s2'],
                success='a rule counts as useful on a device if closed FA falls by >=30% relative to the default flag while open missing rises by <=2pp; the claim needs >=3 of 4 devices for both models groups; otherwise report as limitation',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    f = OUT / 'closed_calib_protocol.json'; OUT.mkdir(parents=True, exist_ok=True)
    if f.exists(): assert json.loads(f.read_text(encoding='utf8')) == json.loads(json.dumps(spec)), 'protocol changed'
    else: common.dump(f, spec)


if __name__ == '__main__':
    protocol()
    res = {m: {fl: evaluate(MR.OUT1 / 'mh', m, fl) for fl in ['found', 'found_pupil']} for m in ['original', 'replay_s0', 'replay_s1', 'replay_s2'] if (MR.OUT1 / 'mh' / m / 'closed.npz').exists() and (MR.OUT1 / 'mh' / m / 'mrl.npz').exists()}
    common.dump(OUT / 'closed_calib_results.json', res)
    for m, r in res.items():
        for fl, rr in r.items():
            for dev, x in rr.items():
                print(m, fl, dev, {k: (round(v['open_missing'] * 100, 2), round(v['closed_fa'] * 100, 2)) for k, v in x.items() if isinstance(v, dict)})
