"""EV-Eye POST HOC descriptives (written after the single scoring run of evye_eval.py; changes no verdict).

1. Diameter measurement in the format of the manuscript's Table tab:measure: median predicted/annotated major axis over images with a
   reported pupil, and share of all images whose reported diameter is within 10% (misses count as failures); legacy and v1.0.
2. Failure decomposition of the legacy pipeline per footprint bin of the frozen curve (E1 bins), and M1 among images without a far
   detection (centre error > 1 annotated major axis) -- to see whether the E1 shortfall is a scale failure or a far detection.
3. Participants outside 25% in E6 against their v1.0 far-detection rate.
Uses the frozen label extraction of evye_eval.py (imported, unchanged) and the hashed predictions.

  python -I evye_posthoc.py <EV-Eye dir> <run dir>
Writes <run dir>/../posthoc/evye_posthoc.json (refuses to overwrite).
"""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evye_eval as E


def main():
    src = Path(sys.argv[1]).resolve(); run = Path(sys.argv[2]).resolve()
    outd = run.parent / 'posthoc'; outd.mkdir(exist_ok=True); out = outd / 'evye_posthoc.json'; assert not out.exists(), 'exists'
    res_scored = json.loads((run / 'results.json').read_text(encoding='utf8'))
    ph = (run / 'predictions.sha256.txt').read_text(encoding='utf8').split()[0]; assert hashlib.sha256((run / 'predictions.npz').read_bytes()).hexdigest() == ph
    man = json.loads((HERE / 'evye_manifest.json').read_text(encoding='utf8'))
    items = json.loads((run / 'items.json').read_text(encoding='utf8')); z = np.load(run / 'predictions.npz')
    P = {m: dict(found=z[f"{m.replace(':', '__')}__found"].astype(bool), centre=z[f"{m.replace(':', '__')}__centre"], major=z[f"{m.replace(':', '__')}__major"]) for m in E.METHODS}
    lab = E.labels_from_masks(src, items, man); D = lab[:, 2]; fp = D * E.S1; s = fp / E.DSRC; users = np.array([it['user'] for it in items])
    err = {m: np.hypot(*(P[m]['centre'] - lab[:, :2]).T) for m in E.METHODS}
    ok = {m: P[m]['found'] & (err[m] <= .1 * D) for m in E.METHODS}
    far = {m: P[m]['found'] & (err[m] > D) for m in E.METHODS}
    pct = lambda a: round(float(np.mean(a) * 100), 2) if len(a) else None
    R = dict(note='POST HOC descriptives after the single scoring run; no verdict changes', predictions_sha256=ph, median_s=round(float(np.median(s)), 3))
    # 1 measurement
    meas = {}
    for m in (E.H0, E.V10, 'base:whole:v11', 'ellseg_all:whole:H0', 'ritnet:whole:H0'):
        r = P[m]['major'] / D; f = P[m]['found'] & np.isfinite(r)
        meas[m] = dict(ratio_median_reported=round(float(np.median(r[f])), 4), ratio_median_correct=round(float(np.median(r[ok[m] & np.isfinite(r)])), 4),
                       within10_all_pct=pct(f & (np.abs(r - 1) <= .1)), n_reported=int(f.sum()))
        t1, t2 = np.percentile(fp, [100 / 3, 200 / 3])
        meas[m]['by_tertile'] = {k: dict(ratio_median_reported=round(float(np.median(r[f & msk])), 4), within10_all_pct=pct((f & (np.abs(r - 1) <= .1))[msk]))
                                 for k, msk in (('low', fp < t1), ('mid', (fp >= t1) & (fp < t2)), ('high', fp >= t2))}
    R['measurement'] = meas
    # 2 decomposition per E1 bin
    rows = []
    for b in res_scored['R']['E1']['bins']:
        lo, hi = (float(v) for v in b['px'].split('-')); m = (fp >= lo) & (fp < hi)
        nf = ~far[E.H0] & m
        rows.append(dict(px=b['px'], n=int(m.sum()), legacy_M1=pct(ok[E.H0][m]), curve=b['predicted'], not_found=pct(~P[E.H0]['found'][m]), far=pct(far[E.H0][m]),
                         near=pct((P[E.H0]['found'] & (err[E.H0] > .1 * D) & (err[E.H0] <= D))[m]), n_without_far=int(nf.sum()), legacy_M1_without_far=pct(ok[E.H0][nf]),
                         v10_M1=pct(ok[E.V10][m]), v10_far=pct(far[E.V10][m])))
    R['E1_bins_decomposed'] = rows
    allm = ~far[E.H0]; R['legacy_overall_without_far'] = dict(n=int(allm.sum()), M1=pct(ok[E.H0][allm]))
    # 3 E6 outliers
    rel = res_scored['R']['E6']['per_user']['rel_err']; o = []
    for u, v in rel.items():
        mu = users == int(u)
        o.append(dict(user=int(u), rel_err=v, v10_far_pct=pct(far[E.V10][mu]), v10_M1=pct(ok[E.V10][mu]), outside_25=bool(v is None or abs(v) > .25)))
    R['E6_users'] = o
    R['E6_far_pct_median'] = dict(outside=float(np.median([x['v10_far_pct'] for x in o if x['outside_25']])), inside=float(np.median([x['v10_far_pct'] for x in o if not x['outside_25']])))
    R['per_user_far_legacy'] = {int(u): pct(far[E.H0][users == u]) for u in np.unique(users)}
    R['users_far_gt_50pct_legacy'] = int(sum(1 for v in R['per_user_far_legacy'].values() if v > 50))
    R['provenance'] = dict(utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps({k: v for k, v in R.items() if k not in ('E6_users', 'per_user_far_legacy')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
