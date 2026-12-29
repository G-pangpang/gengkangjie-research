"""Open-miss vs closed-FA operating curves per MRL sensor and PopEYE (person-macro for MRL).
Compares: legacy detector (is_valid, fixed point), its confidence sweep, and the canonical
multi-hypothesis method with confidence sweep. Matched-operating-point readout only;
choosing the threshold for an unseen device is NOT solved here (see transfer results)."""
import common, json, sys
import numpy as np
import phase0_eval as E, phase0b_eval as B


def pm(mask, grp, sel):
    return float(np.mean([mask[sel & (grp == p)].mean() for p in np.unique(grp[sel])]))


def curve(open_found, open_score, closed_found, closed_score, osub, oix, csub, cix, grid):
    out = []
    for t in grid:
        out.append((pm(~(open_found & (open_score >= t)), osub, oix), pm(closed_found & (closed_score >= t), csub, cix)))
    return np.array(out)


def at_fa(cur, fa):
    ok = cur[:, 1] <= fa + 1e-12
    return float(cur[ok, 0].min()) if ok.any() else None


def at_miss(cur, miss):
    ok = cur[:, 0] <= miss + 1e-12
    return float(cur[ok, 1].min()) if ok.any() else None


def main(model):
    grid = np.r_[-2, np.linspace(0, 1, 401)]
    mo, _, so = B.select(model, 'mrl'); mc, _, sc = B.select(model, 'closed')
    oref, osub, osen = E.R.V.cohort('mrl'); csen, csub = E.closed_meta(); sub3 = B.subset('mrl', len(osen))
    res = {}
    for se in np.unique(csen):
        oix = (osen == se) & oref['valid'] & sub3; cix = csen == se
        base = (pm(~mo['g0'][0], osub, oix), pm(mc['g0'][0], csub, cix))
        c_legacy = curve(mo['g0'][0], so['conf_g0'], mc['g0'][0], sc['conf_g0'], osub, oix, csub, cix, grid)
        c_new = curve(mo['sel_conf'][0], so['conf_sel'], mc['sel_conf'][0], sc['conf_sel'], osub, oix, csub, cix, grid)
        c_po = curve(mo['pupil_only'][0], so['conf_sel'], mc['pupil_only'][0], sc['conf_sel'], osub, oix, csub, cix, grid)
        res['mrl' + se] = dict(default_point=dict(open_missing=base[0], closed_fa=base[1]),
                               miss_at_default_fa=dict(legacy_conf=at_fa(c_legacy, base[1]), new_union=at_fa(c_new, base[1]), new_pupil_only=at_fa(c_po, base[1])),
                               fa_at_default_miss=dict(legacy_conf=at_miss(c_legacy, base[0]), new_union=at_miss(c_new, base[0]), new_pupil_only=at_miss(c_po, base[0])),
                               fa_at_miss5=dict(legacy_conf=at_miss(c_legacy, .05), new_union=at_miss(c_new, .05), new_pupil_only=at_miss(c_po, .05)))
    cl = E.popeye_classes(); mp, _, sp = B.select(model, 'popeye')
    def pc(f, s, t): return float((~(f & (s >= t)))[cl == 'correct'].mean()), float((f & (s >= t))[cl == 'closed'].mean())
    c_legacy = np.array([pc(mp['g0'][0], sp['conf_g0'], t) for t in grid]); c_new = np.array([pc(mp['sel_conf'][0], sp['conf_sel'], t) for t in grid])
    c_po = np.array([pc(mp['pupil_only'][0], sp['conf_sel'], t) for t in grid])
    base = pc(mp['g0'][0], sp['conf_g0'], -9)
    res['popeye'] = dict(default_point=dict(open_missing=base[0], closed_fa=base[1]),
                         miss_at_default_fa=dict(legacy_conf=at_fa(c_legacy, base[1]), new_union=at_fa(c_new, base[1]), new_pupil_only=at_fa(c_po, base[1])),
                         fa_at_miss1=dict(legacy_conf=at_miss(c_legacy, .01), new_union=at_miss(c_new, .01), new_pupil_only=at_miss(c_po, .01)),
                         fa_at_miss5=dict(legacy_conf=at_miss(c_legacy, .05), new_union=at_miss(c_new, .05), new_pupil_only=at_miss(c_po, .05)))
    return res


if __name__ == '__main__':
    out = {m: main(m) for m in sys.argv[1:]}
    common.dump(common.OUT / 'operating_points.json', out)
    print(json.dumps(B.pct(out), indent=1))
