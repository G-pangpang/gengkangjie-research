"""Score geometry-aware adaptation against P1 replay and the original weights, all under frozen
MH-Canon v1.0, MRL open set restricted to the same every-3rd-frame subset. Tests G1/G2."""
import common
import json
import numpy as np
import mh_eval as ME
import mh_run as MR
import geo_adapt as G

if __name__ == '__main__':
    base = ME.run(MR.OUT1 / 'mh', {'original': ['original'], 'half_s0': ['half_s0'], 'replay3': ['replay_s0', 'replay_s1', 'replay_s2']}, G.OUT / 'baseline_mrl3_results.json', mrl_stride=3)
    geo = ME.run(G.OUT / 'mh', {a: [f'{a}_s{s}' for s in G.SEEDS] for a in G.ARMS}, G.OUT / 'geo_results.json', mrl_stride=3)
    allg = {**base['groups'], **geo['groups']}
    ME.brief(dict(groups=allg), keys=('openeds', 'neepu', 'nir5', 'itmo', 'excuse', 'pupilnet', 'mrl01', 'mrl02', 'mrl03', 'popeye', 'closed_mrl01'), meths=('H0', 'MH', 'MH_pupil'))
    rp = allg['replay3']; tests = {}
    for a in G.ARMS:
        if a not in allg: continue
        g = allg[a]
        d_open = (g['openeds']['MH']['c5']['mean'] - rp['openeds']['MH']['c5']['mean']) * 100
        d_nir5 = (g['nir5']['MH']['c5']['mean'] - rp['nir5']['MH']['c5']['mean']) * 100
        d_itmo = (g['itmo']['MH']['c5']['mean'] - rp['itmo']['MH']['c5']['mean']) * 100
        tests[a] = dict(G1_openeds_c5_gain_pp=round(d_open, 2), G1=d_open >= 1, G2_nir5_delta_pp=round(d_nir5, 2), G2_itmo_delta_pp=round(d_itmo, 2), G2=(d_nir5 >= -.5) and (d_itmo >= -1),
                        seeds_openeds_c5=[round(geo['per_model'][f'{a}_s{s}']['openeds']['MH']['c5'] * 100, 2) for s in G.SEEDS],
                        replay_seeds_openeds_c5=[round(base['per_model'][f'replay_s{s}']['openeds']['MH']['c5'] * 100, 2) for s in G.SEEDS])
    common.dump(G.OUT / 'geo_tests.json', tests); print(json.dumps(tests, indent=1))
