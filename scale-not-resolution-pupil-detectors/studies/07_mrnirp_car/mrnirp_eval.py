"""MR-NIRP 检验集评分（冻结协议 §6–§7）。在任何标注存在之前写定；正式评分只运行一次，results.json 存在就拒绝运行。

  正式：python -I mrnirp_eval.py <test_dir> --annotator <名字>
  自测：python -I mrnirp_eval.py <out_dir> --synthetic        （合成的帧信息、预测和标注；不读取任何真实预测或标注）

实现约定（协议未逐字规定、在看到任何标注或预测前定下的细节）：
  * 帧进入分母：该帧至少一只眼标为 visible。M1：方法报告了瞳孔，且中心到任一只可见眼标注中心的距离 ≤ 0.1 × 该眼标注长轴。
  * 帧的 D = 可见眼标注长轴（原图像素）的平均；足迹 = 0.375 × D；s = 足迹 / 43.9257。
  * R1 的"预测"取冻结曲线 real_curve.json 中 3DeepVOG 各足迹档的实测 M1（observed）；该曲线没有值的档（13–16 px）不判定，只报告。
    同一档里的 sweep_predicted 只描述。
  * 合并差值 = 所有入选帧上两种方法 M1 之差（按帧加权）；"受试者差值 > 0"按 15 人计，没有入选帧的人计为不满足。
  * 自助法：按受试者有放回重抽 5,000 次；每个统计量单独用 default_rng(20261210)；区间取 2.5/97.5 百分位。
  * R5：ŝ = 该人 20 帧中 P（3DeepVOG 穷举阶梯，定位裁剪）报告了瞳孔的帧上，报告长轴中位数 × 0.375 / 43.9257；
    s_人 = 该人所有可见眼（逐眼）标注 s 的中位数。没有 ŝ 的人在 (b) 中计为不满足。
  * R6：logit P(M1) = b0 + b1·ln D，牛顿法极大似然；D50 = exp(−b0/b1)（b1 ≤ 0 的重抽样本 D50 记为缺失并报告比例）。
"""
import sys, json, hashlib, time, argparse
from pathlib import Path
import numpy as np

S1, D_SRC = 0.375, 43.9257
SEED_BOOT, NB = 20261210, 5000
TEST_SUBJ = [f'Subject{s}' for s in (3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18, 19)]
MAIN, H0 = 'base:P:ms_seed', 'base:whole:H0'
R_P, R_H0 = 'ritnet:P:ms_seed', 'ritnet:whole:H0'
ELL = 'ellseg_all:whole:H0'
METHODS = ['base:whole:H0', 'base:whole:v10', 'base:whole:v11', 'base:whole:ms_seed', 'base:whole:recrop_z3', 'base:P:ms_seed', 'base:P:H0',
           'base:P:v10', 'ritnet:whole:H0', 'ritnet:whole:v11', 'ritnet:whole:ms_seed', 'ritnet:P:ms_seed', 'ritnet:P:H0', 'pure:whole:H0',
           'pure:whole:L', 'pure:P:H0', 'pure:P:L', 'ellseg_all:whole:H0']
D_BINS = [(0, 10), (10, 14), (14, 18), (18, 1e9)]


# ---------------------------------------------------------------- 数据整理
def frame_table(items, key, ann):
    """每帧两只眼的标注（整帧坐标）。返回 list(k) of list of dict(state, c, major)。"""
    n = len(items); eyes = [[] for _ in range(n)]
    for kr in key:
        r = ann[kr['item']]
        e = dict(side=kr['side'], state=r['state'])
        if r['state'] == 'visible':
            cx, cy, w, h, _ = r['ellipse']; e.update(c=np.array([cx + kr['x_offset'], cy + kr['y_offset']], float), major=float(max(w, h)))
        eyes[kr['k']].append(e)
    assert all(len(e) == 2 for e in eyes)
    return eyes


def per_frame(eyes, preds):
    n = len(eyes); vis = [[e for e in ee if e['state'] == 'visible'] for ee in eyes]
    inc = np.array([len(v) > 0 for v in vis]); D = np.array([np.mean([e['major'] for e in v]) if v else np.nan for v in vis])
    ok, ratio = {}, {}
    for m in METHODS:
        f, c, mj = preds[m]['found'], preds[m]['centre'], preds[m]['major']; o = np.zeros(n, bool); rt = np.full(n, np.nan)
        for k in range(n):
            if not f[k] or not vis[k] or not np.all(np.isfinite(c[k])): continue
            d = [np.linalg.norm(c[k] - e['c']) for e in vis[k]]; j = int(np.argmin(d))
            o[k] = any(dd <= .1 * e['major'] for dd, e in zip(d, vis[k])); rt[k] = mj[k] / vis[k][j]['major'] if np.isfinite(mj[k]) else np.nan
        ok[m] = o; ratio[m] = rt
    nopupil = np.array([all(e['state'] == 'none' for e in ee) for ee in eyes])
    return inc, D, ok, ratio, nopupil, vis


# ---------------------------------------------------------------- 统计
def boot(subj, inc, fn, seed=SEED_BOOT, nb=NB):
    """按受试者重抽；fn(mask_index_array) -> 标量或数组。"""
    rng = np.random.default_rng(seed); idx = {s: np.where((subj == s) & inc)[0] for s in TEST_SUBJ}; out = []
    for _ in range(nb):
        pick = rng.choice(len(TEST_SUBJ), len(TEST_SUBJ), replace=True)
        out.append(fn(np.concatenate([idx[TEST_SUBJ[i]] for i in pick])))
    return np.array(out, float)


ci = lambda a: [round(float(np.nanpercentile(a, 2.5)), 3), round(float(np.nanpercentile(a, 97.5)), 3)]
pct = lambda x: round(float(np.mean(x)) * 100, 2) if len(x) else None


def diff_test(subj, inc, a, b, thr_pp, need):
    sel = np.where(inc)[0]; pooled = (a[sel].mean() - b[sel].mean()) * 100
    bs = boot(subj, inc, lambda ii: (a[ii].mean() - b[ii].mean()) * 100)
    per = {s: (round(float((a[(subj == s) & inc].mean() - b[(subj == s) & inc].mean()) * 100), 2) if ((subj == s) & inc).any() else None) for s in TEST_SUBJ}
    npos = sum(v is not None and v > 0 for v in per.values()); lo, hi = ci(bs)
    return dict(pooled_pp=round(float(pooled), 2), ci95_pp=[lo, hi], subjects_positive=npos, per_subject_pp=per,
                pass_=bool(pooled >= thr_pp and lo > 0 and npos >= need), criteria=f'pooled >= {thr_pp} pp, CI low > 0, >= {need}/15 subjects > 0')


def logit_fit(x, y, iters=100):
    X = np.column_stack([np.ones_like(x), x]); b = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); W = p * (1 - p) + 1e-9
        step = np.linalg.solve(X.T @ (W[:, None] * X) + 1e-8 * np.eye(2), X.T @ (y - p)); b = b + step
        if np.max(np.abs(step)) < 1e-10: break
    return b


def evaluate(items, key, preds, ann1, ann2, curve, loc):
    n = len(items); subj = np.array([it['subject'] for it in items])
    eyes = frame_table(items, key, ann1); inc, D, ok, ratio, nopupil, vis = per_frame(eyes, preds)
    fp = D * S1; R = {}
    states = {s: int(sum(r['state'] == s for r in ann1.values())) for s in ('visible', 'none', 'unusable')}
    base = dict(n_frames=n, n_halves=len(ann1), annotation_states=states, frames_included=int(inc.sum()),
                frames_included_per_subject={s: int(((subj == s) & inc).sum()) for s in TEST_SUBJ},
                D_px_p5_50_95=[round(float(v), 2) for v in np.nanpercentile(D[inc], [5, 50, 95])],
                footprint_px_p5_50_95=[round(float(v), 2) for v in np.nanpercentile(fp[inc], [5, 50, 95])])

    # R1
    bins = curve['detectors']['3DeepVOG']['bins']; edges = [tuple(float(v) for v in b['px'].split('-')) for b in bins]
    pred_bin = np.full(n, np.nan); bin_id = np.full(n, -1)
    for j, (lo, hi) in enumerate(edges):
        m = (fp >= lo) & (fp < hi); pred_bin[m] = bins[j]['observed']; bin_id[m] = j
    tab = []; judged = []
    allb = sorted(set(edges) | {(13.0, 16.0)})
    for lo, hi in allb:
        m = inc & (fp >= lo) & (fp < hi)
        if not m.any(): continue
        j = edges.index((lo, hi)) if (lo, hi) in edges else None; obs = pct(ok[H0][m])
        row = dict(px=f'{lo:g}-{hi:g}', n=int(m.sum()), observed=obs, predicted=bins[j]['observed'] if j is not None else None,
                   sweep_predicted=bins[j]['sweep_predicted'] if j is not None else None)
        if j is not None and m.sum() >= 30: row['abs_diff_pp'] = round(abs(obs - row['predicted']), 2); judged.append(row['abs_diff_pp'] <= 15)
        tab.append(row)
    med_fp = float(np.median(fp[inc])); h0 = pct(ok[H0][inc])
    R['R1'] = dict(footprint_median_px=round(med_fp, 2), H0_M1_pct=h0, bins=tab, bins_judged=len(judged),
                   mean_bin_prediction_pct=round(float(np.nanmean(pred_bin[inc])), 2),
                   pass_=bool(med_fp < 10 and h0 <= 15 and len(judged) > 0 and all(judged)),
                   criteria='footprint median < 10 px; whole-frame H0 M1 <= 15%; |observed - predicted| <= 15 pp in every bin with >= 30 frames')
    R['R2'] = diff_test(subj, inc, ok[MAIN], ok[H0], 20, 12)
    m8 = inc & (fp < 8)
    R['R3'] = dict(n_frames_lt8=int(m8.sum()), M1_pct=pct(ok[ELL][m8]), pass_=bool(m8.sum() > 0 and np.mean(ok[ELL][m8]) <= .20),
                   criteria='EllSeg-all whole-frame M1 <= 20% on frames with footprint < 8 px')
    R['R4'] = diff_test(subj, inc, ok[R_P], ok[R_H0], 10, 10)

    # R5
    sh, sp = {}, {}
    for s in TEST_SUBJ:
        ii = np.where(subj == s)[0]; f = preds[MAIN]['found'][ii]; mj = preds[MAIN]['major'][ii][f]; mj = mj[np.isfinite(mj)]   # 少数输出报告了瞳孔但没有轴长
        sh[s] = float(np.median(mj)) * S1 / D_SRC if len(mj) else None
        ev = [e['major'] for k in ii for e in vis[k]]; sp[s] = float(np.median(ev)) * S1 / D_SRC if ev else None
    rel = {s: (sh[s] / sp[s] - 1 if sh[s] is not None and sp[s] else None) for s in TEST_SUBJ}
    shv = [v for v in sh.values() if v is not None]; nb_ok = sum(v is not None and abs(v) <= .25 for v in rel.values())
    R['R5'] = dict(s_hat={s: (round(v, 4) if v is not None else None) for s, v in sh.items()}, s_annot={s: (round(v, 4) if v is not None else None) for s, v in sp.items()},
                   rel_err={s: (round(v, 3) if v is not None else None) for s, v in rel.items()}, s_hat_median=round(float(np.median(shv)), 4) if shv else None,
                   a_pass=bool(shv and np.median(shv) < .6), b_subjects_within_25pct=nb_ok, b_pass=bool(nb_ok >= .8 * 15),
                   criteria='(a) median s_hat over 15 < 0.6; (b) >= 80% (12/15) subjects |s_hat/s - 1| <= 25%')

    # R6
    sel = np.where(inc)[0]; x = np.log(D); y = ok[MAIN].astype(float)
    b = logit_fit(x[sel], y[sel])
    bs = boot(subj, inc, lambda ii: logit_fit(x[ii], y[ii]))
    d50 = np.where(bs[:, 1] > 0, np.exp(-bs[:, 0] / np.where(bs[:, 1] > 0, bs[:, 1], 1)), np.nan)
    dbins = []
    for lo, hi in D_BINS:
        m = inc & (D >= lo) & (D < hi)
        dbins.append(dict(D_px=f'{lo:g}-{hi:g}' if hi < 1e8 else f'>={lo:g}', n=int(m.sum()), P_M1_pct=pct(ok[MAIN][m]), H0_M1_pct=pct(ok[H0][m])))
    slope_ci = ci(bs[:, 1])
    R['R6'] = dict(b0=round(float(b[0]), 4), b1_slope=round(float(b[1]), 4), slope_ci95=slope_ci,
                   D50_px=round(float(np.exp(-b[0] / b[1])), 2) if b[1] > 0 else None, D50_ci95=ci(d50),
                   D50_missing_share=round(float(np.mean(~np.isfinite(d50))), 4), D_bins=dbins,
                   a_pass=bool(b[1] > 0 and slope_ci[0] > 0), criteria='(a) slope > 0 and 95% CI excludes 0; (b) report D50 and CI')

    # D：描述
    Dd = dict(methods={m: dict(M1_pct=pct(ok[m][inc]), CI95=ci(boot(subj, inc, lambda ii, m=m: ok[m][ii].mean() * 100)),
                               per_subject={s: pct(ok[m][(subj == s) & inc]) for s in TEST_SUBJ},
                               found_on_nopupil_frames_pct=pct(preds[m]['found'][nopupil]),
                               diameter_ratio_median_on_correct=(round(float(np.nanmedian(ratio[m][ok[m]])), 3) if ok[m].any() and np.isfinite(ratio[m][ok[m]]).any() else None))
                       for m in METHODS},
              n_nopupil_frames=int(nopupil.sum()))
    if loc is not None:
        Dd['locator'] = dict(no_face_pct=pct(loc['loc_face'][:, 2] < 0), eye_from_cascade_pct={s: pct(loc['loc_from_cascade'][:, i]) for i, s in enumerate('LR')})
    if ann2:
        a, bb_ = [], []
        for it, r2 in ann2.items():
            r1 = ann1[it]; a.append(r1['state'] == r2['state'])
            if r1['state'] == r2['state'] == 'visible':
                e1, e2 = r1['ellipse'], r2['ellipse']; m1 = max(e1[2:4]); bb_.append((np.hypot(e1[0] - e2[0], e1[1] - e2[1]), abs(max(e2[2:4]) - m1), m1))
        bb_ = np.array(bb_) if bb_ else np.zeros((0, 3))
        Dd['repeat'] = dict(n=len(ann2), state_agreement_pct=pct(np.array(a)), n_both_visible=len(bb_),
                            centre_dist_px_median=round(float(np.median(bb_[:, 0])), 3) if len(bb_) else None,
                            major_absdiff_px_median=round(float(np.median(bb_[:, 1])), 3) if len(bb_) else None,
                            centre_within_0p1_major_pct=pct(bb_[:, 0] <= .1 * bb_[:, 2]) if len(bb_) else None)
    return dict(base=base, R=R, D=Dd), dict(subj=subj, inc=inc, D=D, footprint=fp, **{f'ok__{m}': ok[m] for m in METHODS})


# ---------------------------------------------------------------- 输入
def load_jsonl(p, n_expect=None):
    rows = [json.loads(l) for l in p.read_text(encoding='utf8').splitlines() if l.strip()]; d = {}
    for r in rows: d[r['item']] = r
    if n_expect is not None: assert len(d) == n_expect, f'{p.name}: {len(d)} of {n_expect}'
    return d


def load_preds(T):
    z = np.load(T / 'pred' / 'predictions.npz')
    want = (T / 'pred' / 'predictions.sha256.txt').read_text(encoding='utf8').split()[0]
    assert hashlib.sha256((T / 'pred' / 'predictions.npz').read_bytes()).hexdigest() == want, 'predictions changed'
    P = {m: {f: z[f"{m.replace(':', '__')}__{f}"] for f in ('found', 'centre', 'major')} for m in METHODS}
    return P, dict(loc_face=z['loc_face'], loc_from_cascade=z['loc_from_cascade'])


def synthetic(seed=1):
    """15 人 × 20 帧；每帧两只眼；按 ln D 的逻辑曲线让 P 命中，整帧 H0 几乎不命中。"""
    rng = np.random.default_rng(seed); items, key, ann1, P = [], [], {}, {m: dict(found=np.zeros(300, bool), centre=np.full((300, 2), np.nan), major=np.full(300, np.nan)) for m in METHODS}
    j = 0
    for si, s in enumerate(TEST_SUBJ):
        dsub = rng.uniform(8, 20)
        for f in range(20):
            k = len(items); xs = int(rng.integers(280, 360)); items.append(dict(k=k, subject=s, split_x=xs)); cs = []
            for side in 'LR':
                st = rng.choice(['visible', 'none', 'unusable'], p=[.85, .1, .05]); off = 0 if side == 'L' else xs
                r = dict(item=j, state=str(st))
                if st == 'visible':
                    d = dsub * rng.uniform(.85, 1.15); cx, cy = rng.uniform(50, 250), rng.uniform(150, 300)
                    r['ellipse'] = [cx, cy, d * .9, d, 0.]; cs.append((np.array([cx + off, cy]), d))
                ann1[j] = r; key.append(dict(item=j, k=k, side=side, x_offset=off, y_offset=0)); j += 1
            for m in METHODS:
                if not cs: continue
                c, d = cs[0]; pr = 1 / (1 + np.exp(-(6 * (np.log(d) - np.log(13))))) if ':P:' in m else .02
                if rng.random() < pr: P[m]['found'][k] = True; P[m]['centre'][k] = c + rng.normal(0, .02 * d, 2); P[m]['major'][k] = d * rng.uniform(.9, 1.1)
                elif rng.random() < .3: P[m]['found'][k] = True; P[m]['centre'][k] = c + 50; P[m]['major'][k] = 30.
    ann2 = {i: dict(ann1[i]) for i in list(ann1)[:50]}
    return items, key, ann1, ann2, P


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--annotator'); ap.add_argument('--synthetic', action='store_true'); a = ap.parse_args()
    here = Path(__file__).resolve().parent; T = Path(a.dir).resolve()
    curve_p = here.parent / 'elevation_20261207' / 'A1_real_curve' / 'real_curve.json'
    rec = (here / '协议_冻结.sha256.txt').read_text(encoding='utf8')
    assert hashlib.sha256(curve_p.read_bytes()).hexdigest().upper() in rec.upper(), 'frozen curve changed'
    curve = json.loads(curve_p.read_text(encoding='utf8')); t0 = time.time()
    if a.synthetic:
        items, key, ann1, ann2, P = synthetic(); loc = None; out = T / 'synthetic_check'; out.mkdir(parents=True, exist_ok=True)
        res, arr = evaluate(items, key, P, ann1, ann2, curve, loc)
        R = res['R']
        assert R['R1']['H0_M1_pct'] < 15 and R['R2']['pooled_pp'] > 20 and R['R6']['b1_slope'] > 0, 'synthetic sanity'
        assert 8 < R['R6']['D50_px'] < 20, R['R6']['D50_px']
        assert res['D']['repeat']['state_agreement_pct'] == 100.0
        (out / 'synthetic_results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf8')
        print('synthetic OK', json.dumps({k: {kk: v[kk] for kk in v if kk in ('pass_', 'a_pass', 'b_pass', 'pooled_pp', 'D50_px', 'b1_slope', 'H0_M1_pct', 'footprint_median_px')} for k, v in R.items()}, ensure_ascii=False),
              round(time.time() - t0), 's'); return
    assert a.annotator, '--annotator required'
    out = T / 'results'; assert not (out / 'results.json').exists(), 'results exist; scoring runs once'
    meta = json.loads((T / 'items_meta.json').read_text(encoding='utf8')); items = meta['items']
    key = json.loads((T / 'annotation_key.json').read_text(encoding='utf8'))
    ANN = T / 'annotation'; want = (ANN / 'annotation_set.sha256.txt').read_text(encoding='utf8').split()[0]
    assert hashlib.sha256((ANN / 'annotation_set.json').read_bytes()).hexdigest() == want
    ann1 = load_jsonl(ANN / 'annotations' / f'{a.annotator}_pass1.jsonl', len(key))
    p2 = ANN / 'annotations' / f'{a.annotator}_pass2.jsonl'; ann2 = load_jsonl(p2, 50) if p2.exists() else None
    P, loc = load_preds(T)
    res, arr = evaluate(items, key, P, ann1, ann2, curve, loc)
    res['provenance'] = dict(utc=time.strftime('%Y-%m-%d %H:%M:%S'), annotator=a.annotator, repeat_present=ann2 is not None,
                             script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                             predictions_sha256=(T / 'pred' / 'predictions.sha256.txt').read_text(encoding='utf8').split()[0],
                             pass1_sha256=hashlib.sha256((ANN / 'annotations' / f'{a.annotator}_pass1.jsonl').read_bytes()).hexdigest())
    out.mkdir(exist_ok=True)
    np.savez(out / 'per_frame.npz', **arr)
    (out / 'results.json').write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding='utf8')
    print(json.dumps(res['R'], indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
