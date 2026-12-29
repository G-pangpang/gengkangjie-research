"""End-to-end test of apure_eval.py on fully SYNTHETIC data (no APURE content). Implanted effects:
  - H0 fails more often when s > 1 (large pupils), MH less, track almost never;
  - H0 major axis biased upward with size (log ratio to the truth rises 0.10 per doubling); MH / track unbiased;
  - tones every 4 s -> +6 % dilation peaking ~1.2 s; Pupil Labs confidence drops for large pupils.
  python apure_eval_synthtest.py <scratch dir>
Expected: Z1d holds, Z2 slope > 0 for H0, C6 dilation ~ +4..6 % for track, human pairs ~ 1 per pair, Z4 amplitude > 0.
"""
import sys, json, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import apure_eval as E
import apure_video as AV

N = 4000; FPS = 60.0; ONSET0 = 2.0
SUBJ = [f'{i}{g}' for g in 'FM' for i in range(1, 11)]
rng = np.random.default_rng(7)


def video_name(s, c, e): return f'{s}/{c}/eye_{e}.mp4'


def truth(subj, cond, eye, idx):
    base = {s: 60 * (1.35 if int(s[:-1]) <= 5 else 1.0) * np.exp(rng.normal(0, .12)) for s in [subj]}[subj] if False else BASE[subj] * (1.03 if eye == 'left' else 1.0)
    t = idx / FPS; slow = 1 + .12 * np.sin(2 * np.pi * t / 40 + PH[subj])
    ev = np.zeros_like(t)
    if cond == 'audio':
        ph = (t - ONSET0) % 4.0; ev = np.where(t >= ONSET0, .06 * np.exp(-((ph - 1.2) / .6) ** 2), 0)
    return base * slow * (1 + ev)


BASE = {s: 70 * (1.35 if int(s[:-1]) <= 5 else 1.0) * float(np.exp(rng.normal(0, .12))) for s in SUBJ}
PH = {s: float(rng.uniform(0, 6.28)) for s in SUBJ}


def p_correct(s, method):
    ex = np.maximum(0, np.log2(s / 1.0))
    return {'H0': 1 / (1 + np.exp(-(3.2 - 6 * ex))), 'MH': 1 / (1 + np.exp(-(3.8 - 3 * ex))), 'track': np.full_like(s, .985), 'pure': 1 / (1 + np.exp(-(2.5 - 4 * ex)))}[method]


def pred_arrays(subj, cond, eye, idx):
    Dt = truth(subj, cond, eye, idx); s = Dt * .6 / E.D_SRC; c = np.column_stack([200 + 0 * idx, 210 + 0 * idx]).astype(float)
    out = {}
    for m in ('H0', 'MH', 'track', 'pure'):
        ok = rng.random(len(idx)) < p_correct(s, m)
        cc = c + np.where(ok[:, None], rng.normal(0, 1, (len(idx), 2)), 40)
        bias = (1 + .10 * np.log2(s)) if m == 'H0' else 1.0
        mj = np.where(ok, Dt * bias * (1 + rng.normal(0, .01, len(idx))), Dt * 2.5)
        out[m] = (np.ones(len(idx), bool), cc, mj)
    return out, Dt


def write_xlsx(path, sheets):
    """Minimal stdlib xlsx writer (inline strings / numbers)."""
    def col(j): return chr(65 + j)
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('[Content_Types].xml', '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/></Types>')
        rels = ''.join(f'<Relationship Id="rId{k + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{k + 1}.xml"/>' for k in range(len(sheets)))
        z.writestr('xl/_rels/workbook.xml.rels', f'<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rels}</Relationships>')
        sh = ''.join(f'<sheet name="{n}" sheetId="{k + 1}" r:id="rId{k + 1}"/>' for k, n in enumerate(sheets))
        z.writestr('xl/workbook.xml', f'<?xml version="1.0"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>{sh}</sheets></workbook>')
        for k, (n, rows) in enumerate(sheets.items()):
            xml = []
            for i, r in enumerate(rows):
                cells = ''.join((f'<c r="{col(j)}{i + 1}" t="inlineStr"><is><t>{v}</t></is></c>' if isinstance(v, str) else f'<c r="{col(j)}{i + 1}"><v>{v}</v></c>') for j, v in enumerate(r))
                xml.append(f'<row r="{i + 1}">{cells}</row>')
            z.writestr(f'xl/worksheets/sheet{k + 1}.xml', f'<?xml version="1.0"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>{"".join(xml)}</sheetData></worksheet>')


def main():
    S = Path(sys.argv[1]); P = S / 'prot'; R = S / 'run'; DR = S / 'data'
    for d in (P / 'annotations', R, DR): d.mkdir(parents=True, exist_ok=True)
    items = []; pid = 0
    for subj in SUBJ:
        for j in range(3):
            t = 10 + j * 15 + rng.uniform(0, 10)
            for mem, tt in (('A', t), ('B', t + 2)):
                for eye in ('left', 'right'):
                    items.append(dict(item=len(items), point=pid, subject=subj, illumination='low' if int(subj[:-1]) <= 5 else 'high', condition='audio', eye=eye,
                                      stratum='audio_pair', pair=f'{subj}-p{j}', member=mem, t_s=tt, frame=int(tt * FPS), video=video_name(subj, 'audio', eye)))
                pid += 1
        for j in range(3):
            tt = (j + .5) * N / FPS / 3
            for eye in ('left', 'right'):
                items.append(dict(item=len(items), point=pid, subject=subj, illumination='low' if int(subj[:-1]) <= 5 else 'high', condition='baseline', eye=eye,
                                  stratum='baseline_equidistant', pair=None, member=None, t_s=tt, frame=int(tt * FPS), video=video_name(subj, 'baseline', eye)))
            pid += 1
    (P / 'annotation_set.json').write_text(json.dumps(dict(items=items)), encoding='utf8')
    ann = []
    for it in items:
        Dt = truth(it['subject'], it['condition'], it['eye'], np.array([it['frame']]))[0] * (1 + rng.normal(0, .01))
        st = 'visible' if rng.random() > .04 else 'none'
        ann.append(dict(item=it['item'], state=st, **({'ellipse': [200., 210., Dt, Dt * .9, 0.], 'occluded': bool(rng.random() < .05)} if st == 'visible' else {})))
    (P / 'annotations' / 'A_pass1.jsonl').write_text('\n'.join(json.dumps(a) for a in ann) + '\n', encoding='utf8')
    (P / 'annotations' / 'A_pass2.jsonl').write_text('\n'.join(json.dumps(a) for a in ann[:50]) + '\n', encoding='utf8')
    by_v = {}
    for it in items: by_v.setdefault(it['video'], set()).add(it['frame'])
    for subj in SUBJ:
        for cond in ('audio', 'baseline'):
            for eye in ('left', 'right'):
                v = video_name(subj, cond, eye); idx = np.array(sorted(set(range(0, N, 4)) | by_v[v])); arr, Dt = pred_arrays(subj, cond, eye, idx); n = len(idx)
                key = v.replace('/', '__')
                f0, c0, m0 = arr['H0']; f1, c1, m1 = arr['MH']
                z = dict(idx=idx, found=f1, found_pupil=f1, centre=c1, pick=np.full(n, 1), conf3=np.ones((n, 3)), pv3=np.ones((n, 3), bool),
                         centre3=np.stack([c0, c1, c1], 1), axes3=np.stack([np.column_stack([m0, m0 * .9]), np.column_stack([m1, m1 * .9]), np.column_stack([m1, m1 * .9])], 1),
                         found_h0=f0, found_h1=f0, pv_h1=f0, conf_h1=np.ones(n), centre_h1=c0, scale_a=np.ones(n), scale_b=np.ones(n), forwards=np.full(n, 4))
                for arm in ('v10_original', 'v10_replay_s0', 'v10_replay_s1', 'v10_replay_s2', 'v10_ritnet'):
                    (R / arm).mkdir(exist_ok=True); np.savez_compressed(R / arm / f'{key}.npz', **z)
                ft, ct, mt = arr['track']
                for arm in ('v11_original', 'v11_replay_s0', 'v11_ritnet'):
                    (R / arm).mkdir(exist_ok=True); np.savez_compressed(R / arm / f'{key}.npz', idx=idx, found=ft, found_any=ft, centre=ct, axes=np.column_stack([mt, mt * .9]))
                (R / 'track').mkdir(exist_ok=True); np.savez_compressed(R / 'track' / f'{key}.npz', idx=idx, found=ft, centre=ct, major=mt, conf=np.ones(n), forwards=np.ones(n), mode=np.ones(n))
                fp, cp, mp = arr['pure']; cl = {}
                for cfg in ('pure', 'pure_wide', 'else', 'excuse'):
                    cl.update({f'{cfg}_centre': cp, f'{cfg}_size': np.column_stack([mp, mp * .9]), f'{cfg}_angle': np.zeros(n), f'{cfg}_conf': np.full(n, .9), f'{cfg}_s': np.full(n, .6), f'{cfg}_ms': np.ones(n)})
                (R / 'classic').mkdir(exist_ok=True); np.savez_compressed(R / 'classic' / f'{key}.npz', idx=idx, **cl)
                (R / 'purest').mkdir(exist_ok=True); np.savez_compressed(R / 'purest' / f'{key}.npz', idx=idx, purest_centre=cp, purest_size=np.column_stack([mp, mp * .9]), purest_angle=np.zeros(n), purest_conf=np.full(n, .9))
        for eye, side in (('left', 'sx'), ('right', 'dx')):
            sheets = {}
            for cond, name in (('audio', 'audio'), ('baseline', 'baseline')):
                fr = np.arange(N); Dt = truth(subj, cond, eye, fr); s = Dt * .6 / E.D_SRC; t = fr / FPS
                conf = np.clip(.95 - .5 * np.maximum(0, np.log2(s / 1.0)) + rng.normal(0, .05, N), 0, 1)
                aud = ((t >= ONSET0) & (((t - ONSET0) % 4.0) < .5)).astype(int) if cond == 'audio' else np.zeros(N, int)
                rows = [['milliseconds', 'diameter', 'confidence', 'blink', 'audio']] + [[round(1000 * t[k], 2), round(float(Dt[k] * (1 + rng.normal(0, .01))), 3), round(float(conf[k]), 3), 0, int(aud[k])] for k in range(N)]
                sheets[name] = rows
            (DR / subj).mkdir(exist_ok=True); write_xlsx(DR / subj / f'{subj}_{side}.xlsx', sheets)
    AV.container_frames = lambda p: N
    res = E.run(P, R, DR, 'A', out=S / 'results_synth.json', check=False)
    show = dict(M1={k: res['M1'][k] for k in ('v10:original:H0', 'v10:original:MH', 'track', 'pure:any:raw')}, Y={k: v.get('verdict') for k, v in res['Y'].items() if isinstance(v, dict) and 'verdict' in v},
                Z1a=res['Z1']['Z1a'], Z1b=res['Z1']['Z1b'], Z1c=res['Z1']['Z1c'], Z1d={k: res['Z1']['Z1d'][k] for k in ('validity', 'p', 'amp_H0', 'amp_H0_ci', 'amp_MH', 'verdict', 'Z2_dense_slope', 'within_ID_span_median')},
                Z2={k: v for k, v in res['Z2'].items()}, C5=res['C5'], C6={m: v for m, v in res['C6_Z3']['methods'].items()}, Z3=res['C6_Z3']['Z3'],
                human=dict(n=res['C6_Z3']['human_pairs']['n_valid_pairs'], pct=res['C6_Z3']['human_pairs']['human_dilation_pct']), vs_human=res['C6_Z3']['methods_vs_human_pairs'],
                onset=list(res['C6_Z3']['onset_check'].items())[:2], Z4=res['Z4_pupil_labs'], rep=res['repeatability'], fallback=res['fallback'], desc=res['descriptives'])
    print(json.dumps(show, indent=1, default=str))


if __name__ == '__main__':
    main()
