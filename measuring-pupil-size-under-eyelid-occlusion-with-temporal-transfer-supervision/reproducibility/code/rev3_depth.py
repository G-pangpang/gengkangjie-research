"""R3-C, label-only part (revision3_plan.md): occlusion depth covered by the TTS targets and by the synthetic arms on TRAIN frames.
Depth f = covered fraction of the pupil height at the pupil column: (upper-lid chain - top of the target ellipse) / ellipse height.
For TTS targets the ellipse is the neighbouring clean label and the lid is the frame's own 12-point polygon (which does not follow
the lashes). For the synthetic arms f is drawn by construction. No images, no models. Writes revision3_20261108/depth_coverage.json."""
import sys, math, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import amodal_train as M, amodal_train2 as M2

def main():
    ds = M.Frames('train', False); L = ds.m['landmarks']; T = ds.m['amodal_target']; gap = ds.m['target_gap']; cat = ds.cat; valid = ds.valid
    ok = np.isfinite(L).all((1, 2)) & np.isfinite(T).all(1) & (np.abs(gap) > 0) & np.isin(cat, [1, 2, 3])
    f = np.full(len(cat), np.nan)
    for i in np.where(ok)[0]:
        P = L[i, 0:12].astype(float); up, _ = M2.chains(P); cx, cy, a, b, t = [float(v) for v in T[i]]
        half = math.sqrt((a * math.sin(t)) ** 2 + (b * math.cos(t)) ** 2); f[i] = float(np.clip((M2.interp_chain(P, up, cx) - (cy - half)) / (2 * half), 0, 1))
    SP = M.SAMPLE_P; out = dict(definition=__doc__.split('\n')[1].strip(), sample_p=list(SP), tts={})
    for c, nm in [(1, 'near_lid'), (2, 'lid_contact'), (3, 'heavy')]:
        v = f[ok & (cat == c)]; share = float((ok & (cat == c) & valid).sum() / ((cat == c) & valid).sum())
        out['tts'][nm] = dict(frames_with_target=int(len(v)), share_of_category_with_target=share, batch_share_with_target=SP[c] * share,
                              f_percentiles_5_25_50_75_95=np.percentile(v, [5, 25, 50, 75, 95]).round(3).tolist(), f_ge_0_5=float((v >= 0.5).mean()), f_ge_0_75=float((v >= 0.75).mean()))
    w = np.array([SP[c] / ((cat == c) & valid).sum() for c in cat[ok]]); ff = f[ok]
    out['tts']['batch_share_polygon_f_ge'] = {str(x): float(w[ff >= x].sum()) for x in [0.5, 0.75, 0.9]}
    out['tts']['batch_share_state5_with_target'] = out['tts']['heavy']['batch_share_with_target']
    qa = json.loads((M.OUT / 'revision3_20261108/qa/synth_deep_qa.json').read_text(encoding='utf8'))
    for nm, hi in [('synth', 0.75), ('synth_deep', 0.95)]:
        out[nm] = dict(f_range=[0.30, hi], synthetic_fraction_of_batch=0.15, batch_share_f_ge_0_5=0.15 * max(0, hi - 0.5) / (hi - 0.3), batch_share_f_ge_0_75=0.15 * max(0, hi - 0.75) / (hi - 0.3),
                       realised_f_on_600_clean_frames=qa[nm])
    (M.OUT / 'revision3_20261108/depth_coverage.json').write_text(json.dumps(out, indent=1), encoding='utf8'); print(json.dumps(out, indent=1))

if __name__ == '__main__':
    main()
