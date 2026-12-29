"""APURE annotation set (direction A): sampling by stimulus timing only. Written and frozen BEFORE any APURE frame is
decoded, any detector is run, or any per-subject Pupil Labs table is opened.

What is known before the freeze (La Rosa et al. 2024, Data 9:43, §3.3; research/p0_literature/文献检索_P0.md §5):
  2000 Hz tone, 500 ms, one every 4 s for about 4 min ("audio" recording); a separate ~4 min recording without stimuli
  ("baseline"). Onset times relative to the video are stored only in the per-subject tables ("audio" column), which also
  contain algorithm diameters and therefore stay closed until the protocol freeze. audio_stimuli.xlsx holds only the tone
  frequency/level. The mp4 files have no audio track and constant 60 fps timing.

Design that balances the strata without knowing the stimulus phase:
  audio recording   : N_PAIRS time pairs (t, t + HALF_PERIOD) per ID, t uniform within N_PAIRS equal segments of the central
                      window [0.15 T, 0.80 T] (to stay inside the ~240 s stimulation block). With strictly periodic 4 s
                      stimulation, the post-onset dilation window [0.5, 2.5) s covers exactly half of each cycle, so one
                      member of every pair lies in it and the other in the complementary phase [2.5, 4.5) s ("baseline phase":
                      late recovery + the first 0.5 s after the next onset, before a response can start). Which member is
                      which is determined after the freeze from the "audio" column. If the stimulation is not strictly
                      periodic, the halves are approximate; the classification still uses the actual onsets.
  baseline recording: N_BASE frames at the centres of N_BASE equal time segments ("equidistant frames").
  Both eyes are annotated at every time point (frame index = floor(t * 60), clipped to the shorter video): left/right pairs
  for the inter-ocular analyses. Left/right start offsets are unknown and disclosed.
Totals: 20 IDs x (2 * N_PAIRS + N_BASE) time points x 2 eyes = 360 images; N_REPEAT re-annotated in pass 2 (>= 12 h later).
Presentation order is a random permutation (IDs, conditions, eyes and strata mixed); no label is shown to the annotator.

  python -I apure_sampling.py     (writes research/apure_protocol/annotation_set_core.json once; afterwards asserts unchanged)
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROT = HERE.parent / 'research' / 'apure_protocol'
SEED = 20261111
FPS = 60.0
N_PAIRS, N_BASE, N_REPEAT = 3, 3, 50
PERIOD_S = 4.0
HALF_PERIOD = PERIOD_S / 2
CENTRAL = (0.15, 0.80)
POST_WIN = (0.5, 2.5)             # s after onset: dilation window (analysis definition, applied after the freeze)
STIM = dict(tone='2000 Hz, 500 ms', period_s=PERIOD_S, block='about 4 min', onsets='unknown before the freeze (per-subject tables, "audio" column)',
            source='La Rosa et al. 2024, Data 9(3):43, section 3.3')
SUBJECTS = [f'{i}{g}' for g in 'FM' for i in range(1, 11)]
COND_DIR = {'1F': {'audio': 'video with stimuli', 'baseline': 'video without stimuli - baseline'}}


def video_path(subj, cond, eye):
    d = COND_DIR.get(subj, {}).get(cond, cond); return f'{subj}/{d}/eye_{eye}.mp4'


def frame_counts():
    probe = json.loads((PROT / 'mp4_container_probe.json').read_text(encoding='utf8'))
    return {k: [t for t in v['tracks'] if t.get('handler') == 'vide'][0]['samples'] for k, v in probe.items()}


def build():
    rng = np.random.default_rng(SEED); nf = frame_counts(); points = []
    for subj in SUBJECTS:
        n_a = min(nf[video_path(subj, 'audio', e)] for e in ('left', 'right')); T_a = n_a / FPS
        a, b = CENTRAL[0] * T_a, CENTRAL[1] * T_a - HALF_PERIOD; edges = np.linspace(a, b, N_PAIRS + 1)
        for j in range(N_PAIRS):
            t = float(rng.uniform(edges[j], edges[j + 1]))
            for member, tt in (('A', t), ('B', t + HALF_PERIOD)):
                points.append(dict(subject=subj, condition='audio', stratum='audio_pair', pair=f'{subj}-p{j}', member=member, t_s=tt, n_frames=n_a))
        n_b = min(nf[video_path(subj, 'baseline', e)] for e in ('left', 'right')); T_b = n_b / FPS
        for j in range(N_BASE):
            points.append(dict(subject=subj, condition='baseline', stratum='baseline_equidistant', pair=None, member=None, t_s=(j + .5) * T_b / N_BASE, n_frames=n_b))
    items = []
    for p_id, p in enumerate(points):
        f = int(min(np.floor(p['t_s'] * FPS), p['n_frames'] - 1))
        for eye in ('left', 'right'):
            items.append(dict(item=len(items), point=p_id, subject=p['subject'], illumination=('low' if int(p['subject'][:-1]) <= 5 else 'high'),
                              condition=p['condition'], eye=eye, stratum=p['stratum'], pair=p['pair'], member=p['member'], t_s=round(p['t_s'], 4), frame=f,
                              video=video_path(p['subject'], p['condition'], eye)))
    order = rng.permutation(len(items)).tolist()
    repeat = sorted(rng.choice(len(items), N_REPEAT, replace=False).tolist()); rep_order = rng.permutation(repeat).tolist()
    return dict(seed=SEED, fps=FPS, n_pairs=N_PAIRS, n_base=N_BASE, half_period_s=HALF_PERIOD, central_window=CENTRAL, post_window_s=POST_WIN, stim=STIM,
                items=items, pass1_order=order, repeat_items=repeat, pass2_order=rep_order)


if __name__ == '__main__':
    aset = build(); dest = PROT / 'annotation_set_core.json'
    if dest.exists(): assert json.loads(dest.read_text(encoding='utf8')) == json.loads(json.dumps(aset)), 'annotation set changed'
    else: dest.write_text(json.dumps(aset, indent=1, ensure_ascii=False), encoding='utf8')
    it = aset['items']
    print(len(it), 'items;', {s: sum(x['stratum'] == s for x in it) for s in ('audio_pair', 'baseline_equidistant')}, 'videos', len({x['video'] for x in it}),
          'repeat', len(aset['repeat_items']), 'repeat strata', {s: sum(it[k]['stratum'] == s for k in aset['repeat_items']) for s in ('audio_pair', 'baseline_equidistant')})
