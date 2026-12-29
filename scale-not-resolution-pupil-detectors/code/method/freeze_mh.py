"""Write the MH-Canon v1.0 freeze record (hashes + pre-registered Phase-1 analyses). Refuses to overwrite a different record."""
import common
import json, hashlib
from pathlib import Path
import mh_canon as MH
import mh_run as R

H = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
here = Path(__file__).resolve().parent
src = common.OUT / 'source_scale.json'
spec = dict(
    method=MH.FROZEN, d_src=json.loads(src.read_text(encoding='utf8')),
    code_sha256={n: H(here / n) for n in ['mh_canon.py', 'backbones.py', 'mh_run.py', 'phase0_predict.py', 'common.py']},
    source_scale_sha256=H(src),
    reproduction='check/repro_vs_phase0.json: identical to Phase-0 offline three-way on OpenEDS/ExCuSe first 300 (both models); on neepu 5/300 (original) and 2/300 (replay_s0) frames differ only where the offline rule returned an empty centre although a candidate had one (fixed by the finite-centre rule); found_pupil differs on 1/300 because A now also requires an in-image centre.',
    status='Frozen before any Phase-1 evaluation. All datasets listed in mh_run.DATASETS are DEVELOPMENT data (seen in Phase 0 or earlier). Nothing here is a blind test.',
    preregistered=dict(
        models=R.MODELS, datasets=R.DATASETS, mrl='full open set (no stride) and full closed set',
        primary=['H0 (legacy) vs MH-Canon(found) vs MH-Canon(found_pupil); same metrics and macro-averaging as Phase 0',
                 'replay reported as 3-seed mean and range; half_s0 and original single checkpoints'],
        no_changes='No parameter of MH-Canon may be changed after this record. Any variant is reported as an ablation with its own label.'),
)
f = R.OUT1 / 'mh_canon_freeze.json'
if f.exists():
    old = json.loads(f.read_text(encoding='utf8'))
    assert old == json.loads(json.dumps(spec)), 'freeze record differs; code or parameters changed after freezing'
    print('freeze record verified')
else:
    common.dump(f, spec); print('freeze record written', f)
