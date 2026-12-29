"""v2 Phase-0 shared helpers.

Path shim only: frozen uda_pilot code is imported unchanged. prepare.py still
inserts the removed C-drive path; we put the relocated shared experiments
folder on sys.path first so its helper modules resolve. No frozen file is
modified and all outputs go to research/v2_phase0_20261104.
"""
import os, sys, json
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '2')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UDA = ROOT / 'experiments' / 'uda_pilot'
SHARED = Path(r'<workstation>\方向一联合定位\瞳孔检测')
OUT = ROOT / 'research' / 'v2_phase0_20261104'
OUT.mkdir(parents=True, exist_ok=True)
for p in [str(SHARED / 'experiments'), str(UDA)]:
    if p not in sys.path: sys.path.insert(0, p)
sys.stdout.reconfigure(encoding='utf8')


def dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding='utf8')
