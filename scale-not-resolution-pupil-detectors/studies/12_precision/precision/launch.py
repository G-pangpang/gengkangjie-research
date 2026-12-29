import sys
from pathlib import Path
PK = Path(__file__).resolve().parents[1] / 'pkg'; sys.path.insert(0, str(PK))
from portable_runtime import install
install(PK, 'scale')(Path(__file__).resolve().parent / 'ritnet_repro.py', sys.argv[1:])
