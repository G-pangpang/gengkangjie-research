"""Expose the classical detectors of PyPupilEXT 0.0.1 (PuRe, PuReST, ElSe, ExCuSe) to the shared deep venv.

PyPupilEXT is installed in this project's own venv (envs/pypupilext_py39, same CPython 3.9.23 base as the
shared venv). Its site-packages is APPENDED to sys.path so every package the shared venv already has
(numpy, cv2, torch, ...) still resolves from the shared venv; only pypupilext itself comes from ours.
Nothing is installed into, or written to, the shared venv.
"""
import sys, io, contextlib, hashlib
from pathlib import Path
import common

ENV = common.ROOT / 'envs' / 'pypupilext_py39'
SITE = ENV / 'Lib' / 'site-packages'
WHEEL = common.ROOT / 'envs/_downloads/pypupilext_v0.0.1-beta/PyPupilEXT-0.0.1-cp39-cp39-win_amd64.whl'
WHEEL_SHA256 = '0a04a9c6511ac65f0c3bc26d152f6fefaf430bb1125bbf23860186c6865a8d50'
if str(SITE) not in sys.path:
    sys.path.append(str(SITE))
with contextlib.redirect_stdout(io.StringIO()):   # the package prints a banner on import
    import pypupilext as pp


def provenance():
    pyd = Path(pp.__file__).parent / '_pypupil.cp39-win_amd64.pyd'
    return dict(package='PyPupilEXT 0.0.1 (openPupil, release v0.0.1-beta, Windows cp39 wheel)',
                wheel=str(WHEEL.relative_to(common.ROOT)), wheel_sha256=WHEEL_SHA256,
                wheel_sha256_now=hashlib.sha256(WHEEL.read_bytes()).hexdigest(),
                pyd_sha256=hashlib.sha256(pyd.read_bytes()).hexdigest(), module=str(Path(pp.__file__)),
                python=sys.version, licence='PuRe/PuReST/ElSe/ExCuSe code (EyeRecToo, Santini/Fuhl et al.): non-commercial academic use; cite the original papers')
