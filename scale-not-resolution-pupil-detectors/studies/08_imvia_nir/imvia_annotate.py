"""IMVIA-NIR 检验集盲标注入口（冻结协议 §4）。由 MR-NIRP mrnirp_annotate.py 改写，只改窗口标题与说明。

冻结的标注工具 aria_annotate.py（v4）从归档包原样导入，不做任何修改；只在内存里把它的目录指向本检验的 annotation 文件夹。
  - 核对 annotation_set.json 的 sha256（与建帧时写的 annotation_set.sha256.txt 一致）；
  - 工具逐张核对 PNG 的 sha256；界面只显示图像，不显示受试者、左右或任何算法结果；
  - 输出：<test>/annotation/annotations/<标注者>_pass<k>.jsonl（可续标；每确认一张立即保存）；
  - 第 2 轮（50 张重复）要求与第 1 轮同一标注者，且在第 1 轮最后一张之后 ≥ 12 小时开始。

  C:\\scale_rt\\python\\python.exe -I imvia_annotate.py --pkg <pkg> --test <test_dir> --annotator <名字> --pass 1|2 [--render-test <dir>]
"""
import sys, json, hashlib, argparse, datetime
from pathlib import Path
import numpy as np, cv2   # 先从本机运行环境导入，再把网络目录放进 sys.path

ap = argparse.ArgumentParser()
ap.add_argument('--pkg', required=True); ap.add_argument('--test', required=True); ap.add_argument('--annotator', required=True)
ap.add_argument('--pass', dest='pss', type=int, choices=[1, 2], default=1); ap.add_argument('--render-test')
a = ap.parse_args()
PKG = Path(a.pkg).resolve(); TEST = Path(a.test).resolve(); ANN = TEST / 'annotation'
assert a.annotator.isascii() and a.annotator.isalnum(), 'annotator: letters/digits only'
want = (ANN / 'annotation_set.sha256.txt').read_text(encoding='utf8').split()[0]
assert hashlib.sha256((ANN / 'annotation_set.json').read_bytes()).hexdigest() == want, 'annotation_set.json changed'
assert (TEST / 'pred' / 'predictions.sha256.txt').exists() or a.render_test, 'predictions must be made (and hashed) before annotation starts'

existing = sorted(p.name for p in (ANN / 'annotations').glob('*_pass1.jsonl')) if (ANN / 'annotations').exists() else []
now = datetime.datetime.utcnow()
if a.pss == 1 and not a.render_test:
    assert all(n == f'{a.annotator}_pass1.jsonl' for n in existing), f'pass 1 already started by another annotator: {existing}'
if a.pss == 2 and not a.render_test:
    p1f = ANN / 'annotations' / f'{a.annotator}_pass1.jsonl'
    assert p1f.exists(), 'pass 2 must be done by the pass-1 annotator'
    p1 = [json.loads(l) for l in p1f.read_text(encoding='utf8').splitlines() if l.strip()]
    n_all = len(json.loads((ANN / 'annotation_set.json').read_text(encoding='utf8'))['items'])
    assert len({r['item'] for r in p1}) == n_all, f'pass 1 not complete ({len(p1)}/{n_all})'
    p1_end = max(datetime.datetime.fromisoformat(r['utc']) for r in p1)
    assert (now - p1_end).total_seconds() >= 12 * 3600, f'pass 2 must start >= 12 h after pass 1 ended ({p1_end}Z UTC)'

sys.path.insert(0, str(PKG / 'project' / 'experiments' / 'v2_geometry_consistency'))
import aria_annotate as T
T.ANN = ANN
T.WIN = 'Pupil annotation (IMVIA)'
tool = Path(T.__file__)
log = dict(utc=now.isoformat(timespec='seconds'), event='render_test' if a.render_test else 'session_start', annotator=a.annotator, pass_=a.pss,
           tool=tool.name, tool_version=T.TOOL_VERSION, tool_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(), annotation_set_sha256=want)
with (TEST / 'session_log.jsonl').open('a', encoding='utf8') as fh: fh.write(json.dumps(log, ensure_ascii=False) + '\n')
sys.argv = ['aria_annotate.py', '--annotator', a.annotator, '--pass', str(a.pss)] + (['--render-test', a.render_test] if a.render_test else [])
T.main()
