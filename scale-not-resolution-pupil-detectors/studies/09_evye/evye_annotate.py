"""EV-Eye 标注核对入口（50 张，只标一轮）。由 IMVIA imvia_annotate.py 改写：冻结标注工具 aria_annotate.py（v4）原样导入，
只把目录指向 check/annotation；标注者代号固定为 D（写在启动文件里，避免手误）。要求检验集预测已经生成并记录哈希。

  C:\\scale_rt\\python\\python.exe -I evye_annotate.py --pkg <pkg> --check <check dir> --run <run dir>
"""
import sys, json, hashlib, argparse, datetime
from pathlib import Path
import numpy as np, cv2

ap = argparse.ArgumentParser(); ap.add_argument('--pkg', required=True); ap.add_argument('--check', required=True); ap.add_argument('--run', required=True)
a = ap.parse_args()
PKG = Path(a.pkg).resolve(); CHK = Path(a.check).resolve(); ANN = CHK / 'annotation'; RUN = Path(a.run).resolve()
want = (ANN / 'annotation_set.sha256.txt').read_text(encoding='utf8').split()[0]
assert hashlib.sha256((ANN / 'annotation_set.json').read_bytes()).hexdigest() == want, 'annotation_set.json changed'
assert (RUN / 'predictions.sha256.txt').exists(), 'test predictions must be made (and hashed) before annotation starts'
sys.path.insert(0, str(PKG / 'project' / 'experiments' / 'v2_geometry_consistency'))
import aria_annotate as T
T.ANN = ANN; T.WIN = 'Pupil annotation (EV-Eye check)'
tool = Path(T.__file__); now = datetime.datetime.utcnow()
log = dict(utc=now.isoformat(timespec='seconds'), event='session_start', annotator='D', pass_=1, tool=tool.name, tool_version=T.TOOL_VERSION,
           tool_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(), annotation_set_sha256=want)
with (CHK / 'session_log.jsonl').open('a', encoding='utf8') as fh: fh.write(json.dumps(log, ensure_ascii=False) + '\n')
sys.argv = ['aria_annotate.py', '--annotator', 'D', '--pass', '1']
T.main()
