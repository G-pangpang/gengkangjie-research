"""Blind annotation for the second Aria test: the unchanged aria_annotate.py tool (v4) pointed at the new annotation folder.

  envs\\pypupilext_py39\\Scripts\\python.exe -I experiments\\v2_geometry_consistency\\aria2_annotate.py --annotator <A|B> --pass 1
Writes research/v2_external6_aria2_20261129/annotation/annotations/<annotator>_pass<k>.jsonl. Shows images only.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I drops the script directory
import aria_annotate as T

T.ANN = Path(__file__).resolve().parents[2] / 'research' / 'v2_external6_aria2_20261129' / 'annotation'
T.WIN = 'Aria annotation (second test)'

if __name__ == '__main__':
    T.main()
