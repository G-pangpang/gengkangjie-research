# COPY of 方向A_瞳孔尺度偏差/code/apure_annotate.py (2026-11-29) for the second annotator: identical tool, reads the frozen APURE frames from the archive,
# writes records to research/second_annotator_20261129/apure/annotations/. The archive is not modified.
"""Blind pupil annotation tool for the APURE external set (OpenCV window; shows the original frame only, never predictions).

Adapted 2026-11-11 from 双目近红外/experiments/v2_geometry_consistency/pupilext_annotate.py (tool v4). Annotation rules,
key bindings, ellipse fit and coordinate convention are unchanged; only the image source (pre-extracted APURE frames,
400x400), the display size (800x800 overview) and the file locations differ. Self-contained (no project imports).

Run with the binocular-line venv that has OpenCV GUI support (all paths are fixed below):
  <workstation>\\双目近红外\\envs\\pypupilext_py39\\Scripts\\python.exe -I <workstation>\\方向A_瞳孔尺度偏差\\code\\apure_annotate.py --annotator A --pass 1
Resumable: every confirmed image is appended to research/apure_protocol/annotations/<annotator>_pass<k>.jsonl.
Instructions: research/apure_protocol/ANNOTATION_GUIDE.md

Coordinates are exact for any zoom: display u = (x - x0 + 0.5) * f - 0.5 (native pixel-centre convention).
"""
import sys, json, time, argparse, hashlib, datetime
from pathlib import Path
import numpy as np, cv2

TOOL_VERSION = 'apure-1 (from pupilext tool v4)'
HERE = Path(__file__).resolve().parent
PROT = HERE.parents[2] / '方向A_瞳孔尺度偏差' / 'research' / 'apure_protocol'   # frames and annotation set are READ from the archive
OUT_B = HERE.parents[1] / 'research' / 'second_annotator_20261129' / 'apure'   # second-annotator records are written here, never into the archive
WIN = 'APURE annotation'
DISP = (800, 800)
F_NARROW, F_WIDE, F_MIN, F_MAX, STEP = 3.2, 1.6, 0.5, 16.0, 1.25
MIN_POINTS = 6
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Source:
    def __init__(self, aset):
        self.dir = PROT / 'frames'; self.sha = {it['item']: it['png_sha256'] for it in aset['items']}

    def image(self, k):
        p = self.dir / f'{k:04d}.png'; b = p.read_bytes()
        assert hashlib.sha256(b).hexdigest() == self.sha[k], f'frame file changed: {p}'
        return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)


def enhance(img, on):
    return cv2.createCLAHE(3.0, (8, 8)).apply(img) if on else img


def view_at(c, f):
    return (c[0] - DISP[0] / (2 * f) + .5, c[1] - DISP[1] / (2 * f) + .5, f)


def view_centre(vw):
    return to_native(DISP[0] / 2 - .5, DISP[1] / 2 - .5, vw)


def to_native(u, v, vw):
    x0, y0, f = vw; return x0 + (u + .5) / f - .5, y0 + (v + .5) / f - .5


def to_disp(x, y, vw):
    x0, y0, f = vw; return (x - x0 + .5) * f - .5, (y - y0 + .5) * f - .5


def zoom_about(vw, u, v, factor):
    x, y = to_native(u, v, vw); f2 = float(np.clip(vw[2] * factor, F_MIN, F_MAX))
    return (x - (u + .5) / f2 + .5, y - (v + .5) / f2 + .5, f2)


def disable_ime(title):
    """Chinese IMEs swallow letter keys (OpenCV then sees VK_PROCESSKEY=229). Detach the IME from the window (Windows only, best effort)."""
    try:
        import ctypes
        u32, imm = ctypes.windll.user32, ctypes.windll.imm32
        hwnd = u32.FindWindowW(None, title)
        if hwnd: imm.ImmAssociateContextEx(hwnd, None, 0x0001)
        return bool(hwnd)
    except Exception:
        return False


CLOSE_DETECT = {'on': False}


def window_closed():
    if not CLOSE_DETECT['on']: return False
    try: return cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error: return True


IME_MSG = 'IME is catching keys: switch input method to ENGLISH (Shift or Ctrl+Space)'


def fit(points):
    (cx, cy), (a, b), ang = cv2.fitEllipse(np.array(points, np.float32).reshape(-1, 1, 2))
    return [float(cx), float(cy), float(a), float(b), float(ang)]


def render_overview(base, k, n):
    v = cv2.cvtColor(cv2.resize(base, DISP, interpolation=cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)
    cv2.putText(v, f'{k + 1}/{n}  click or wheel on pupil | N none | U unusable | B contrast | Q save+quit', (10, 24), FONT, .5, (0, 255, 255), 2)
    return v


def render_zoom(base, vw, pts, ell, occl, nearest, msg=''):
    x0, y0, f = vw
    M = np.float32([[f, 0, (-x0 + .5) * f - .5], [0, f, (-y0 + .5) * f - .5]])
    v = cv2.warpAffine(base, M, DISP, flags=cv2.INTER_NEAREST if nearest else cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    v = cv2.cvtColor(v, cv2.COLOR_GRAY2BGR); S = 16
    if ell is not None:
        cu, cq = to_disp(ell[0], ell[1], vw)
        cv2.ellipse(v, (int(round(cu * S)), int(round(cq * S))), (int(round(ell[2] * f * S / 2)), int(round(ell[3] * f * S / 2))), ell[4], 0, 360, (0, 255, 0), 1, cv2.LINE_AA, 4)
        cv2.drawMarker(v, (int(round(cu)), int(round(cq))), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)
    for p in pts:
        u, q = to_disp(*p, vw); cv2.drawMarker(v, (int(round(u)), int(round(q))), (0, 0, 255), cv2.MARKER_CROSS, 11, 1)
    head = f'zoom {f:.1f}x  points {len(pts)}  occluded={"YES" if occl else "no"}  pixels={"on" if nearest else "off"}'
    cv2.putText(v, head, (10, 24), FONT, .5, (0, 255, 255), 2)
    hint = msg or ('Enter accept | R redo | wheel/right-drag to inspect' if ell is not None else
                   'wheel zoom | right-drag pan | click boundary | Z undo | O occl | P pixels | Enter fit | R reset | N none | U unsure | Esc back')
    cv2.putText(v, hint, (10, DISP[1] - 14), FONT, .42, (0, 255, 255), 1)
    return v


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--annotator', required=True); ap.add_argument('--pass', dest='pss', type=int, choices=[1, 2], default=1)
    ap.add_argument('--render-test', help='write overview/zoom renders of a synthetic grey image to this folder and exit (no window, no data frame shown)'); a = ap.parse_args()
    if a.render_test:
        img = np.full((400, 400), 128, np.uint8); out = Path(a.render_test); out.mkdir(parents=True, exist_ok=True)
        pts = [(200 + 30 * np.cos(t), 210 + 24 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 7)[:-1]]
        cv2.imwrite(str(out / 'overview.png'), render_overview(img, 0, 360))
        for f in (F_NARROW, 12.0):
            vw = view_at((200, 210), f); cv2.imwrite(str(out / f'zoom_{f:g}.png'), render_zoom(enhance(img, True), vw, pts, fit(pts), True, f > 8))
        vw = zoom_about(view_at((200, 210), 3.2), 600, 200, STEP ** 3); u, v = to_disp(*pts[0], vw); back = to_native(u, v, vw)
        print('round-trip error', np.hypot(back[0] - pts[0][0], back[1] - pts[0][1]), 'anchor kept', np.allclose(to_native(600, 200, vw), to_native(600, 200, view_at((200, 210), 3.2))), 'fit', fit(pts)); return
    aset = json.loads((PROT / 'annotation_set.json').read_text(encoding='utf8')); items = {it['item']: it for it in aset['items']}
    order = aset['pass1_order'] if a.pss == 1 else aset['pass2_order']
    assert a.annotator != 'A', 'this copy is for the second annotator only'
    dest = OUT_B / 'annotations' / f'{a.annotator}_pass{a.pss}.jsonl'; dest.parent.mkdir(parents=True, exist_ok=True)
    src = Source(aset); tool_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    done = {json.loads(l)['item'] for l in dest.read_text(encoding='utf8').splitlines() if l.strip()} if dest.exists() else set()
    todo = [k for k in order if k not in done]
    print(f'{len(done)} done, {len(todo)} to go -> {dest}')
    print('Tip: keep the keyboard in ENGLISH input mode; every confirmed image is saved immediately (Q, the window X button or Ctrl+C here all stop safely).')
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE); cv2.imshow(WIN, np.zeros((DISP[1], DISP[0]), np.uint8)); cv2.waitKey(1)
    print('IME detached from the annotation window:', disable_ime(WIN))
    try: CLOSE_DETECT['on'] = cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error: CLOSE_DETECT['on'] = False
    ev = []; mouse = {'pos': (DISP[0] // 2, DISP[1] // 2)}

    def on_mouse(e, x, y, flags, param):
        if e == cv2.EVENT_MOUSEMOVE:
            mouse['pos'] = (x, y)
            if flags & (cv2.EVENT_FLAG_RBUTTON | cv2.EVENT_FLAG_MBUTTON): ev.append(('drag', x, y))
        elif e == cv2.EVENT_LBUTTONDOWN: mouse['pos'] = (x, y); ev.append(('click', x, y))
        elif e in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN): mouse['pos'] = (x, y); ev.append(('pan_start', x, y))
        elif e in (cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP): ev.append(('pan_end', x, y))
        elif e == cv2.EVENT_MOUSEWHEEL:
            d = (flags >> 16) & 0xFFFF; d = d - 65536 if d >= 32768 else d
            u, v = mouse['pos']
            ev.append(('wheel', u, v, 1 if d > 0 else -1))
    cv2.setMouseCallback(WIN, on_mouse)
    with dest.open('a', encoding='utf8') as fh:
        for n_done, k in enumerate(todo):
            it = items[k]; img = src.image(k); H, W = img.shape; t0 = time.time(); boost = False; rec = None
            base = enhance(img, boost); pos = len(done) + n_done; view = render_overview(base, pos, len(order)); ev.clear(); max_zoom = 0.
            while rec is None:
                cv2.imshow(WIN, view)
                key = cv2.waitKey(20) & 0xFF
                if window_closed(): print('window closed; saved'); return
                if key == 229: view = render_overview(base, pos, len(order)); cv2.putText(view, IME_MSG, (10, DISP[1] - 14), FONT, .5, (0, 0, 255), 2); continue
                entry = None
                while ev:
                    e = ev.pop(0)
                    if e[0] == 'click' or (e[0] == 'wheel' and e[3] > 0): entry = ((e[1] + .5) * W / DISP[0] - .5, (e[2] + .5) * H / DISP[1] - .5)
                if entry is not None:
                    vw = view_at(entry, F_NARROW); pts = []; ell = None; occl = False; nearest = False; msg = ''; dirty = True; pan = None
                    while True:
                        if dirty: zview = render_zoom(base, vw, pts, ell, occl, nearest, msg); dirty = False; max_zoom = max(max_zoom, vw[2])
                        cv2.imshow(WIN, zview)
                        key = cv2.waitKey(15) & 0xFF
                        if window_closed(): print('window closed; saved (current image not confirmed)'); return
                        if key == 229: msg = IME_MSG; dirty = True; continue
                        while ev:
                            e = ev.pop(0); dirty = True
                            if e[0] == 'click':
                                if ell is None: pts.append(to_native(e[1], e[2], vw)); msg = ''
                            elif e[0] == 'wheel': vw = zoom_about(vw, e[1], e[2], STEP if e[3] > 0 else 1 / STEP)
                            elif e[0] == 'pan_start': pan = (e[1], e[2], vw)
                            elif e[0] == 'drag' and pan is not None:
                                u0, v0, w0 = pan; vw = (w0[0] - (e[1] - u0) / w0[2], w0[1] - (e[2] - v0) / w0[2], w0[2])
                            elif e[0] == 'pan_end': pan = None
                        if key == 255: continue
                        ch = chr(key).lower() if key < 128 else ''; dirty = True; msg = ''
                        if key == 27: break
                        if ch in ('n', 'u'): rec = dict(state='none' if ch == 'n' else 'unusable'); break
                        if ch == 'q': cv2.destroyAllWindows(); print('saved; quit (current image not confirmed)'); return
                        if ch == 'z' and pts and ell is None: pts.pop()
                        elif ch == 'w': vw = view_at(view_centre(vw), F_WIDE if vw[2] > (F_WIDE + F_NARROW) / 2 else F_NARROW)
                        elif ch in ('=', '+'): vw = zoom_about(vw, DISP[0] / 2 - .5, DISP[1] / 2 - .5, STEP)
                        elif ch == '-': vw = zoom_about(vw, DISP[0] / 2 - .5, DISP[1] / 2 - .5, 1 / STEP)
                        elif ch == 'o': occl = not occl
                        elif ch == 'p': nearest = not nearest
                        elif ch == 'b': boost = not boost; base = enhance(img, boost)
                        elif ch == 'r': pts = []; ell = None
                        elif key == 13:
                            if ell is None:
                                if len(pts) < MIN_POINTS: msg = f'need >= {MIN_POINTS} points'
                                else: ell = fit(pts)
                            else:
                                rec = dict(state='visible', points=[list(map(float, p)) for p in pts], ellipse=ell, occluded=occl); break
                    view = render_overview(base, pos, len(order)); ev.clear()
                elif key != 255:
                    ch = chr(key).lower() if key < 128 else ''
                    if ch == 'n': rec = dict(state='none')
                    elif ch == 'u': rec = dict(state='unusable')
                    elif ch == 'b': boost = not boost; base = enhance(img, boost); view = render_overview(base, pos, len(order))
                    elif ch == 'q': cv2.destroyAllWindows(); print('saved; quit'); return
            rec.update(item=k, video=it['video'], frame=it['frame'], annotator=a.annotator, pass_=a.pss, seconds=round(time.time() - t0, 2),
                       max_zoom=round(max_zoom, 2), utc=datetime.datetime.utcnow().isoformat(timespec='seconds'), tool_version=TOOL_VERSION, tool_sha256=tool_sha,
                       convention='native pixel-centre coordinates; ellipse = cv2.fitEllipse (cx, cy, w, h, angle)')
            fh.write(json.dumps(rec, ensure_ascii=False) + '\n'); fh.flush()
    cv2.destroyAllWindows(); print('pass complete')


if __name__ == '__main__':
    main()
