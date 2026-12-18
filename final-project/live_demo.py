"""FireWatch live demo: live boxes + the 10-of-15-frames alarm on your SCREEN, a webcam, a video or a CCTV stream.

Install:
    pip install ultralytics opencv-python mss

Usage:
    python live_demo.py --source screen                          # whole main screen
    python live_demo.py --source screen --region 0,0,960,540     # part of the screen: left,top,width,height
    python live_demo.py --source screen --monitor 2              # second monitor
    python live_demo.py --window "YouTube"                       # only one window, found by part of its title
    python live_demo.py --list-windows                           # show the titles of open windows
    python live_demo.py                                          # laptop webcam
    python live_demo.py --source video.mp4                       # a video file
    python live_demo.py --source rtsp://...                      # a CCTV / IP camera stream

Close the window with its X button, Q, Esc, or Ctrl+C in the terminal. Alarm snapshots are saved in the "alarms" folder.
"""
import argparse
import signal
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="best.pt", help="path to the trained model")
parser.add_argument("--source", default="0", help="'screen', 0 = webcam, or a video file / stream URL")
parser.add_argument("--monitor", type=int, default=1, help="screen capture: which monitor (1 = main)")
parser.add_argument("--region", default=None, help="screen capture: left,top,width,height in pixels")
parser.add_argument("--window", default=None, help="capture only the window whose title contains this text (Windows only)")
parser.add_argument("--list-windows", action="store_true", help="print the titles of open windows and exit")
parser.add_argument("--conf", type=float, default=0.5, help="minimum confidence for a detection")
parser.add_argument("--n", type=int, default=15, help="window size in frames")
parser.add_argument("--k", type=int, default=10, help="frames with fire/smoke needed to alarm")
args = parser.parse_args()


# ---------- window lookup (Windows only, no extra installs) ----------
def _win32():
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    try:  # report real pixel sizes when Windows display scaling is above 100%
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        user32.SetProcessDPIAware()
    return ctypes, wintypes, user32


def list_windows():
    ctypes, wintypes, user32 = _win32()
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if buf.value.strip() and buf.value != "FireWatch":
                    found.append((hwnd, buf.value))
        return True

    user32.EnumWindows(cb, 0)
    return found


def window_rect(hwnd):
    """Visible area of a window as an mss region, or None if it is minimized or closed."""
    ctypes, wintypes, user32 = _win32()
    if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return None
    rect = wintypes.RECT()
    try:  # DWM bounds exclude the invisible resize border around Windows 10/11 windows
        ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 9, ctypes.byref(rect), ctypes.sizeof(rect))
    except Exception:
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w < 50 or h < 50:
        return None
    return {"left": rect.left, "top": rect.top, "width": w, "height": h}


if args.list_windows:
    for _, title in list_windows():
        print(title)
    raise SystemExit

model = YOLO(args.model)

# ---------- frame source ----------
if args.window:
    import mss

    matches = [(h, t) for h, t in list_windows() if args.window.lower() in t.lower()]
    if not matches:
        raise SystemExit(f'No open window has "{args.window}" in its title. Run with --list-windows to see them.')
    hwnd, title = matches[0]
    print("Capturing window:", title)
    if len(matches) > 1:
        print(f"({len(matches) - 1} other window(s) also matched; use more of the title to pick a different one)")
    print("Tip: keep the FireWatch window from covering it; whatever is on top of it gets captured.")
    sct = mss.mss()
    last_frame = None

    def read_frame():
        global last_frame
        area = window_rect(hwnd)
        if area is None:  # minimized: keep showing the last frame instead of quitting
            if last_frame is None:
                time.sleep(0.2)
                return True, np.zeros((360, 640, 3), np.uint8)
            return True, last_frame
        last_frame = cv2.cvtColor(np.array(sct.grab(area)), cv2.COLOR_BGRA2BGR)
        return True, last_frame

    def release():
        sct.close()

elif args.source.lower() == "screen":
    import mss

    sct = mss.mss()
    if args.region:
        left, top, width, height = (int(v) for v in args.region.split(","))
        area = {"left": left, "top": top, "width": width, "height": height}
    else:
        area = sct.monitors[args.monitor]

    def read_frame():
        shot = np.array(sct.grab(area))          # BGRA
        return True, cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)

    def release():
        sct.close()

    print("Capturing screen area:", area)
    print("Tip: keep the FireWatch window outside the captured area, or it will detect itself.")
else:
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")
    read_frame = cap.read
    release = cap.release

# ---------- main loop ----------
Path("alarms").mkdir(exist_ok=True)
window = deque(maxlen=args.n)
last_snapshot = 0.0
t_prev = time.time()

cv2.namedWindow("FireWatch", cv2.WINDOW_NORMAL)
cv2.resizeWindow("FireWatch", 640, 400)

stop = False
def _on_ctrl_c(*_):
    global stop
    stop = True
signal.signal(signal.SIGINT, _on_ctrl_c)  # Ctrl+C in the terminal also closes cleanly

while not stop:
    ok, frame = read_frame()
    if not ok:
        break

    result = model.predict(frame, conf=args.conf, imgsz=640, verbose=False)[0]
    hit = len(result.boxes) > 0
    window.append(hit)
    alarm = len(window) == args.n and sum(window) >= args.k

    vis = result.plot()  # frame with live bounding boxes, labels and confidence

    if alarm:
        status, color = "ALARM: FIRE/SMOKE", (0, 0, 255)
        if time.time() - last_snapshot > 60:  # one snapshot per minute at most
            name = time.strftime("alarms/alarm_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(name, vis)
            print("ALARM - snapshot saved:", name)
            last_snapshot = time.time()
    elif hit:
        status, color = "Warning", (0, 200, 255)
    else:
        status, color = "Normal", (0, 170, 0)

    now = time.time()
    fps = 1.0 / max(now - t_prev, 1e-6)
    t_prev = now

    scale = max(vis.shape[1] / 960, 1.0)  # keep text readable on large screens
    cv2.rectangle(vis, (0, 0), (int(360 * scale), int(48 * scale)), color, -1)
    cv2.putText(vis, status, (10, int(32 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255), 2)
    cv2.putText(vis, f"{fps:.0f} FPS", (vis.shape[1] - int(130 * scale), int(32 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255), 2)

    cv2.imshow("FireWatch", vis)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), ord("Q"), 27):  # Q or Esc
        break
    # the window's X button was clicked
    if cv2.getWindowProperty("FireWatch", cv2.WND_PROP_VISIBLE) < 1:
        break

release()
cv2.destroyAllWindows()
print("FireWatch closed.")
