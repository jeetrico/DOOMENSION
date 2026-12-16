# ============================================================
# DOOMENSION | Application, interface and live rendering
# Developed by JEET BANERJEE (project modifications)
# Upstream copyright and permission notice: see LICENSE.
# ============================================================

"""
DOOMENSION: hand-gesture effects for your webcam or a video you already shot.

  open palm        glowing circles bloom on the hand
  "L" with both    a panel opens between your thumbs and index fingers
  (thumb + index out, other fingers curled)

Live from the webcam (q to quit, d to show/hide the debug dots):
    python3 hand_fx/hand_fx.py --live
    python3 hand_fx/hand_fx.py --live --panel assets/my_clip.mp4

On a video file (keeps the audio if ffmpeg is installed):
    python3 hand_fx/hand_fx.py my_video.mp4 result.mp4 --panel assets/my_art.png

Run it with --help to see every option.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import threading

import cv2
import numpy as np

from effects import (DEFAULT_COLOR, FingerPanel, PalmCircles, PanelArt, hex_to_bgr)
from gestures import INDEX_TIP, THUMB_TIP, is_l_pose, is_open_palm, pose_name, hand_size, dist
from smoothing import Ease
from tracker import MODEL_PATH, HandTracker
from powers import DoomPowers

# if you don't pass --panel, this clip is used (when it exists)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS_DIR = os.path.join(REPO_ROOT, "assets")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}

def discover_videos(folder):
    """Find supported videos in deterministic alphabetical order."""
    if not os.path.isdir(folder):
        return []
    return sorted((entry.path for entry in os.scandir(folder)
                   if entry.is_file() and os.path.splitext(entry.name)[1].lower() in VIDEO_EXTENSIONS),
                  key=lambda path: (os.path.basename(path).casefold(), path))


class Scene:
    """Holds the tracker and both effects, and turns one camera frame into one finished frame."""

    def __init__(self, width, height, a):
        self.a = a
        self.debug = a.debug
        self.poses = "NO HANDS"
        self.powers = DoomPowers()
        color = a.color
        self.tracker = HandTracker(width, height, a.model, a.smooth)
        self.circles = PalmCircles(color)
        panel = a.panel
        if panel is None and not a.live:
            videos = discover_videos(ASSETS_DIR)
            panel = videos[0] if videos else None
        self.art = PlaylistArt(panel) if a.live and not a.panel else PanelArt(panel, loop=a.panel_loop)
        if a.live:
            self.art.enable_async()
        self.panel = FingerPanel(self.art, a.panel_style, color)

        self.circle_amount = {"L": Ease(0.07, 0.18), "R": Ease(0.07, 0.18)}
        self.panel_amount = Ease(0.10, 0.12)
        self.panel_hold = 0.0
        self.portal_active = False
        self.portal_hands = None
        self.portal_candidate = 0.0
        self.panel_opened_at = 0.0
        self.t_prev = None

        self.force = None
        if a.force_panel:
            start, end = a.force_panel.split(":")
            self.force = (float(start), float(end))

    def process(self, frame, t):
        """Draws onto `frame` (BGR uint8) in place and returns it. `t` is seconds."""
        dt = 1 / 60 if self.t_prev is None else max(t - self.t_prev, 1e-3)
        self.t_prev = t
        a = self.a

        hands = self.tracker.update(frame, t)
        self.poses = "  |  ".join(f"{side}: {pose_name(lm)}" for side, lm in hands.items() if lm is not None) or "NO HANDS"
        both = hands["L"] is not None and hands["R"] is not None

        # Gesture opens the portal; motion is independent of gesture confidence.
        forced = self.force is not None and self.force[0] <= t <= self.force[1]
        def relaxed_l(lm):
            size = max(hand_size(lm), dist(lm[5], lm[17]))
            return (dist(lm[4], lm[8]) > .40 * size and
                    dist(lm[8], lm[5]) > .75 * dist(lm[6], lm[5]) and
                    sum(dist(lm[i], lm[0]) < 1.22 * dist(lm[j], lm[0])
                        for i,j in ((12,10),(16,14),(20,18))) >= 2)
        valid = both and all(relaxed_l(hands[k]) for k in "LR")
        allowed = a.mode in ("both", "panel")
        if allowed and both and (valid or forced):
            if not self.portal_active:
                self.art.restart()
                self.panel_opened_at = t
                self.portal_hands = None
                self.panel.reset_geometry()
            self.portal_active = True
            self.panel_hold = .45
        elif self.portal_active:
            # Keep following visible hands even when their pose changes during a twist.
            self.panel_hold = max(0., self.panel_hold - dt)
            if both and all(dist(hands[k][4], hands[k][8]) > .28 * hand_size(hands[k])
                            for k in "LR") and not any(is_open_palm(hands[k]) for k in "LR"):
                self.panel_hold = .45
        want_panel = allowed and self.portal_active and self.panel_hold > 0
        self.portal_active = want_panel
        if want_panel:
            if self.portal_hands is None and both:
                self.portal_hands = {k: hands[k].copy() for k in "LR"}
            elif self.portal_hands is not None:
                for k in "LR":
                    if hands[k] is not None:
                        self.portal_hands[k] = hands[k].copy()
        opening = self.panel_amount.step(float(want_panel), dt)
        if opening > .01 and self.portal_hands is not None:
            self.panel.draw(frame, self.portal_hands, opening, t - self.panel_opened_at)
        elif not want_panel:
            self.portal_hands = None
        if want_panel:
            self.poses = "FLEX PORTAL | LIVE TRACKING"

        # --- circles on open palms (not while the panel is up) ---
        for side in "LR":
            lm = hands[side]
            wants = (lm is not None and is_open_palm(lm) and a.mode in ("both", "circles")
                     and not want_panel)
            amount = self.circle_amount[side].step(1.0 if wants else 0.0, dt)
            if lm is not None:
                self.circles.draw(frame, lm, amount, t, a.glow)

        self.powers.draw(frame, hands, t, self.panel.color, blocked=want_panel or a.mode == "panel")
        if self.powers.status:
            self.poses = self.powers.status
        if self.debug:
            self._draw_debug(frame, hands)
        return frame

    @staticmethod
    def _draw_debug(frame, hands):
        for side in "LR":
            lm = hands[side]
            if lm is None:
                continue
            cv2.circle(frame, (int(lm[THUMB_TIP][0]), int(lm[THUMB_TIP][1])), 9, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (int(lm[INDEX_TIP][0]), int(lm[INDEX_TIP][1])), 9, (255, 0, 0), -1, cv2.LINE_AA)
            cv2.putText(frame, f"{side}: {pose_name(lm)}", (int(lm[0][0]), int(lm[0][1]) + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


# Camera, interface and application entry points


def open_camera(index, width, height):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY   # DirectShow opens faster on Windows
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index}. Try --list-cameras, then --camera N.\n"
                 "On a Mac, also check System Settings > Privacy & Security > Camera for your terminal app.")
    if os.name == "nt":
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 60)
    return cap


def list_cameras(max_index=5):
    found = False
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok:
                print(f"camera {i}: {frame.shape[1]}x{frame.shape[0]}")
                found = True
        cap.release()
    if not found:
        print("No cameras found.")


def draw_hud(frame, scene, fps):
    h, w = frame.shape[:2]
    scale = w / 1280.0
    top = min(h//4, round(78 * scale))
    bottom = min(h//3, round(106 * scale))
    y0 = h-bottom
    accent = tuple(int(v) for v in scene.panel.color)
    white = (245, 245, 245)
    muted = (190, 200, 205)
    frame[:top] = cv2.convertScaleAbs(frame[:top], alpha=0.20)
    frame[y0:] = cv2.convertScaleAbs(frame[y0:], alpha=0.16)
    def text(value, x, y, size, color=white, thickness=1, max_width=None):
        font = cv2.FONT_HERSHEY_DUPLEX
        fs = size*scale
        thick = max(1, round(thickness*scale))
        if max_width is not None:
            tw = cv2.getTextSize(value, font, fs, thick)[0][0]
            if tw > max_width: fs *= max_width / tw
        cv2.putText(frame, value, (round(x*scale), round(y)), font, fs, color, thick, cv2.LINE_AA)
    text("DOOMENSION", 22, 31*scale, 0.92, accent, 2)
    text("Developed by JEET BANERJEE", 22, 58*scale, 0.60, white, 1)
    text(f"LIVE  |  {fps:.0f} FPS", 1010, 31*scale, 0.65, white, 1, 250*scale)
    cv2.line(frame, (0,top-1), (w-1,top-1), accent, max(1,round(scale)))
    cv2.line(frame, (0,y0), (w-1,y0), accent, max(1,round(scale)))
    art = scene.art
    volume = "MUTED" if getattr(art, "muted", False) else f"VOL {round(getattr(art, 'level', 0.8)*100)}%"
    count = len(art.clips) if hasattr(art, "clips") else 1
    clip = f"VIDEO {getattr(art, 'index', 0)+1}/{count}" if count else "NO VIDEOS"
    text(str(scene.poses), 22, y0+23*scale, 0.54, white, 1, 800*scale)
    text(clip + "  |  " + volume, 920, y0+23*scale, 0.54, white, 1, 340*scale)
    cv2.line(frame, (round(22*scale),round(y0+34*scale)), (w-round(22*scale),round(y0+34*scale)), (80,85,90), 1)
    rows = [[("F", "Fullscreen"), ("V", "Aspect ratio"), ("H", "HUD"), ("C", "Change colour"), ("M", "Mute / unmute")],
            [("+ / -", "Volume"), ("S", "Screenshot"), ("D", "Debug"), ("ESC", "Exit full / quit"), ("Q", "Quit")]]
    for ri, items in enumerate(rows):
        baseline = y0+(58+32*ri)*scale
        for ci, (key, label) in enumerate(items):
            x = 22+ci*250
            text(key, x, baseline, 0.55, accent, 2, 65*scale)
            text(label, x+72, baseline, 0.49, white, 1, 170*scale)


def center_window(title, width, height):
    cv2.resizeWindow(title, width, height)
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        user = ctypes.windll.user32
        rect = wintypes.RECT()
        if user.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0):
            cv2.moveWindow(title, max(rect.left, (rect.left + rect.right - width)//2),
                           max(rect.top, (rect.top + rect.bottom - height - 40)//2))


def run_live(a):
    cap = open_camera(a.camera, a.width, a.height)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W, H = a.render_width, a.render_height
    scene = Scene(W, H, a)
    print(f"Camera: {int(cap.get(3))}x{int(cap.get(4))} | Render: {W}x{H}")
    writer = None
    if a.record:
        writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))

    title = "DOOMENSION | JEET BANERJEE"
    hud = not a.hide_hud
    fullscreen = a.fullscreen
    stretch_view = a.stretch_view
    cv2.namedWindow(title, cv2.WINDOW_NORMAL | (cv2.WINDOW_FREERATIO if stretch_view else cv2.WINDOW_KEEPRATIO))
    center_window(title, a.view_width, a.view_height)
    if fullscreen:
        cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    fps = 0.0
    previous = time.perf_counter()
    palette = [(105,255,0), (255,190,0), (180,50,255), (0,180,255), (40,40,255), (255,100,30), (255,255,255), (200,70,180)]
    palette_index = palette.index(tuple(a.color)) if tuple(a.color) in palette else -1
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost the camera.")
            break
        if not a.no_mirror:
            frame = cv2.flip(frame, 1)
        # Preserve camera aspect ratio; render effects on the actual output canvas.
        ih, iw = frame.shape[:2]
        ratio = min(W / iw, H / ih)
        nw, nh = max(1, round(iw * ratio)), max(1, round(ih * ratio))
        if (iw, ih) != (W, H):
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR if ratio > 1 else cv2.INTER_AREA)
            frame = np.zeros((H, W, 3), np.uint8)
            x, y = (W-nw)//2, (H-nh)//2
            frame[y:y+nh, x:x+nw] = resized
        frame = scene.process(frame, time.time() - start)
        now = time.perf_counter()
        instant = 1 / max(now - previous, 0.001)
        fps = instant if fps == 0 else fps * 0.9 + instant * 0.1
        previous = now
        if hud:
            draw_hud(frame, scene, fps)
        if writer:
            writer.write(frame)
        cv2.imshow(title, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == 27 and not fullscreen:
            break
        if key == ord("f") or (key == 27 and fullscreen):
            fullscreen = not fullscreen
            cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if not fullscreen:
                center_window(title, a.view_width, a.view_height)
        if key == ord("v"):
            stretch_view = not stretch_view
            cv2.setWindowProperty(title, cv2.WND_PROP_ASPECT_RATIO,
                                  cv2.WINDOW_FREERATIO if stretch_view else cv2.WINDOW_KEEPRATIO)
        if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("m") and hasattr(scene.art, "mute"):
            scene.art.mute()
        if key in (ord("+"), ord("="), ord("-")) and hasattr(scene.art, "volume"):
            scene.art.volume(0.1 if key != ord("-") else -0.1)
        if key == ord("d"):
            scene.debug = not scene.debug
        if key == ord("h"):
            hud = not hud
        if key == ord("c"):
            palette_index = (palette_index + 1) % len(palette)
            color = palette[palette_index]
            scene.circles = PalmCircles(color)
            scene.panel.color = color
        if key == ord("s"):
            folder = os.path.join(REPO_ROOT, "screenshots")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"doomension_{time.time_ns()}.png")
            print("Screenshot:", path if cv2.imwrite(path, frame) else "save failed")

    scene.art.close()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


def run_video(a):
    cap = cv2.VideoCapture(a.input)
    if not cap.isOpened():
        sys.exit(f"Could not open {a.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scene = Scene(W, H, a)

    silent = a.output + ".silent.mp4"
    writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    i, began = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        if t < a.start or (a.end and t > a.end):
            continue
        writer.write(scene.process(frame, t))
        if i % 60 == 0:
            print(f"\r{i}/{total} frames ({i / (time.time() - began):.1f} fps)", end="", flush=True)
    writer.release()
    print()

    if not shutil.which("ffmpeg"):
        os.replace(silent, a.output)
        print(f"Saved {a.output} (no ffmpeg found, so it is not H.264 and has no audio).")
        return
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", silent]
    trimmed = a.start or a.end
    if not trimmed:
        cmd += ["-i", a.input, "-map", "1:a?", "-c:a", "copy"]    # bring the original audio along
    cmd += ["-map", "0:v", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-shortest", a.output]
    subprocess.run(cmd, check=True)
    os.remove(silent)
    print(f"Saved {a.output}")


def colour(text):
    try:
        return hex_to_bgr(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def parse_args():
    p = argparse.ArgumentParser(
        description="DOOMENSION | Developed by JEET BANERJEE | Real-time hand-gesture effects.",
        epilog="Live:  python3 hand_fx/hand_fx.py --live\n"
               "Video: python3 hand_fx/hand_fx.py in.mp4 out.mp4 --panel art.png",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", help="video to process (skip this for --live)")
    p.add_argument("output", nargs="?", help="where to save the result")

    g = p.add_argument_group("what to show")
    g.add_argument("--panel", metavar="FILE", help="image or video to show in the panel (default: automatic assets playlist in live mode)")
    g.add_argument("--panel-style", choices=["window", "stretch"], default="stretch",
                   help="window: art stays fixed and your fingers reveal it. stretch: art is squeezed into the shape")
    g.add_argument("--panel-loop", action="store_true", default=True,
                   help="repeat a panel video (default: play once from the start, then hold the last frame)")
    g.add_argument("--mode", choices=["both", "circles", "panel"], default="both")
    g.add_argument("--color", type=colour, default=DEFAULT_COLOR, metavar="HEX",
                   help="circle and edge colour, e.g. #ff3366 (default #aaff1e)")
    g.add_argument("--glow", type=float, default=1.0, help="circle brightness multiplier (default 1)")

    g = p.add_argument_group("live camera")
    g.add_argument("--live", action="store_true", help="use the webcam")
    g.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    g.add_argument("--list-cameras", action="store_true", help="show which camera numbers work, then exit")
    g.add_argument("--width", type=int, default=1280)
    g.add_argument("--height", type=int, default=720)
    g.add_argument("--render-width", type=int, choices=[1280,1920,2560,3840], default=1920)
    g.add_argument("--render-height", type=int, choices=[720,1080,1440,2160], default=1080)
    g.add_argument("--fullscreen", action="store_true", help="start in fullscreen")
    g.add_argument("--view-width", type=int, default=1440, help="initial window width, independent of camera resolution")
    g.add_argument("--view-height", type=int, default=810, help="initial window height")
    g.add_argument("--stretch-view", action="store_true", help="fill display without preserving aspect ratio")
    g.add_argument("--hide-hud", action="store_true", help="start with clean camera view")
    g.add_argument("--no-mirror", action="store_true", help="don't flip the picture like a mirror")
    g.add_argument("--record", metavar="FILE", help="save what you see (no audio)")

    g = p.add_argument_group("video files")
    g.add_argument("--start", type=float, default=0.0, help="start at this many seconds")
    g.add_argument("--end", type=float, default=0.0, help="stop at this many seconds")
    g.add_argument("--force-panel", metavar="T0:T1",
                   help="open the panel between these seconds whenever both hands are visible, e.g. 7.4:10.8")

    g = p.add_argument_group("tuning")
    g.add_argument("--smooth", type=float, default=12.0, help="lower = steadier but laggier tracking (default 2)")
    g.add_argument("--model", default=MODEL_PATH, help="path to hand_landmarker.task (downloaded for you if missing)")
    g.add_argument("--debug", action="store_true", help="show thumb (red) and index (blue) dots and each hand's pose")
    return p.parse_args()


def main():
    if os.name == "nt":
        import ctypes
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass
    a = parse_args()
    if a.list_cameras:
        list_cameras()
        return
    if a.live:
        run_live(a)
    elif a.input and a.output:
        run_video(a)
    else:
        print("Give it a video and an output file, or use --live. See --help.")
        sys.exit(1)


"""DOOMENSION integrated flexible ribbon engine.

Open:  L shape with both hands.
Move:  any shape you like. Twist a wrist and the video twists like a ribbon.
Close: both fists or both open palms (hold briefly), or take your hands away.
"""
import cv2
import numpy as np

import effects
import tracker
from gestures import dist, fingers_out, hand_size, is_open_palm, pose_name

STRIPS = 10


class SteadyTracker(tracker.HandTracker):
    """Keeps each hand's identity by movement, so crossing or stacking hands never swaps them."""

    def update(self, frame_bgr, t):
        self.W, self.H = frame_bgr.shape[1], frame_bgr.shape[0]
        self._last_ms = max(int(t * 1000), self._last_ms + 1)
        scale = min(1.0, 640 / self.W)
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame_bgr
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp = tracker.mp
        result = self.detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), self._last_ms)
        hands = [np.array([[p.x * self.W, p.y * self.H] for p in h], np.float32)
                 for h in result.hand_landmarks]
        found = {"L": None, "R": None}
        recent = {s: self.last[s][0] for s in "LR"
                  if self.last[s] is not None and self.missed[s] < 15}
        if len(hands) == 2:
            hands.sort(key=lambda h: h[0, 0])
            a, b = hands
            cost = lambda x, y: sum(dist(recent[s], h[0]) + 0.35 * dist(self.last[s][9], h[9]) for s, h in (("L", x), ("R", y)) if s in recent)
            if cost(b, a) < cost(a, b):
                a, b = b, a
            found["L"], found["R"] = a, b
        elif len(hands) == 1:
            h = hands[0]
            slot = (min(recent, key=lambda s: dist(recent[s], h[0])) if recent
                    else "L" if h[0, 0] < self.W / 2 else "R")
            found[slot] = h
        for s in "LR":
            if found[s] is not None:
                self.last[s] = found[s].copy()
                self.missed[s] = 0
            else:
                self.missed[s] += 1
                if self.missed[s] > 10:
                    self.filters[s].reset()
        return {s: (self.last[s] if self.missed[s] == 0 else None) for s in "LR"}


class SmoothArt(effects.PanelArt):
    """Decode independently of live rendering; offline processing stays deterministic."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.worker = None
        self.cv = threading.Condition()
        self.stop = False
        self.request = None
        self.generation = 0
        self.first = None
        self.published = None
        if self.cap is not None:
            ok, frame = self.cap.read()
            if ok:
                self.first = self.last = frame
                self.idx = 0

    def enable_async(self):
        if self.cap is not None:
            self.worker = threading.Thread(target=self._work, daemon=True)
            self.worker.start()

    def restart(self):
        if self.worker is None:
            super().restart()
        else:
            with self.cv:
                self.generation += 1
                self.request = None
                self.published = self.first
                self.cv.notify()

    def _decode(self, target):
        if target < self.idx:
            super().restart()
        while self.idx < target:
            if self.idx < target - 1:
                if not self.cap.grab():
                    break
                self.idx += 1
            else:
                ok, frame = self.cap.read()
                if not ok:
                    break
                self.idx += 1
                self.last = frame
        return self.last if self.last is not None else self.first

    def _work(self):
        previous = None
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.stop or (self.request is not None and self.request != previous))
                if self.stop:
                    return
                request = self.request
            generation, target = request
            if previous is None or generation != previous[0]:
                super().restart()
            frame = self._decode(target)
            with self.cv:
                if generation == self.generation:
                    self.published = frame
            previous = request

    def get(self, seconds):
        if self.img is not None:
            return self.img
        target = int(max(seconds, 0) * self.fps)
        target = target % self.n if self.loop else min(target, self.n - 1)
        if self.worker is None:
            frame = self._decode(target)
        else:
            with self.cv:
                self.request = (self.generation, target)
                self.cv.notify()
                frame = self.published if self.published is not None else self.first
        return frame if frame is not None else np.zeros((360, 640, 3), np.uint8)

    def close(self):
        if self.worker is not None:
            with self.cv:
                self.stop = True
                self.cv.notify_all()
            self.worker.join(timeout=2)
        if self.cap is not None and (self.worker is None or not self.worker.is_alive()):
            self.cap.release()



class PlaylistArt:
    """Live playlist: pre-extracted audio, independent clocked video decoder."""
    def __init__(self, path):
        import pygame
        import imageio_ffmpeg
        import hashlib
        self.pg = pygame
        pygame.mixer.init(frequency=44100, buffer=512)
        self.paths = discover_videos(ASSETS_DIR)
        self.clips = []
        cache = os.path.join(REPO_ROOT, 'assets', '.audio_cache')
        os.makedirs(cache, exist_ok=True)
        for p in self.paths:
            if not os.path.isfile(p):
                print("Skipping missing video:", p)
                continue
            c = cv2.VideoCapture(p)
            fps = c.get(cv2.CAP_PROP_FPS) or 30
            n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, first = c.read()
            c.release()
            if not ok or n <= 0:
                print("Skipping unreadable video:", p)
                continue
            key = hashlib.sha256((p+str(os.stat(p).st_mtime_ns)+str(os.path.getsize(p))).encode()).hexdigest()[:20]
            audio = os.path.join(cache, key+'.ogg')
            if not os.path.isfile(audio):
                print('Preparing audio:', os.path.basename(p), flush=True)
                r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-i', p, '-vn', '-ac', '2', '-ar', '44100', '-c:a', 'libvorbis', audio], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                if r.returncode:
                    if os.path.exists(audio): os.remove(audio)
                    print('No usable audio track:', p)
                    audio = None
            self.clips.append((p, fps, n, first, audio))
        self.lock = threading.Lock()
        self.active = False
        self.paused_at = None
        self.has_started = False
        self.done = False
        self.generation = 0
        self.index = 0
        self.frame = self.clips[0][3] if self.clips else effects.placeholder_art()
        if not self.clips:
            print("No playable videos in assets. Add videos and restart DOOMENSION.")
        self.level = 0.8
        self.muted = False
        self.worker = None

    def enable_async(self):
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    def _start(self, i):
        self.index = i
        self.generation += 1
        self.frame = self.clips[i][3]
        music = self.pg.mixer.music
        music.stop()
        audio = self.clips[i][4]
        if audio:
            music.load(audio)
            music.set_volume(0 if self.muted else self.level)
            music.play()
        self.started = time.perf_counter()

    def restart(self):
        with self.lock:
            if self.active or not self.clips:
                return
            if not self.has_started:
                self._start(0)
                self.has_started = True
            else:
                # Exclude time spent with the portal closed from the playback clock.
                self.started += time.perf_counter() - self.paused_at
                self.pg.mixer.music.unpause()
            self.paused_at = None
            self.active = True

    def pause(self):
        with self.lock:
            if self.active:
                self.paused_at = time.perf_counter()
                self.active = False
                self.pg.mixer.music.pause()

    def get(self, seconds):
        with self.lock:
            return self.frame

    def mute(self):
        self.muted = not self.muted
        self.pg.mixer.music.set_volume(0 if self.muted else self.level)

    def volume(self, delta):
        self.level = max(0, min(1, self.level + delta))
        self.pg.mixer.music.set_volume(0 if self.muted else self.level)

    def _work(self):
        cap = None
        gen = -1
        pos = -1
        try:
            while not self.done:
                with self.lock:
                    active = self.active
                    if active:
                        i = self.index
                        p, fps, n, first, audio = self.clips[i]
                        elapsed = time.perf_counter()-self.started
                        if elapsed >= n/fps:
                            self._start((i+1)%len(self.clips))
                            i = self.index
                            p, fps, n, first, audio = self.clips[i]
                            elapsed = 0
                        g = self.generation
                if not active:
                    time.sleep(.01)
                    continue
                if gen != g:
                    if cap is not None: cap.release()
                    cap = cv2.VideoCapture(p)
                    gen, pos = g, -1
                target = min(n-1, int(elapsed*fps))
                if target > pos:
                    while pos < target-1:
                        if not cap.grab(): break
                        pos += 1
                    ok, frame = cap.read()
                    if ok:
                        pos += 1
                        with self.lock:
                            if self.active and self.generation == gen:
                                self.frame = frame
                time.sleep(.002)
        finally:
            if cap is not None: cap.release()

    def close(self):
        self.pause()
        self.done = True
        if self.worker: self.worker.join(timeout=2)
        self.pg.mixer.quit()


class Ribbon(effects.FingerPanel):
    """A surface stretched between two thumb-index lines. It can fold and cross over itself."""

    def draw_ribbon(self, frame, hands, ends, opening, seconds):
        H, W = frame.shape[:2]
        # ends[side] = (top landmark, bottom landmark), fixed when the portal opened
        top = np.array([hands[s][ends[s][0]] for s in "LR"], np.float32)
        bot = np.array([hands[s][ends[s][1]] for s in "LR"], np.float32)
        mid = (top + bot) / 2
        grow = max(0.12, min(1.0, opening))
        top, bot = mid + (top - mid) * grow, mid + (bot - mid) * grow
        pts = np.vstack([top, bot])
        x0, y0 = np.maximum(pts.min(0).astype(int) - 24, 0)
        x1, y1 = np.minimum(pts.max(0).astype(int) + 24, [W, H])
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        rw, rh = int(x1 - x0), int(y1 - y0)
        off = np.array([x0, y0], np.float32)
        top, bot = top - off, bot - off
        art = self.art.get(seconds)
        if self.style == "window":
            art = self._fit_to_frame(art, W, H)
        ph, pw = art.shape[:2]

        label = np.zeros((rh, rw), np.uint8)
        coef = np.zeros((STRIPS * 2 + 1, 6), np.float32)
        shade = np.ones(STRIPS * 2 + 1, np.float32)
        n = 0
        for i in range(STRIPS):
            u0, u1 = i / STRIPS, (i + 1) / STRIPS
            t0, t1 = (top[0] + (top[1] - top[0]) * u for u in (u0, u1))
            b0, b1 = (bot[0] + (bot[1] - bot[0]) * u for u in (u0, u1))
            s0, s1 = u0 * (pw - 1), u1 * (pw - 1)
            for dst, src in (((t0, t1, b1), ((s0, 0), (s1, 0), (s1, ph - 1))),
                             ((t0, b1, b0), ((s0, 0), (s1, ph - 1), (s0, ph - 1)))):
                e1, e2 = dst[1] - dst[0], dst[2] - dst[0]
                area = e1[0] * e2[1] - e1[1] * e2[0]
                if abs(area) < 2:
                    continue
                n += 1
                A = np.column_stack([np.array(dst), np.ones(3)])
                # Correct reflected portal faces without changing the mirrored webcam.
                # Source coordinates remain readable even when hand identities cross.
                if area < 0:
                    src = [(pw - 1 - x, y) for x, y in src]
                coef[n] = cv2.getAffineTransform(np.asarray(dst, np.float32), np.asarray(src, np.float32)).ravel()
                shade[n] = 1.0     # retain video brightness on reverse
                cv2.fillConvexPoly(label, np.round(np.array(dst)).astype(np.int32), n)

        if self.style == "window":
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            pic = np.ascontiguousarray(art[y0:y1, x0:x1])
        else:
            yy = np.arange(rh, dtype=np.float32)[:, None]
            xx = np.arange(rw, dtype=np.float32)[None, :]
            mx = coef[:, 0][label] * xx + coef[:, 1][label] * yy + coef[:, 2][label]
            my = coef[:, 3][label] * xx + coef[:, 4][label] * yy + coef[:, 5][label]
            pic = cv2.remap(art, mx, my,
                            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.GaussianBlur((label > 0).astype(np.float32), (3, 3), 0) * min(opening * 1.4, 1.0)

        # only the real fingers and palms sit in front, not a big blob around each hand
        hand = np.zeros((rh, rw), np.uint8)
        for s in "LR":
            p = np.round(hands[s] - off).astype(np.int32)
            th = max(4, int(hand_size(hands[s]) * 0.17))
            cv2.fillPoly(hand, [p[[0, 1, 5, 9, 13, 17]]], 255)
            for a in (1, 5, 9, 13, 17):
                cv2.polylines(hand, [p[[0, a, a + 1, a + 2, a + 3]]], False, 255, th, cv2.LINE_AA)
        front = 1.0 - cv2.GaussianBlur(hand, (5, 5), 0).astype(np.float32) / 255.0
        alpha *= front

        region = frame[y0:y1, x0:x1]
        region[:] = cv2.blendLinear(pic, np.ascontiguousarray(region), alpha, 1.0 - alpha)

        edge = np.zeros((rh, rw, 3), np.uint8)
        q = np.round([top[0], top[1], bot[1], bot[0]]).astype(np.int32)
        cv2.polylines(edge, [q], True, tuple(int(v) for v in self.color), 2, cv2.LINE_AA)
        glow = cv2.addWeighted(edge, 0.8, cv2.GaussianBlur(edge, (0, 0), 6), 0.65, 0)
        glow = cv2.multiply(glow, cv2.merge([front * min(opening, 1.0)] * 3), dtype=cv2.CV_8U)
        region[:] = cv2.add(region, glow)


class FlexScene(Scene):
    def __init__(self, width, height, a):
        super().__init__(width, height, a)
        self.panel = Ribbon(self.art, a.panel_style, a.color)
        self.ends = None          # not None means the portal is open
        self.held = {}
        self.close_for = self.lost_for = self.cooldown = 0.0

    def _update_portal(self, hands, t, dt):
        both = hands["L"] is not None and hands["R"] is not None
        forced = self.force is not None and self.force[0] <= t <= self.force[1]

        def is_l(lm):
            size = hand_size(lm)
            curled = sum(dist(lm[i], lm[0]) < 1.22 * dist(lm[j], lm[0])
                         for i, j in ((12, 10), (16, 14), (20, 18)))
            return (dist(lm[4], lm[8]) > 0.4 * size and curled >= 2
                    and dist(lm[8], lm[0]) > 1.05 * dist(lm[6], lm[0]))

        self.cooldown = max(0.0, self.cooldown - dt)
        for s in "LR":
            if hands[s] is not None:
                self.held[s] = hands[s].copy()
        if self.ends is None:
            if both and self.cooldown == 0 and self.a.mode != "circles" and (
                    forced or all(is_l(hands[s]) for s in "LR")):
                self.ends = {s: (4, 8) if hands[s][4][1] < hands[s][8][1] else (8, 4) for s in "LR"}
                self.close_for = self.lost_for = 0.0
                self.opened_at = t
                self.art.restart()
            return
        self.lost_for = 0.0 if both else self.lost_for + dt
        done = both and not forced and (
            all(not any(fingers_out(hands[s])[:4]) for s in "LR"))
        self.close_for = self.close_for + min(dt, 0.1) if done else 0.0
        if self.close_for > 0.65 or self.lost_for > 1.0:
            self.ends, self.cooldown = None, 0.6

    def process(self, frame, t):
        dt = 1 / 60 if self.t_prev is None else max(t - self.t_prev, 1e-3)
        self.t_prev = t
        a = self.a
        hands = self.tracker.update(frame, t)
        self.poses = "  |  ".join(f"{s}: {pose_name(lm)}" for s, lm in hands.items()
                                  if lm is not None) or "NO HANDS"
        both = all(hands[s] is not None for s in "LR")
        if not both:
            if self.ends is not None and hasattr(self.art, "pause"):
                self.art.pause()
            self.ends = None
            self.held.clear()
            self.panel_amount.value = 0.0
            self.close_for = 0.0
        for side in "LR":
            if hands[side] is None:
                self.circle_amount[side].value = 0.0
        if not any(lm is not None for lm in hands.values()):
            self.powers.draw(frame, hands, t, self.panel.color, blocked=True)
            return frame
        self._update_portal(hands, t, dt)
        is_open = self.ends is not None
        if not is_open and hasattr(self.art, "pause"):
            self.art.pause()
        opening = float(is_open)
        self.panel_amount.value = opening
        if is_open:
            self.shown = (self.ends, self.opened_at)
            self.poses = "FLEX RIBBON | TWIST FREELY"
        if is_open and both:
            ends, since = self.shown
            self.panel.draw_ribbon(frame, hands, ends, opening, t - since)
        for s in "LR":
            lm = hands[s]
            wants = (lm is not None and not is_open and a.mode in ("both", "circles")
                     and is_open_palm(lm))
            amount = self.circle_amount[s].step(float(wants), dt)
            if lm is not None:
                self.circles.draw(frame, lm, amount, t, a.glow)
        self.powers.draw(frame, hands, t, self.panel.color, blocked=is_open or a.mode == "panel")
        if self.powers.status and not is_open:
            self.poses = self.powers.status
        if self.debug:
            self._draw_debug(frame, hands)
        return frame



HandTracker = SteadyTracker
PanelArt = SmoothArt
Scene = FlexScene

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--live")
    main()
