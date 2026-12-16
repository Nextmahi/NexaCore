#we added maximise and minimize window feature to close_tabs.py

import os
import ctypes
import re
import json
import math
import queue
import pyautogui
import subprocess
import webbrowser
from urllib.parse import quote_plus
import sounddevice as sd
import time
import threading
import tkinter as tk
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFilter, ImageFont
from datetime import datetime

from faster_whisper import WhisperModel
from pycaw.pycaw import AudioUtilities
import screen_brightness_control as sbc
import pyttsx3


# ==========================================
# NEXACORE ORB UI (floating glass orb)
# ==========================================
# States: idle / listening / thinking / speaking
# The waves inside the orb are always moving and get bigger and
# faster while NexaCore is listening, thinking or speaking.

# ------------------------------------------------------------------
# LAYOUT (logical pixels)
# ------------------------------------------------------------------
ORB_SS = 2                        # supersampling factor for smooth edges
ORB_WIN_W, ORB_WIN_H = 220, 246       # overlay window size
ORB_BOX = 200                     # square area the orb + glow is drawn in
ORB_R = 40                       # orb radius
ORB_X = (ORB_WIN_W - ORB_BOX) // 2
ORB_Y = 0
ORB_PILL_H = 38
ORB_PILL_Y = 145
ORB_KEY = (1, 2, 3)               # colour made transparent by Windows
ORB_KEY_HEX = "#010203"
ORB_FRAME_MS = 55                 # ~18 fps - same UI, lower CPU overhead


def _c(*v):
    return np.array(v, np.float32)


ORB_STATES = {
    "idle": {
        "label": "Idle", "amp": 0.085, "speed": 0.8, "pulse": 0.0, "glow": 0.30,
        "colors": [_c(40, 170, 255), _c(55, 120, 255), _c(150, 95, 255)],
        "accent": _c(40, 175, 255),
    },
    "listening": {
        "label": "Listening...", "amp": 0.16, "speed": 1.9, "pulse": 0.15, "glow": 0.42,
        "colors": [_c(0, 225, 255), _c(45, 120, 255), _c(235, 85, 255)],
        "accent": _c(30, 190, 255),
    },
    "thinking": {
        "label": "Thinking...", "amp": 0.18, "speed": 2.6, "pulse": 0.05, "glow": 0.42,
        "colors": [_c(110, 130, 255), _c(150, 90, 255), _c(215, 95, 255)],
        "accent": _c(165, 125, 255),
    },
    "speaking": {
        "label": "Speaking...", "amp": 0.22, "speed": 2.4, "pulse": 0.35, "glow": 0.45,
        "colors": [_c(255, 150, 90), _c(255, 90, 190), _c(90, 150, 255)],
        "accent": _c(255, 100, 200),
    },
}


def _load_font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


# ------------------------------------------------------------------
# RENDERER (pure PIL + numpy, no Tk - easy to test)
# ------------------------------------------------------------------
class OrbRenderer:
    def __init__(self):
        N = self.N = ORB_BOX * ORB_SS
        rs = self.rs = ORB_R * ORB_SS
        self.font = _load_font(15 * ORB_SS)

        ys, xs = np.mgrid[0:N, 0:N].astype(np.float32)
        dx = (xs + 0.5 - N / 2) / rs
        dy = (ys + 0.5 - N / 2) / rs
        rr = np.sqrt(dx * dx + dy * dy)

        self.mask = np.clip((1 - rr) * rs + 0.5, 0, 1).astype(np.float32)
        fade = np.clip((1.30 - rr) / 0.25, 0, 1)
        self.glow_fall = (np.exp(-np.clip(rr - 0.97, 0, None) * 8.0) * fade).astype(np.float32)
        self.rim_pow = (np.clip(rr, 0, 1) ** 2.6).astype(np.float32)
        ring = np.exp(-((rr - 0.975) / 0.022) ** 2) + 0.30 * np.exp(-((rr - 0.93) / 0.09) ** 2)
        self.ring = (np.clip(ring, 0, 1) * self.mask.clip(0, 1) ** 0 * (rr < 1.03)).astype(np.float32)
        self.rim_t = np.clip(0.5 + 0.40 * dx + 0.25 * dy, 0, 1).astype(np.float32)

        # static glossy highlights
        sheen = 0.20 * np.exp(-(((dx + 0.10) / 0.60) ** 2 + ((dy + 0.70) / 0.14) ** 2))
        spec = 0.75 * np.exp(-(((dx + 0.48) / 0.10) ** 2 + ((dy + 0.50) / 0.055) ** 2))
        low = 0.10 * np.exp(-(((dx - 0.35) / 0.40) ** 2 + ((dy - 0.80) / 0.09) ** 2))
        alpha = np.clip(sheen + spec + low, 0, 1) * self.mask
        arr = np.empty((N, N, 4), np.uint8)
        arr[..., :3] = 255
        arr[..., 3] = (alpha * 255).astype(np.uint8)
        self.sheen_img = Image.fromarray(arr)

        self.logo_img = self._make_logo()

        # wave grid (1x resolution, upscaled later)
        n = ORB_BOX
        c = np.arange(n, dtype=np.float32)
        self.u = (c + 0.5 - n / 2) / ORB_R
        self.v = ((c + 0.5 - n / 2) / ORB_R)[:, None]
        rr1 = np.sqrt(self.u[None, :] ** 2 + self.v ** 2)
        self.mask1 = np.clip((0.985 - rr1) * ORB_R / 1.2, 0, 1).astype(np.float32)
        self.env = np.clip(1 - np.abs(self.u) ** 2.4, 0, 1).astype(np.float32)

        # current (smoothly blended) parameters
        s = ORB_STATES["idle"]
        self.cur = {
            "amp": s["amp"], "speed": s["speed"], "pulse": s["pulse"], "glow": s["glow"],
            "colors": [x.copy() for x in s["colors"]], "accent": s["accent"].copy(),
        }

    # ---------------- Windows logo in the middle ----------------
    def _make_logo(self):
        N, rs = self.N, self.rs
        logo = Image.new("RGBA", (N, N), (0, 0, 0, 0))
        d = ImageDraw.Draw(logo)
        L = 0.46 * rs
        gap = 0.06 * L
        cs = (L - gap) / 2
        x0 = N / 2 - L / 2
        y0 = N / 2 - 0.15 * rs - L / 2
        for r in (0, 1):
            for c in (0, 1):
                x = x0 + c * (cs + gap)
                y = y0 + r * (cs + gap)
                d.rectangle((x, y, x + cs, y + cs), fill=(95, 190, 255, 255))
        glow = logo.filter(ImageFilter.GaussianBlur(5 * ORB_SS))
        out = Image.new("RGBA", (N, N), (0, 0, 0, 0))
        out.alpha_composite(glow)
        out.alpha_composite(glow)
        out.alpha_composite(logo)
        return out

    # ---------------- state blending ----------------
    def _blend(self, target, f):
        s = ORB_STATES[target]
        cur = self.cur
        for k in ("amp", "speed", "pulse", "glow"):
            cur[k] += (s[k] - cur[k]) * f
        cur["colors"] = [c + (tc - c) * f for c, tc in zip(cur["colors"], s["colors"])]
        cur["accent"] = cur["accent"] + (s["accent"] - cur["accent"]) * f

    def _gradient(self, colors, shift):
        tt = np.clip(self.u / 2.8 + 0.5 + shift, 0, 1)
        xp = [0, 0.5, 1]
        out = np.stack(
            [np.interp(tt, xp, [colors[0][k], colors[1][k], colors[2][k]]) for k in range(3)],
            axis=1,
        )
        return out.astype(np.float32)

    # ---------------- waves inside the orb ----------------
    def _waves(self, t):
        cur = self.cur
        n = ORB_BOX
        u, v, env = self.u, self.v, self.env
        pulse = 1 + cur["pulse"] * math.sin(t * 6.5)

        rgb = np.zeros((n, n, 3), np.float32)
        asum = np.zeros((n, n), np.float32)
        curves = []

        for i in range(4):
            f = 1.1 + 0.5 * i
            direction = 1 if i % 2 == 0 else -1
            ph = direction * t * cur["speed"] * (1 + 0.3 * i) + i * 1.7
            amp = cur["amp"] * pulse * (1 - 0.14 * i)
            y = (
                0.26 + 0.065 * (i - 1.5)
                + amp * np.sin(f * np.pi * u + ph) * env
                + 0.35 * amp * np.sin((2.2 + 0.3 * i) * np.pi * u - 1.3 * ph) * env
            ).astype(np.float32)
            curves.append(y)

            w = 0.038 - 0.005 * i
            d = v - y[None, :]
            core = np.exp(-(d / w) ** 2)
            glow = np.exp(-(d / (w * 4.5)) ** 2) * 0.32
            col = self._gradient(cur["colors"], 0.07 * (i - 1.5))
            rgb += col[None, :, :] * (core + glow)[..., None]
            asum += core * 0.95 + glow * 0.6

        # soft ribbons between neighbouring waves
        for (i, j, k, sh) in ((0, 1, 0.30, 0.0), (2, 3, 0.22, 0.05)):
            lo = np.minimum(curves[i], curves[j])[None, :]
            hi = np.maximum(curves[i], curves[j])[None, :]
            band = np.clip((v - lo) / 0.02, 0, 1) * np.clip((hi - v) / 0.02, 0, 1)
            col = self._gradient(cur["colors"], sh)
            rgb += col[None, :, :] * (band * k)[..., None]
            asum += band * k * 0.8

        color = np.clip(rgb / np.maximum(asum, 1e-3)[..., None], 0, 255)
        alpha = np.clip(asum, 0, 1) * self.mask1
        arr = np.empty((n, n, 4), np.uint8)
        arr[..., :3] = color.astype(np.uint8)
        arr[..., 3] = (alpha * 255).astype(np.uint8)
        return Image.fromarray(arr).resize((self.N, self.N), Image.BILINEAR)

    # ---------------- label pill ----------------
    def _pill(self, t, state):
        cur = self.cur
        acc = tuple(int(x) for x in cur["accent"])
        label = ORB_STATES[state]["label"]
        H = ORB_PILL_H * ORB_SS
        icon_w = 20 * ORB_SS
        gap = 10 * ORB_SS
        pad = 18 * ORB_SS
        tw = int(self.font.getlength(label))
        W = pad + icon_w + gap + tw + pad

        img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((0, 0, W - 1, H - 1), radius=H // 2,
                            fill=(14, 20, 38, 235), outline=acc + (90,), width=ORB_SS)

        ix = pad + icon_w / 2
        iy = H / 2

        if state == "idle":
            d.ellipse((ix - 7 * ORB_SS, iy - 7 * ORB_SS, ix + 7 * ORB_SS, iy + 7 * ORB_SS), fill=acc + (45,))
            d.ellipse((ix - 4 * ORB_SS, iy - 4 * ORB_SS, ix + 4 * ORB_SS, iy + 4 * ORB_SS), fill=acc + (255,))

        elif state == "listening":
            for k in range(5):
                h = (3 + 9 * abs(math.sin(t * 7 + k * 1.2))) * ORB_SS
                x = ix + (k - 2) * 4.2 * ORB_SS
                d.rounded_rectangle((x - 1.2 * ORB_SS, iy - h / 2, x + 1.2 * ORB_SS, iy + h / 2),
                                    radius=ORB_SS, fill=acc + (255,))

        elif state == "thinking":
            for k in range(8):
                ang = k * math.pi / 4
                a = 0.2 + 0.8 * (((k - t * 7) % 8) / 8)
                px = ix + math.cos(ang) * 8 * ORB_SS
                py = iy + math.sin(ang) * 8 * ORB_SS
                r = 1.9 * ORB_SS
                d.ellipse((px - r, py - r, px + r, py + r), fill=acc + (int(255 * a),))

        else:  # speaking
            fillc = acc + (255,)
            d.rectangle((ix - 8 * ORB_SS, iy - 3 * ORB_SS, ix - 4 * ORB_SS, iy + 3 * ORB_SS), fill=fillc)
            d.polygon([(ix - 4 * ORB_SS, iy - 3 * ORB_SS), (ix + 1 * ORB_SS, iy - 7 * ORB_SS),
                       (ix + 1 * ORB_SS, iy + 7 * ORB_SS), (ix - 4 * ORB_SS, iy + 3 * ORB_SS)], fill=fillc)
            for idx, rad in enumerate((5, 9)):
                a = int(110 + 145 * (0.5 + 0.5 * math.sin(t * 8 - idx * 1.3)))
                cx, r = ix + 1 * ORB_SS, rad * ORB_SS
                d.arc((cx - r, iy - r, cx + r, iy + r), -45, 45,
                      fill=acc + (a,), width=int(1.7 * ORB_SS))

        tx = pad + icon_w + gap
        try:
            d.text((tx, H / 2), label, font=self.font, fill=(215, 228, 255, 255), anchor="lm")
        except Exception:
            d.text((tx, H / 2 - 7 * ORB_SS), label, font=self.font, fill=(215, 228, 255, 255))
        return img

    # ---------------- full frame ----------------
    def frame(self, t, state, blend=0.12):
        self._blend(state, blend)
        cur = self.cur
        col = cur["colors"]
        N = self.N

        # outer glow
        g = np.empty((N, N, 4), np.uint8)
        g[..., :3] = np.clip(col[1], 0, 255).astype(np.uint8)
        ga = self.glow_fall * (cur["glow"] * (0.9 + 0.1 * math.sin(t * 3.0))) * 255
        g[..., 3] = ga.astype(np.uint8)

        # glass body
        tint = col[1] * 0.55 + col[2] * 0.25
        body_rgb = np.array([9, 13, 32], np.float32) + tint[None, None, :] * self.rim_pow[..., None] * 0.55
        b = np.empty((N, N, 4), np.uint8)
        b[..., :3] = np.clip(body_rgb, 0, 255).astype(np.uint8)
        b[..., 3] = (self.mask * 235).astype(np.uint8)

        # coloured rim
        t_ = self.rim_t[..., None]
        rim_col = col[0][None, None, :] * (1 - t_) + col[2][None, None, :] * t_
        r = np.empty((N, N, 4), np.uint8)
        r[..., :3] = np.clip(rim_col, 0, 255).astype(np.uint8)
        r[..., 3] = (self.ring * 0.95 * 255).astype(np.uint8)

        canvas = Image.new("RGBA", (ORB_WIN_W * ORB_SS, ORB_WIN_H * ORB_SS), ORB_KEY + (255,))
        dest = (ORB_X * ORB_SS, ORB_Y * ORB_SS)
        for layer in (Image.fromarray(g), Image.fromarray(b), self._waves(t),
                      Image.fromarray(r), self.sheen_img, self.logo_img):
            canvas.alpha_composite(layer, dest)

        pill = self._pill(t, state)
        canvas.alpha_composite(pill, ((ORB_WIN_W * ORB_SS - pill.width) // 2, ORB_PILL_Y * ORB_SS))

        out = np.array(canvas.convert("RGB").resize((ORB_WIN_W, ORB_WIN_H), Image.LANCZOS))
        near = np.abs(out.astype(np.int16) - np.array(ORB_KEY, np.int16)).max(axis=2) < 16
        out[near] = ORB_KEY
        return Image.fromarray(out)


# ------------------------------------------------------------------
# TK OVERLAY WINDOW (runs in its own thread)
# ------------------------------------------------------------------
class NexaOrb:
    def __init__(self, x=None, y=200):
        self._state = "idle"
        self._speaking = False
        # Keep the orb hidden until NexaCore is fully initialized.
        self._visible = False
        self._pos = (x, y)
        self._ready = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        self._ready.wait(10)

    # thread-safe setters (plain attribute writes)
    def set_state(self, state):
        if state in ORB_STATES and state != "speaking":
            self._state = state

    def set_speaking(self, speaking):
        self._speaking = bool(speaking)

    def set_visible(self, visible):
        # Thread-safe flag used by the Tk UI thread.
        self._visible = bool(visible)

    # ---------------- window thread ----------------
    def _run(self):
        try:
            import tkinter as tk
            from PIL import ImageTk

            renderer = OrbRenderer()
            root = tk.Tk()
            root.title("NexaCore Orb")
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.configure(bg=ORB_KEY_HEX)
            root.attributes("-transparentcolor", ORB_KEY_HEX)

            x = self._pos[0]
            if x is None:
                x = root.winfo_screenwidth() - ORB_WIN_W - 0
            root.geometry(f"{ORB_WIN_W}x{ORB_WIN_H}+{x}+{self._pos[1]}")

            canvas = tk.Canvas(root, width=ORB_WIN_W, height=ORB_WIN_H, bg=ORB_KEY_HEX,
                               highlightthickness=0, bd=0)
            canvas.pack()
            photo = ImageTk.PhotoImage(Image.new("RGB", (ORB_WIN_W, ORB_WIN_H), ORB_KEY), master=root)
            canvas.create_image(0, 0, anchor="nw", image=photo)
            self._photo = photo  # keep a reference

            # Never steal focus (dictation types into the active window)
            # and keep the orb out of the taskbar.
            try:
                root.update()
                root.withdraw()
                user32 = ctypes.windll.user32
                hwnd = user32.GetParent(root.winfo_id()) or root.winfo_id()
                style = user32.GetWindowLongW(hwnd, -20)
                style = (style | 0x80 | 0x08000000) & ~0x40000
                user32.SetWindowLongW(hwnd, -20, style)
                # Keep the orb hidden during initialization. It is shown
                # when the activation message starts.
                root.withdraw()
            except Exception as e:
                print("Orb window style error:", e)

            # drag the orb with the left mouse button
            drag = {"x": 0, "y": 0}

            def press(e):
                drag["x"] = e.x_root - root.winfo_x()
                drag["y"] = e.y_root - root.winfo_y()

            def move(e):
                root.geometry(f"+{e.x_root - drag['x']}+{e.y_root - drag['y']}")

            canvas.bind("<ButtonPress-1>", press)
            canvas.bind("<B1-Motion>", move)

            t0 = time.time()

            def tick():
                try:
                    if self._visible:
                        if root.state() != "normal":
                            root.deiconify()

                        state = "speaking" if self._speaking else self._state
                        self._photo.paste(renderer.frame(time.time() - t0, state))
                    else:
                        if root.state() != "withdrawn":
                            root.withdraw()
                except Exception as e:
                    print("Orb draw error:", e)
                root.after(ORB_FRAME_MS, tick)

            self._ready.set()
            tick()
            root.mainloop()

        except Exception as e:
            print("Orb UI could not start:", e)
            self._ready.set()

orb = NexaOrb()
orb.set_state("thinking")   # shows "Thinking..." while Whisper loads


# ==========================================
# NEXACORE LAPTOP VOICE
# ==========================================

# ==========================================
# NEXACORE LAPTOP VOICE
# ==========================================

# One persistent Windows SAPI5 process is used for every response.
# This keeps the original reliable Windows voice behavior while avoiding
# the 2-3 second PowerShell startup cost on every command.
tts_speaking = False
tts_queue = queue.Queue()
tts_process = None
tts_process_lock = threading.Lock()


def _clear_audio_queue():
    if "audio_queue" not in globals():
        return

    while True:
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break


def _start_tts_process():
    """Start one persistent Windows SAPI5 speaker process."""
    global tts_process

    with tts_process_lock:
        if tts_process is not None and tts_process.poll() is None:
            return tts_process

        powershell_script = r'''
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
$speaker.Rate = 1
$speaker.Volume = 100

while ($true) {
    $line = [Console]::In.ReadLine()

    if ($null -eq $line) {
        break
    }

    if ($line -eq "__NEXA_EXIT__") {
        break
    }

    try {
        $message = $line | ConvertFrom-Json
        $speaker.Speak([string]$message)
        [Console]::Out.WriteLine("__NEXA_DONE__")
        [Console]::Out.Flush()
    }
    catch {
        [Console]::Out.WriteLine("__NEXA_ERROR__")
        [Console]::Out.Flush()
    }
}

$speaker.Dispose()
'''

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        tts_process = subprocess.Popen(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                powershell_script,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            creationflags=creation_flags,
        )

        return tts_process


def _tts_worker():
    """Speak every queued response through the same SAPI process."""
    global tts_speaking, tts_process

    while True:
        item = tts_queue.get()

        if item is None:
            tts_queue.task_done()
            break

        message, finished = item
        spoken = False

        try:
            process = _start_tts_process()

            if process.stdin is None or process.stdout is None:
                raise RuntimeError("TTS process streams are unavailable")

            # JSON safely handles apostrophes, quotes and punctuation.
            process.stdin.write(json.dumps(str(message)) + "\n")
            process.stdin.flush()

            result = process.stdout.readline().strip()

            if result == "__NEXA_DONE__":
                spoken = True
            else:
                raise RuntimeError("SAPI5 did not confirm speech completion")

        except Exception as e:
            print("Laptop voice error:", e)

            # Restart the persistent process once if Windows SAPI failed.
            with tts_process_lock:
                try:
                    if tts_process is not None:
                        tts_process.kill()
                except Exception:
                    pass
                tts_process = None

            try:
                process = _start_tts_process()

                if process.stdin is None or process.stdout is None:
                    raise RuntimeError("TTS retry streams are unavailable")

                process.stdin.write(json.dumps(str(message)) + "\n")
                process.stdin.flush()

                result = process.stdout.readline().strip()

                if result == "__NEXA_DONE__":
                    spoken = True

            except Exception as retry_error:
                print("Laptop voice retry error:", retry_error)

        finally:
            tts_speaking = False
            orb.set_speaking(False)
            orb.set_state("idle")
            _clear_audio_queue()

            if spoken:
                print("NexaCore response finished.")

            finished.set()
            tts_queue.task_done()


# Start the permanent speech worker once.
tts_thread = threading.Thread(target=_tts_worker, daemon=True)
tts_thread.start()


def laptop_speak(message):
    """Speak a response reliably and wait until it has finished."""
    global tts_speaking

    if not message:
        return

    _clear_audio_queue()

    tts_speaking = True
    orb.set_speaking(True)
    orb.set_state("speaking")
    print("NexaCore:", message)

    finished = threading.Event()
    tts_queue.put((str(message), finished))

    # Do not start listening until SAPI5 has actually finished speaking.
    finished.wait()


# ==========================================
# LOAD WHISPER TURBO MODEL
# ==========================================

print("Loading Whisper small.en...")

model = WhisperModel(
    "small.en",
    device="cpu",
    compute_type="int8",
    cpu_threads=max(1, (os.cpu_count() or 4) - 1),
    num_workers=1
)

# ==========================================
# WINDOWS MASTER VOLUME
# ==========================================

audio_devices = AudioUtilities.GetSpeakers()
volume_control = audio_devices.EndpointVolume

audio_queue = queue.Queue()


# ==========================================
# WINDOWS BRIGHTNESS CONTROL
# ==========================================

def get_brightness():

    try:

        values = sbc.get_brightness()

        if not values:
            print("Could not get brightness.")
            return None

        return max(0, min(100, int(values[0])))

    except Exception as e:

        print("Could not get brightness:", e)
        return None


def set_brightness(value):

    value = max(0, min(100, int(value)))

    try:

        sbc.set_brightness(value)

        print(
            "Brightness set to:",
            value,
            "%"
        )
        laptop_speak(f"Brightness set to {value} percent. I am ready for your next command.")

    except Exception as e:

        print("Could not set brightness:", e)


def change_brightness(amount):

    current = get_brightness()

    if current is None:
        return

    new_brightness = max(
        0,
        min(
            100,
            current + amount
        )
    )

    set_brightness(new_brightness)


# ==========================================
# SPOTIFY + YOUTUBE MEDIA CONTROLS
# ==========================================

# Media selection rule:
# 1. If YouTube or Spotify is the current foreground window, use it.
# 2. Otherwise use the most-recently-used visible media window reported by
#    Windows' window Z-order.
# 3. If only one media window exists, use that one.
# 4. Bring the selected media window to the foreground before sending its
#    keyboard shortcut.


def get_window_title(hwnd):

    length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)

    if length <= 0:
        return ""

    buffer = ctypes.create_unicode_buffer(length + 1)

    ctypes.windll.user32.GetWindowTextW(
        hwnd,
        buffer,
        length + 1
    )

    return buffer.value


def get_foreground_window_title():

    hwnd = ctypes.windll.user32.GetForegroundWindow()

    if not hwnd:
        return ""

    return get_window_title(hwnd).lower()


def get_media_windows():

    # EnumWindows returns top-level windows in Z-order, so the first
    # matching media window is the most recently used matching window.
    windows = []

    EnumWindowsProc = ctypes.WINFUNCTYPE(
        ctypes.c_bool,
        ctypes.c_void_p,
        ctypes.c_void_p
    )

    def callback(hwnd, lparam):

        if not ctypes.windll.user32.IsWindowVisible(hwnd):
            return True

        title = get_window_title(hwnd).strip()

        if not title:
            return True

        title_lower = title.lower()

        if "spotify" in title_lower:
            windows.append((hwnd, "spotify", title))

        elif "youtube" in title_lower:
            windows.append((hwnd, "youtube", title))

        return True

    ctypes.windll.user32.EnumWindows(
        EnumWindowsProc(callback),
        0
    )

    return windows


def get_visible_media_windows():

    return [
        (hwnd, title)
        for hwnd, service, title in get_media_windows()
    ]


def find_media_window(service):

    service = service.lower()

    # First: currently active media window.
    foreground_hwnd = ctypes.windll.user32.GetForegroundWindow()
    foreground_title = get_window_title(foreground_hwnd).lower()

    if service == "spotify" and "spotify" in foreground_title:
        return foreground_hwnd

    if service == "youtube" and "youtube" in foreground_title:
        return foreground_hwnd

    # Otherwise: most-recently-used matching media window.
    for hwnd, window_service, title in get_media_windows():

        if window_service == service:
            return hwnd

    return None


def is_spotify_running():

    try:
        result = subprocess.run(
            [
                "tasklist",
                "/FI",
                "IMAGENAME eq Spotify.exe"
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore"
        )

        return "Spotify.exe".lower() in result.stdout.lower()

    except Exception:
        return False


def send_spotify_global_command(action):

    # Spotify can receive Windows global media-key commands even when
    # its window is minimized or running in the background.
    VK_MEDIA_NEXT_TRACK = 0xB0
    VK_MEDIA_PREV_TRACK = 0xB1
    VK_MEDIA_PLAY_PAUSE = 0xB3

    key_map = {
        "play": VK_MEDIA_PLAY_PAUSE,
        "pause": VK_MEDIA_PLAY_PAUSE,
        "stop": VK_MEDIA_PLAY_PAUSE,
        "next": VK_MEDIA_NEXT_TRACK,
        "previous": VK_MEDIA_PREV_TRACK
    }

    vk = key_map.get(action)

    if vk is None:
        return False

    try:
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        time.sleep(0.05)
        ctypes.windll.user32.keybd_event(vk, 0, 2, 0)
        return True

    except Exception as e:
        print("Could not send Spotify media command:", e)
        return False


def detect_media_service():

    # First priority: the media application currently on screen.
    foreground_title = get_foreground_window_title()

    if "youtube" in foreground_title:
        return "youtube"

    if "spotify" in foreground_title:
        return "spotify"

    # Second priority: most-recently-used media window.
    media_windows = get_media_windows()

    if media_windows:
        return media_windows[0][1]

    # Spotify may be running in the background/minimized without a
    # detectable top-level window. In that case use global media keys.
    if is_spotify_running():
        return "spotify"

    return None


def focus_window(hwnd):

    if not hwnd:
        return False

    try:

        # Restore the window if it is minimized.
        ctypes.windll.user32.ShowWindow(hwnd, 9)  # SW_RESTORE

        # Bring it to the foreground.
        ctypes.windll.user32.SetForegroundWindow(hwnd)

        time.sleep(0.25)

        # Verify that Windows actually made it foreground.
        current = ctypes.windll.user32.GetForegroundWindow()

        return current == hwnd

    except Exception as e:

        print("Could not focus media window:", e)
        return False


def run_media_command(action, service=None):

    if service is None:
        service = detect_media_service()

    if service not in ["youtube", "spotify"]:

        print(
            "Open Spotify or a YouTube video first, then say the media command."
        )
        laptop_speak("The command is wrong. Try again.")
        return

    # Spotify supports Windows global media keys, so it does not need
    # to be visible or focused. This is important when Spotify is
    # minimized/running in the background.
    if service == "spotify":

        hwnd = find_media_window("spotify")

        if hwnd:
            focus_window(hwnd)

        if action == "previous":
            # Spotify normally restarts the current track when Previous is
            # pressed after the beginning of a song. To make the voice
            # command mean "previous song" consistently, first move the
            # current track back to its beginning, then send Previous Track.
            # Spotify's Shift+Left shortcut seeks backward.
            try:
                hwnd_for_previous = find_media_window("spotify")
                if hwnd_for_previous:
                    focus_window(hwnd_for_previous)
                    time.sleep(0.15)

                # 120 x 5-second seek steps covers about 10 minutes.
                # Once Spotify reaches the beginning, further seeks stay
                # at the beginning.
                for _ in range(120):
                    pyautogui.hotkey("shift", "left")
                    time.sleep(0.02)

                time.sleep(0.15)
                if send_spotify_global_command("previous"):
                    print("Previous song command sent to Spotify.")
                    laptop_speak("Previous song selected. I am ready for your next command.")
                else:
                    print("Could not send Spotify previous-song command.")
                    laptop_speak("The command is wrong. Try again.")
            except Exception as e:
                print("Could not change to previous Spotify song:", e)

            return

        if send_spotify_global_command(action):
            print(
                action.capitalize(),
                "command sent to Spotify."
            )
            laptop_speak(f"Spotify {action} command completed. I am ready for your next command.")
        else:
            print("Could not send Spotify media command.")
            laptop_speak("The command is wrong. Try again.")

        return

    hwnd = find_media_window(service)

    if not hwnd:

        print(
            "Could not find an open",
            service.capitalize(),
            "window."
        )

        return

    if not focus_window(hwnd):

        print(
            "Could not bring",
            service.capitalize(),
            "to the main screen."
        )

        return

    try:

        if service == "youtube":

            # YouTube keyboard shortcuts:
            # K = play/pause
            # Shift+N = next video
            # Shift+P = previous video
            if action in ["play", "pause", "stop"]:
                pyautogui.press("k")

            elif action == "next":
                pyautogui.hotkey("shift", "n")

            elif action == "previous":
                pyautogui.hotkey("shift", "p")

        else:

            # Spotify shortcuts:
            # Space = play/pause
            # Down = next track
            # Up = previous track
            if action in ["play", "pause", "stop"]:
                pyautogui.press("space")

            elif action == "next":
                pyautogui.press("down")

            elif action == "previous":
                pyautogui.press("up")

        print(
            action.capitalize(),
            "command sent to",
            service.capitalize() + "."
        )

    except Exception as e:

        print("Could not send media command:", e)


def media_play(service=None):
    run_media_command("play", service)


def media_pause(service=None):
    run_media_command("pause", service)


def media_next(service=None):
    run_media_command("next", service)


def media_previous(service=None):
    run_media_command("previous", service)


def media_stop(service=None):
    # Pause instead of a hard STOP so play music can resume the
    # current track/video.
    run_media_command("stop", service)


# ==========================================
# GET ALL WINDOWS APPLICATIONS
# ==========================================

def get_applications():

    applications = {}

    try:

        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-StartApps | "
                "Select-Object Name, AppID | "
                "ConvertTo-Json -Compress"
            ],
            capture_output=True,
            text=True,
            encoding="utf-8"
        )

        if result.returncode != 0:

            print("Could not get Windows applications.")

            return applications

        data = result.stdout.strip()

        if not data:

            return applications

        apps = json.loads(data)

        # If only one application exists
        if isinstance(apps, dict):

            apps = [apps]

        for app in apps:

            name = app.get("Name", "").strip()

            app_id = app.get("AppID", "").strip()

            if name and app_id:

                applications[name.lower()] = {

                    "name": name,

                    "appid": app_id

                }

    except Exception as e:

        print("Application list error:", e)

    return applications


# ==========================================
# LOAD APPLICATIONS
# ==========================================

print("Finding Windows applications...")

applications = get_applications()

print(
    "Found",
    len(applications),
    "applications."
)


# ==========================================
# WHISPER TURBO DOES NOT NEED A GRAMMAR
# ==========================================


# ==========================================
# MICROPHONE CALLBACK
# ==========================================

def audio_callback(indata, frames, time, status):

    if status:

        print("Microphone:", status)

    # Ignore microphone input while NexaCore is speaking.
    if tts_speaking:
        return

    audio_queue.put(bytes(indata))


# ==========================================
# FIND APPLICATION
# ==========================================

def find_application(app_name):

    app_name = app_name.lower().strip()


    # --------------------------------------
    # EXACT MATCH
    # --------------------------------------

    if app_name in applications:

        return applications[app_name]


    # --------------------------------------
    # SAFE PARTIAL MATCH
    # --------------------------------------

    matches = []

    for name, app in applications.items():

        if app_name in name:

            matches.append(app)


    # --------------------------------------
    # ONLY ONE MATCH
    # --------------------------------------

    if len(matches) == 1:

        return matches[0]


    # --------------------------------------
    # MULTIPLE MATCHES
    # --------------------------------------

    if len(matches) > 1:

        print()

        print("Multiple applications found:")

        for app in matches:

            print(
                " -",
                app["name"]
            )

        print(
            "Please say the full application name."
        )

        return None


    return None


# ==========================================
# OPEN APPLICATION
# ==========================================

def open_application(app_name):

    app_name = app_name.lower().strip()

    print(
        "Searching for:",
        app_name
    )

    app = find_application(app_name)

    if app is None:

        print(
            "Application not found:",
            app_name
        )

        laptop_speak(
            "The command is wrong. Try again."
        )

        return

    print(
        "Found:",
        app["name"]
    )

    print(
        "Opening:",
        app["name"]
    )

    try:

        subprocess.Popen(
            [
                "explorer.exe",
                "shell:AppsFolder\\" + app["appid"]
            ]
        )

        print(
            "Application launched successfully."
        )

        laptop_speak(
            "Successfully opened and I am ready for the next command."
        )

    except Exception as e:

        print(
            "Could not launch application."
        )

        print(
            "Error:",
            e
        )

        laptop_speak(
            "The command is wrong. Try again."
        )


# ==========================================
# FIND AND OPEN LINKEDIN
# ==========================================

def open_linkedin():

    print("LinkedIn command detected.")


    # Search installed applications

    for name, app in applications.items():

        if "linkedin" in name:

            print(
                "Found:",
                app["name"]
            )

            print(
                "Opening:",
                app["name"]
            )

            try:

                subprocess.Popen(
                    [
                        "explorer.exe",
                        "shell:AppsFolder\\" + app["appid"]
                    ]
                )

                print(
                    "LinkedIn launched successfully."
                )
                laptop_speak("LinkedIn opened and I am ready for your next command.")

            except Exception as e:

                print(
                    "Could not launch LinkedIn."
                )

                print(
                    "Error:",
                    e
                )
                laptop_speak("The command is wrong. Try again.")

            return True


    # --------------------------------------
    # LinkedIn not installed
    # --------------------------------------

    print(
        "LinkedIn application was not found."
    )

    print(
        "Opening LinkedIn website instead..."
    )


    try:

        subprocess.Popen(
            [
                "cmd",
                "/c",
                "start",
                "",
                "https://www.linkedin.com"
            ]
        )

        print(
            "LinkedIn website opened."
        )
        laptop_speak("LinkedIn opened and I am ready for your next command.")

    except Exception as e:

        print(
            "Could not open LinkedIn."
        )

        print(
            "Error:",
            e
        )

    return True


# ==========================================
# TAKE SCREENSHOT
# ==========================================

def show_screenshot_preview(filepath):

    try:

        # Create a small preview window
        root = tk.Tk()
        root.title("Screenshot Preview")

        # Remove normal window border
        root.overrideredirect(True)

        # Keep the preview above all other applications
        # so it is visible even when Chrome, YouTube, etc. are active.
        root.attributes("-topmost", True)
        root.lift()

        # Load screenshot
        image = Image.open(filepath)

        # Resize while keeping the original aspect ratio
        image.thumbnail((420, 260))

        # master=root keeps this window separate from the orb window
        photo = ImageTk.PhotoImage(image, master=root)

        label = tk.Label(
            root,
            image=photo,
            bd=2,
            relief="solid"
        )

        label.pack()

        # Get screen size
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()

        # Position at the right side of the screen
        x = screen_width - image.width - 25
        y = (screen_height - image.height) // 2

        root.geometry(
            f"{image.width}x{image.height}+{x}+{y}"
        )

        # Keep the preview visible for 4 seconds
        root.after(4000, root.destroy)

        root.mainloop()

    except Exception as e:

        print("Could not show screenshot preview:", e)


def take_screenshot():

    screenshots_folder = os.path.join(
        os.path.expanduser("~"), "Pictures", "Screenshots"
    )


    # Create folder if it doesn't exist

    os.makedirs(
        screenshots_folder,
        exist_ok=True
    )


    # Create unique filename

    filename = (
        "Screenshot_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
        + ".png"
    )


    # Complete file path

    filepath = os.path.join(
        screenshots_folder,
        filename
    )


    # Capture screen

    screenshot = pyautogui.screenshot()


    # Save screenshot

    screenshot.save(filepath)


    print()
    print("Screenshot captured successfully!")
    print("Saved at:")
    print(filepath)
    laptop_speak("Screenshot captured successfully. I am ready for your next command.")

    # Show the captured screenshot on the right side
    # without blocking the voice command system.
    preview_thread = threading.Thread(
        target=show_screenshot_preview,
        args=(filepath,),
        daemon=True
    )

    preview_thread.start()



# ==========================================
# VOLUME CONTROL
# ==========================================

def get_volume():

    level = volume_control.GetMasterVolumeLevelScalar()

    return round(level * 100)


def set_volume(value):

    value = max(0, min(100, int(value)))

    volume_control.SetMasterVolumeLevelScalar(
        value / 100.0,
        None
    )

    print(
        "Volume set to:",
        value,
        "%"
    )
    laptop_speak(f"Volume set to {value} percent. I am ready for your next command.")


def change_volume(amount):

    current = get_volume()

    new_volume = max(
        0,
        min(
            100,
            current + amount
        )
    )

    set_volume(new_volume)


def mute_volume():

    volume_control.SetMute(True, None)

    print("Volume muted.")
    laptop_speak("Volume muted. I am ready for your next command.")


def unmute_volume():

    volume_control.SetMute(False, None)

    print("Volume unmuted.")
    laptop_speak("Volume unmuted. I am ready for your next command.")


def extract_brightness_number(text):

    # Handles:
    # brightness 50
    # set brightness 50
    # set brightness to 50
    # brightness 50 percent

    # Also handles the spoken word "zero".
    # Whisper may return:
    # set brightness to zero
    # brightness zero
    # zero brightness
    if (
        re.search(r"\b(?:set\s+)?brightness(?:\s+to)?\s+zero\b", text)
        or re.search(r"\bzero\s+brightness\b", text)
    ):
        return 0

    match = re.search(
        r'\b(?:set\s+)?brightness(?:\s+to)?\s+(\d{1,3})(?:\s*percent)?\b',
        text
    )

    if match:

        value = int(match.group(1))

        if 0 <= value <= 100:

            return value


    # Also handles:
    # 70 percent brightness

    match = re.search(
        r'\b(\d{1,3})\s*percent(?:\s+brightness)?\b',
        text
    )

    if match:

        value = int(match.group(1))

        if 0 <= value <= 100:

            return value


    return None


# ==========================================
# VOLUME NUMBER EXTRACTION
# ==========================================

def extract_volume_number(text):

    # Handles:
    # volume 50
    # set volume 50
    # set volume to 50
    # volume to 50
    # volume 50 percent

    match = re.search(
        r'\b(?:set\s+)?volume(?:\s+to)?\s+(\d{1,3})(?:\s*percent)?\b',
        text
    )

    if match:

        value = int(match.group(1))

        if 0 <= value <= 100:

            return value


    # Also handles:
    # set volume to 70 percent
    # 70 percent volume

    match = re.search(
        r'\b(\d{1,3})\s*percent(?:\s+volume)?\b',
        text
    )

    if match:

        value = int(match.group(1))

        if 0 <= value <= 100:

            return value


    return None


# ==========================================
# PROCESS VOICE COMMAND
# ==========================================

# ==========================================
# LOCK PC
# ==========================================

def lock_pc():
    print("Lock PC command detected.")
    laptop_speak("Locking the computer now.")

    # Lock Windows exactly like pressing Win + L.
    ctypes.windll.user32.LockWorkStation()

    # Give Windows a moment to start the lock process,
    # then terminate only this Python assistant.
    time.sleep(0.5)
    os._exit(0)


# ==========================================
# SHUTDOWN PC
# ==========================================

def shutdown_pc():
    print("Shutdown PC command detected.")
    laptop_speak("Shutting down the computer now.")

    # Shut down Windows immediately.
    subprocess.run(["shutdown", "/s", "/f", "/t", "0"])


# ==========================================
# RESTART PC
# ==========================================

def restart_pc():
    print("Restart PC command detected.")
    laptop_speak("Restarting the computer now.")

    # Restart Windows immediately.
    subprocess.run(["shutdown", "/r", "/f", "/t", "0"])


# ==========================================
# OPEN ANY WINDOWS FOLDER ON ANY DRIVE
# ==========================================

def normalize_folder_name(name):
    name = name.lower().strip().strip('"').strip("'")

    number_words = {
        "zero": "0", "one": "1", "two": "2", "three": "3",
        "four": "4", "five": "5", "six": "6", "seven": "7",
        "eight": "8", "nine": "9", "ten": "10"
    }

    words = [number_words.get(word, word) for word in name.split()]
    return " ".join(words).replace("-", " ").replace("_", " ").strip()


def folder_name_matches(requested, actual):
    requested = normalize_folder_name(requested)
    actual = normalize_folder_name(actual)

    if requested == actual:
        return True

    variations = {
        "tuitorial": "tutorial",
        "tutoriel": "tutorial",
        "tuterial": "tutorial",
        "tuturial": "tutorial",
    }

    req_words = [variations.get(w, w) for w in requested.split()]
    act_words = [variations.get(w, w) for w in actual.split()]

    return req_words == act_words


def get_windows_drives():
    """Return all available Windows drive roots such as C:\\, D:\\, E:\\."""
    import string

    drives = []

    for letter in string.ascii_uppercase:
        drive = f"{letter}:\\"
        if os.path.exists(drive):
            drives.append(drive)

    return drives


def open_folder(folder_name):
    requested = normalize_folder_name(folder_name)

    # Search every available drive.
    search_roots = get_windows_drives()

    matches = []
    seen = set()

    # Folders that can generate huge/unnecessary searches.
    excluded_directories = {
        "AppData",
        "System Volume Information",
        "$Recycle.Bin",
        "$WinREAgent",
        "node_modules",
        ".git",
        "__pycache__",
        "Windows",
        "Program Files",
        "Program Files (x86)",
        "ProgramData",
    }

    print(f"Searching all drives for folder: {folder_name}")

    for search_root in search_roots:
        try:
            for root, dirs, files in os.walk(search_root):
                # Skip protected/system folders to keep the search practical.
                dirs[:] = [
                    d for d in dirs
                    if d not in excluded_directories
                ]

                for directory in dirs:
                    if folder_name_matches(requested, directory):
                        full_path = os.path.join(root, directory)

                        if full_path not in seen:
                            matches.append(full_path)
                            seen.add(full_path)

                            if len(matches) >= 10:
                                break

                if len(matches) >= 10:
                    break

        except (PermissionError, OSError):
            # Some Windows folders/drives may not allow access.
            continue

        if len(matches) >= 10:
            break

    if not matches:
        print(f"Folder not found: {folder_name}")
        return False

    if len(matches) == 1:
        os.startfile(matches[0])
        print(f"Opened folder: {matches[0]}")
        laptop_speak("Folder opened successfully and I am ready for your next command.")
        return True

    print(f"Multiple folders matching '{folder_name}' were found:")
    for path in matches:
        print(path)

    # Preserve the current behavior: open the first match.
    os.startfile(matches[0])
    print(f"Opened first match: {matches[0]}")
    laptop_speak("Folder opened successfully and I am ready for your next command.")
    return True



# ==========================================
# PENDING FILE SELECTION
# ==========================================

# Stores duplicate file matches while the assistant waits
# for the user to say the folder name.
pending_file_matches = []
pending_file_name = ""


# ==========================================
# OPEN ANY FILE ON ANY DRIVE
# ==========================================

def normalize_file_name(name):
    """Normalize spoken/file names for easier voice matching."""
    name = name.lower().strip().strip('"').strip("'")

    number_words = {
        "zero": "0", "one": "1", "two": "2", "three": "3",
        "four": "4", "five": "5", "six": "6", "seven": "7",
        "eight": "8", "nine": "9", "ten": "10"
    }

    words = [number_words.get(word, word) for word in name.split()]
    return " ".join(words).replace("-", " ").replace("_", " ").strip()


def file_name_matches(requested, actual):
    """Match spoken file names with actual file names/stems."""
    requested = normalize_file_name(requested)
    actual = normalize_file_name(actual)

    if requested == actual:
        return True

    # Also allow the user to say the file name without its extension.
    actual_stem = normalize_file_name(os.path.splitext(actual)[0])
    if requested == actual_stem:
        return True

    return False


def open_file(file_name):
    global pending_file_matches, pending_file_name

    requested = normalize_file_name(file_name)

    search_roots = get_windows_drives()
    matches = []
    seen = set()

    excluded_directories = {
        "AppData",
        "System Volume Information",
        "$Recycle.Bin",
        "$WinREAgent",
        "node_modules",
        ".git",
        "__pycache__",
        "Windows",
        "Program Files",
        "Program Files (x86)",
        "ProgramData",
    }

    print(f"Searching all drives for file: {file_name}")

    for search_root in search_roots:
        try:
            for root, dirs, files in os.walk(search_root):
                dirs[:] = [
                    d for d in dirs
                    if d not in excluded_directories
                ]

                for current_file in files:
                    if file_name_matches(requested, current_file):
                        full_path = os.path.join(root, current_file)

                        if full_path not in seen:
                            matches.append(full_path)
                            seen.add(full_path)

                            if len(matches) >= 10:
                                break

                if len(matches) >= 10:
                    break

        except (PermissionError, OSError):
            continue

        if len(matches) >= 10:
            break

    if not matches:
        print(f"File not found: {file_name}")
        return False

    if len(matches) == 1:
        pending_file_matches = []
        pending_file_name = ""

        try:
            os.startfile(matches[0])
            print(f"Opened file: {matches[0]}")
            laptop_speak("File opened successfully and I am ready for your next command.")
        except Exception as e:
            print(f"Could not open file: {e}")
            laptop_speak("The command is wrong. Try again.")
            return False
        return True

    # More than one file has the same name.
    # Do NOT choose the first one. Wait for the folder name.
    pending_file_matches = matches
    pending_file_name = file_name

    print(f"Multiple files matching '{file_name}' were found:")
    for path in matches:
        print(f"  {path}")

    print("I found multiple files with that name.")
    print("Which folder do you want?")
    return True


def open_pending_file_from_folder(folder_name):
    """Open the pending duplicate file using the folder name spoken by the user."""
    global pending_file_matches, pending_file_name

    if not pending_file_matches:
        return False

    requested_folder = normalize_folder_name(folder_name)
    matching_files = []

    for path in pending_file_matches:
        parent_folder = os.path.basename(os.path.dirname(path))

        if folder_name_matches(requested_folder, parent_folder):
            matching_files.append(path)

    if len(matching_files) == 1:
        selected = matching_files[0]

        try:
            os.startfile(selected)
            print(f"Opened file: {selected}")
            laptop_speak("File opened successfully and I am ready for your next command.")
        except Exception as e:
            print(f"Could not open file: {e}")
            laptop_speak("The command is wrong. Try again.")

        pending_file_matches = []
        pending_file_name = ""
        return True

    if len(matching_files) > 1:
        print(f"More than one '{pending_file_name}' was found in a folder named '{folder_name}'.")
        print("Please say the more specific folder name.")
        return True

    print(f"I could not find '{pending_file_name}' inside a folder named '{folder_name}'.")
    print("Please say the folder name again.")
    laptop_speak("The command is wrong. Try again.")
    return True

# ==========================================
# UNIVERSAL SEARCH / TYPE-AND-ENTER COMMAND
# ==========================================

def type_and_enter_command(text):
    """Type a query/text into the currently focused field and press Enter.

    Works with the focused search box or text field in any app/website.
    NexaCore cannot reliably identify every app's search box, so the user
    should focus the desired field before speaking the command.
    """
    raw_command = text.strip().rstrip(".,!? ")
    command = raw_command.lower()

    # Preserve the existing explicit Google/YouTube search commands.
    explicit_web_prefixes = (
        "search google ", "search google for ", "google search ",
        "google search for ", "search youtube ", "search youtube for ",
        "youtube search ", "youtube search for ",
    )
    if command.startswith(explicit_web_prefixes):
        return False

    # Recognize natural spoken versions of the Enter key command.
    enter_suffixes = (
        " and press enter", " then press enter", " press enter",
        " hit enter", " and enter", " then enter", " enter",
        " press return", " hit return", " return",
    )
    suffix = next((s for s in enter_suffixes if command.endswith(s)), None)
    if not suffix:
        return False

    body = command[:-len(suffix)].strip()
    raw_body = raw_command[:-len(suffix)].strip()
    if body.startswith("search "):
        query = raw_body[len("search "):].strip()
        if query.lower().startswith("for "):
            query = query[4:].strip()
    elif body.startswith("type "):
        query = raw_body[len("type "):].strip()
    else:
        return False

    if not query:
        print("Please say what you want to search or type before saying Enter.")
        laptop_speak("The command is wrong. Try again.")
        return True

    try:
        # Type into the currently focused field; do not use Ctrl+A because
        # in a non-input window that could select an entire document/page.
        pyautogui.write(query, interval=0.01)
        time.sleep(0.15)
        pyautogui.press("enter")
        print("Typed and pressed Enter:", query)
        laptop_speak("Done. I am ready for your next command.")
    except Exception as e:
        print("Could not type and press Enter:", e)
        laptop_speak("The command is wrong. Try again.")
    return True


# ==========================================
# GOOGLE / YOUTUBE VOICE SEARCH
# ==========================================

def web_search_command(text):
    """Open a dynamic Google or YouTube search from a voice command."""

    youtube_prefixes = [
        "search youtube for ",
        "search youtube ",
        "youtube search for ",
        "youtube search ",
    ]

    google_prefixes = [
        "search google for ",
        "search google ",
        "google search for ",
        "google search ",
    ]

    for prefix in youtube_prefixes:
        if text.startswith(prefix):
            query = text[len(prefix):].strip()
            if query:
                url = "https://www.youtube.com/results?search_query=" + quote_plus(query)
                webbrowser.open(url)
                print("YouTube search opened for:", query)
                laptop_speak("YouTube search opened and I am ready for your next command.")
                return True
            return False

    for prefix in google_prefixes:
        if text.startswith(prefix):
            query = text[len(prefix):].strip()
            if query:
                url = "https://www.google.com/search?q=" + quote_plus(query)
                webbrowser.open(url)
                print("Google search opened for:", query)
                laptop_speak("Google search opened and I am ready for your next command.")
                return True
            return False

    return False


def open_website_command(text):
    """Open a website from a voice command beginning with "go to"."""

    prefix = "go to "

    if not text.startswith(prefix):
        return False

    target = text[len(prefix):].strip()

    if not target:
        print("Please say the website name after 'go to'.")
        laptop_speak("The command is wrong. Try again.")
        return True

    # Common website names that do not contain a domain extension.
    website_aliases = {
        "google": "https://www.google.com",
        "youtube": "https://www.youtube.com",
        "github": "https://github.com",
        "chatgpt": "https://chatgpt.com",
        "gmail": "https://mail.google.com",
        "linkedin": "https://www.linkedin.com",
        "instagram": "https://www.instagram.com",
        "facebook": "https://www.facebook.com",
        "reddit": "https://www.reddit.com",
        "wikipedia": "https://www.wikipedia.org",
        "amazon": "https://www.amazon.in",
        "stackoverflow": "https://stackoverflow.com",
        "geeksforgeeks": "https://www.geeksforgeeks.org",
        "leetcode": "https://leetcode.com",
        "kaggle": "https://www.kaggle.com",
        "canva": "https://www.canva.com",
        "netflix": "https://www.netflix.com",
        "spotify": "https://open.spotify.com",
        "openai": "https://openai.com",
    }

    if target in website_aliases:
        url = website_aliases[target]
    else:
        # For a domain spoken directly, such as
        # "go to stackoverflow.com", open it directly.
        domain = target

        if domain.startswith("http://") or domain.startswith("https://"):
            url = domain
        elif any(domain.endswith(extension) for extension in (
            ".com", ".org", ".net", ".in", ".co", ".io",
            ".ai", ".edu", ".gov", ".dev", ".app"
        )):
            url = "https://" + domain
        else:
            print(f"I don't recognize the website '{target}'. Say the domain name, for example 'go to example.com'.")
            laptop_speak("The command is wrong. Try again.")
            return True

    try:
        webbrowser.open(url)
        print("Website opened:", url)
        laptop_speak("Website opened and I am ready for your next command.")
    except Exception as e:
        print("Could not open website:", e)
        laptop_speak("The command is wrong. Try again.")

    return True


# ==========================================
# DICTATION MODE
# ==========================================

# When True, recognized speech is typed into the currently active
# Windows application instead of being treated as a normal command.
dictation_active = False


def start_dictation():
    global dictation_active

    dictation_active = True
    print("Dictation started. Speak normally. Say stop dictation to finish.")
    laptop_speak("Dictation started. I am ready for your next command.")


def stop_dictation():
    global dictation_active

    dictation_active = False
    print("Dictation stopped. Normal voice commands are active again.")
    laptop_speak("Dictation stopped. I am ready for your next command.")


def type_dictation_text(text):
    if not text:
        return

    try:
        # Add a space after each spoken chunk so consecutive chunks
        # become normal continuous text.
        pyautogui.write(text + " ", interval=0.01)
        print("Dictated:", text)
    except Exception as e:
        print("Could not type dictation text:", e)



# ==========================================
# CLOSE APPLICATIONS / CLOSE ALL RECENT TABS
# ==========================================

def _close_window_title(hwnd):
    """Return the title of a top-level Windows window."""
    length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)

    if length <= 0:
        return ""

    buffer = ctypes.create_unicode_buffer(length + 1)
    ctypes.windll.user32.GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value.strip()


def _close_window_class(hwnd):
    """Return the Windows class name of a top-level window."""
    buffer = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetClassNameW(hwnd, buffer, 256)
    return buffer.value


def _get_window_process_name(hwnd):
    """Return the executable name belonging to a Windows window."""
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    process_id = ctypes.c_ulong()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(process_id))

    if not process_id.value:
        return ""

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    handle = kernel32.OpenProcess(
        PROCESS_QUERY_LIMITED_INFORMATION,
        False,
        process_id.value
    )

    if not handle:
        return ""

    try:
        size = ctypes.c_ulong(1024)
        buffer = ctypes.create_unicode_buffer(size.value)

        if kernel32.QueryFullProcessImageNameW(
            handle,
            0,
            buffer,
            ctypes.byref(size)
        ):
            return os.path.basename(buffer.value).lower()

    except Exception:
        pass

    finally:
        kernel32.CloseHandle(handle)

    return ""


def _normalise_app_name(name):
    """Normalize a spoken application name for comparison."""
    name = name.lower().strip()
    name = name.replace("what's up", "whatsapp")
    name = name.replace("what s up", "whatsapp")
    name = name.replace("chat gpt", "chatgpt")
    name = name.replace("google chrome", "chrome")
    name = re.sub(r"[^a-z0-9]+", "", name)
    return name


def _app_matches_window(app_name, hwnd):
    """Check whether a visible window belongs to the requested application."""
    requested = _normalise_app_name(app_name)

    title = _normalise_app_name(_close_window_title(hwnd))
    process = _normalise_app_name(_get_window_process_name(hwnd))

    aliases = {
        "chrome": {"chrome", "googlechrome", "chromeexe"},
        "edge": {"edge", "msedge", "microsoftedge", "msedgeexe"},
        "firefox": {"firefox", "firefoxexe"},
        "whatsapp": {"whatsapp", "whatsappexe"},
        "notepad": {"notepad", "notepadexe"},
        "calculator": {"calculator", "windowscalculator", "calculatorappexe"},
        "camera": {"camera", "windowscamera", "windowscameraexe"},
        "outlook": {"outlook", "outlookexe", "microsoftoutlook"},
        "word": {"word", "winword", "winwordexe", "microsoftword"},
        "excel": {"excel", "excel", "microsoftexcel", "excelexe"},
        "powerpoint": {"powerpoint", "powerpnt", "powerpntexe", "microsoftpowerpoint"},
        "spotify": {"spotify", "spotifyexe"},
        "discord": {"discord", "discordexe"},
        "telegram": {"telegram", "telegramexe"},
        "teams": {"teams", "msteams", "msteamsexe", "microsoftteams"},
        "chatgpt": {"chatgpt", "chatgptdesktop", "chatgptappexe"},
        "copilot": {"copilot", "microsoftcopilot", "copilotappexe"},
        # Visual Studio Code runs as Code.exe; its window title often does not
        # contain the spoken abbreviation "VS Code".
        "vscode": {"vscode", "visualstudiocode", "code", "codeexe"},
        "visualstudiocode": {"vscode", "visualstudiocode", "code", "codeexe"},
        "code": {"vscode", "visualstudiocode", "code", "codeexe"},
    }

    candidates = aliases.get(requested, {requested})

    if process in candidates:
        return True

    # For unknown applications, use both process and window title.
    if requested and (requested in process or requested in title):
        return True

    return False


# ==========================================
# MAXIMIZE / MINIMIZE APPLICATION WINDOWS
# ==========================================

def _is_usable_app_window(hwnd):
    """Exclude the Windows shell and NexaCore's own floating orb."""
    user32 = ctypes.windll.user32
    excluded_classes = {
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "Progman",
        "WorkerW",
        "DV2ControlHost",
    }
    title = _close_window_title(hwnd)
    class_name = _close_window_class(hwnd)
    if not user32.IsWindowVisible(hwnd):
        return False
    if hwnd == user32.GetShellWindow():
        return False
    if class_name in excluded_classes:
        return False
    if not title or title == "NexaCore Orb":
        return False
    return True


def _find_application_windows(app_name):
    """Find visible top-level windows matching an application name."""
    user32 = ctypes.windll.user32
    windows = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(
        ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p
    )

    def callback(hwnd, lparam):
        try:
            if _is_usable_app_window(hwnd) and _app_matches_window(app_name, hwnd):
                windows.append(hwnd)
        except Exception as e:
            print("Could not inspect window:", e)
        return True

    user32.EnumWindows(EnumWindowsProc(callback), 0)
    return windows


def _change_window_state(action, app_name=None):
    """Maximize/minimize a named app, or the current foreground window."""
    user32 = ctypes.windll.user32
    SW_MINIMIZE = 6
    SW_MAXIMIZE = 3
    SW_RESTORE = 9

    if app_name is None:
        hwnd = user32.GetForegroundWindow()
        if not hwnd or not _is_usable_app_window(hwnd):
            laptop_speak("I could not identify the current application window. I am ready for your next command.")
            return False
        windows = [hwnd]
        target_label = _close_window_title(hwnd) or "the current window"
    else:
        windows = _find_application_windows(app_name)
        target_label = app_name

    if not windows:
        laptop_speak(f"I could not find an open window for {target_label}. I am ready for your next command.")
        return False

    if action == "maximize":
        # Restore first so minimized windows can be maximized reliably.
        for hwnd in windows:
            try:
                user32.ShowWindow(hwnd, SW_RESTORE)
                user32.ShowWindow(hwnd, SW_MAXIMIZE)
            except Exception as e:
                print("Could not maximize window:", e)
        verb = "maximized"
    else:
        for hwnd in windows:
            try:
                user32.ShowWindow(hwnd, SW_MINIMIZE)
            except Exception as e:
                print("Could not minimize window:", e)
        verb = "minimized"

    print(f"{action.title()} command: {len(windows)} window(s) for {target_label}.")
    laptop_speak(f"{target_label} {verb}. I am ready for your next command.")
    return True


def maximize_application(app_name=None):
    return _change_window_state("maximize", app_name)


def minimize_application(app_name=None):
    return _change_window_state("minimize", app_name)


def close_chrome_completely():
    """Completely close Google Chrome, including every Chrome tab/window."""

    print("Close Chrome command detected.")

    try:
        result = subprocess.run(
            ["taskkill", "/F", "/T", "/IM", "chrome.exe"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore"
        )

        output = (result.stdout + "\n" + result.stderr).strip()
        print(output)

        if result.returncode == 0:
            laptop_speak(
                "Chrome and all of its tabs are closed. I am ready for your next command."
            )
            return True

        if "not found" in output.lower() or "no instance" in output.lower():
            laptop_speak("Chrome is not open. I am ready for your next command.")
            return True

        laptop_speak("I could not close Chrome. Try again.")
        return False

    except Exception as e:
        print("Could not close Chrome:", e)
        laptop_speak("I could not close Chrome. Try again.")
        return False


def close_application_completely(app_name):
    """Close all visible windows belonging to the requested application.

    Chrome is handled separately because one Chrome process tree can contain
    many internal tabs/windows. Other applications are closed by sending a
    normal WM_CLOSE to every matching top-level window, so the application can
    perform its normal shutdown/save handling.
    """

    requested = _normalise_app_name(app_name)

    if requested in {"chrome", "googlechrome"}:
        return close_chrome_completely()

    print("Close application command detected:", app_name)

    user32 = ctypes.windll.user32
    WM_CLOSE = 0x0010

    excluded_classes = {
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "Progman",
        "WorkerW",
        "DV2ControlHost",
    }

    excluded_titles = {
        "NexaCore Orb",
    }

    windows = []

    EnumWindowsProc = ctypes.WINFUNCTYPE(
        ctypes.c_bool,
        ctypes.c_void_p,
        ctypes.c_void_p
    )

    def callback(hwnd, lparam):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True

            if hwnd == user32.GetShellWindow():
                return True

            class_name = _close_window_class(hwnd)
            title = _close_window_title(hwnd)

            if class_name in excluded_classes:
                return True

            if title in excluded_titles or not title:
                return True

            if _app_matches_window(app_name, hwnd):
                windows.append(hwnd)

        except Exception as e:
            print("Could not inspect window:", e)

        return True

    user32.EnumWindows(EnumWindowsProc(callback), 0)

    closed_count = 0

    for hwnd in windows:
        try:
            user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            closed_count += 1
        except Exception as e:
            print("Could not close application window:", e)

    print(
        "Windows asked to close for",
        app_name,
        ":",
        closed_count
    )

    if closed_count == 0:
        laptop_speak(
            f"{app_name} is not currently open. I am ready for your next command."
        )
        return False

    laptop_speak(
        f"{app_name} and all of its open windows are closed. I am ready for your next command."
    )
    return True


def close_all_recent_tabs():
    """Close all currently open application windows shown on the taskbar."""

    print("Close all recent tabs command detected.")

    user32 = ctypes.windll.user32
    WM_CLOSE = 0x0010

    excluded_classes = {
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "Progman",
        "WorkerW",
        "DV2ControlHost",
    }

    excluded_titles = {
        "NexaCore Orb",
    }

    windows = []

    EnumWindowsProc = ctypes.WINFUNCTYPE(
        ctypes.c_bool,
        ctypes.c_void_p,
        ctypes.c_void_p
    )

    def callback(hwnd, lparam):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True

            if hwnd == user32.GetShellWindow():
                return True

            class_name = _close_window_class(hwnd)
            title = _close_window_title(hwnd)

            if class_name in excluded_classes:
                return True

            if title in excluded_titles or not title:
                return True

            windows.append(hwnd)

        except Exception as e:
            print("Could not inspect window:", e)

        return True

    user32.EnumWindows(EnumWindowsProc(callback), 0)

    closed_count = 0

    for hwnd in windows:
        try:
            user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
            closed_count += 1
        except Exception as e:
            print("Could not close window:", e)

    print("Windows asked to close:", closed_count)

    if closed_count == 0:
        laptop_speak("There are no recent tabs to close. I am ready for your next command.")
    else:
        laptop_speak(
            f"Closed {closed_count} recent application windows. I am ready for your next command."
        )


def process_command(text):
    # Keep the original transcription for free-form typing commands, while
    # normalizing a separate value for command matching.
    original_text = text.strip().rstrip(".,!?")
    text = original_text.lower().strip().rstrip(".,!?")

    # ======================================
    # CLOSE CHROME / CLOSE ALL RECENT TABS
    # ======================================

    if text in [
        "close chrome",
        "close google chrome",
    ]:
        close_chrome_completely()
        return

    if text in [
        "close all recent tabs",
        "close recent tabs",
        "close all tabs",
        "close all windows",
        "close all apps",
        "close all applications",
    ]:
        close_all_recent_tabs()
        return

    # Close any specific application, not just Chrome.
    # Examples: close WhatsApp, close Edge, close Notepad, close Spotify.
    if text.startswith("close "):
        app_to_close = text[6:].strip()

        if app_to_close:
            close_application_completely(app_to_close)
            return

    # ======================================
    # MAXIMIZE / MINIMIZE APPLICATION WINDOWS
    # ======================================

    # Commands for the currently focused application window.
    if text in {
        "maximize current window", "maximize this window", "maximize window",
        "maximize current app", "maximize this app",
    }:
        maximize_application()
        return

    if text in {
        "minimize current window", "minimize this window", "minimize window",
        "minimize current app", "minimize this app",
    }:
        minimize_application()
        return

    # Optional all-window variants, excluding NexaCore and Windows shell.
    if text in {"maximize all windows", "maximize all applications", "maximize all apps"}:
        user32 = ctypes.windll.user32
        SW_RESTORE, SW_MAXIMIZE = 9, 3
        windows = []
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def maximize_all_callback(hwnd, lparam):
            try:
                if _is_usable_app_window(hwnd):
                    windows.append(hwnd)
            except Exception as e:
                print("Could not inspect window:", e)
            return True
        user32.EnumWindows(EnumWindowsProc(maximize_all_callback), 0)
        for hwnd in windows:
            user32.ShowWindow(hwnd, SW_RESTORE)
            user32.ShowWindow(hwnd, SW_MAXIMIZE)
        laptop_speak(f"Maximized {len(windows)} application windows. I am ready for your next command." if windows else "I could not find any open application windows.")
        return

    if text in {"minimize all windows", "minimize all applications", "minimize all apps"}:
        user32 = ctypes.windll.user32
        SW_MINIMIZE = 6
        windows = []
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def minimize_all_callback(hwnd, lparam):
            try:
                if _is_usable_app_window(hwnd):
                    windows.append(hwnd)
            except Exception as e:
                print("Could not inspect window:", e)
            return True
        user32.EnumWindows(EnumWindowsProc(minimize_all_callback), 0)
        for hwnd in windows:
            user32.ShowWindow(hwnd, SW_MINIMIZE)
        laptop_speak(f"Minimized {len(windows)} application windows. I am ready for your next command." if windows else "I could not find any open application windows.")
        return

    # Named application commands: maximize Chrome, minimize WhatsApp, etc.
    for action in ("maximize", "minimize"):
        prefix = action + " "
        if text.startswith(prefix):
            app_to_change = text[len(prefix):].strip()
            if app_to_change:
                if action == "maximize":
                    maximize_application(app_to_change)
                else:
                    minimize_application(app_to_change)
                return

    # ======================================
    # DICTATION CONTROL
    # ======================================

    if text in [
        "start dictation",
        "dictation on",
        "start typing",
    ]:
        start_dictation()
        return

    if text in [
        "stop dictation",
        "dictation off",
        "stop typing",
    ]:
        stop_dictation()
        return

    # ======================================
    # UNIVERSAL SEARCH / TYPE + ENTER
    # ======================================

    if type_and_enter_command(original_text):
        return

    # ======================================
    # GOOGLE / YOUTUBE SEARCH
    # ======================================

    if web_search_command(text):
        return

    # ======================================
    # OPEN WEBSITE WITH "GO TO"
    # ======================================

    if open_website_command(text):
        return

    # If the previous command found duplicate files, the next voice
    # command is treated as the folder name the user wants.
    if pending_file_matches:
        folder_choice = text

        # Allow phrases such as "open Projects" as the answer too.
        if folder_choice.startswith("open "):
            folder_choice = folder_choice[5:].strip()

        if folder_choice:
            open_pending_file_from_folder(folder_choice)
            return

    # ======================================
    # OPEN COMMON WINDOWS FOLDERS
    # ======================================

    common_folder_commands = {
        "open desktop": "shell:Desktop",
        "open my desktop": "shell:Desktop",
        "desktop": "shell:Desktop",

        "open documents": "shell:Personal",
        "open my documents": "shell:Personal",
        "documents": "shell:Personal",

        "open downloads": "shell:Downloads",
        "open my downloads": "shell:Downloads",
        "downloads": "shell:Downloads",

        "open pictures": "shell:My Pictures",
        "open my pictures": "shell:My Pictures",
        "pictures": "shell:My Pictures",

        "open videos": "shell:My Video",
        "open my videos": "shell:My Video",
        "videos": "shell:My Video",

        "open music": "shell:My Music",
        "open my music": "shell:My Music",
        "music": "shell:My Music",
    }

    if text in common_folder_commands:
        try:
            os.startfile(common_folder_commands[text])
            print(f"Opened Windows folder: {common_folder_commands[text]}")
            laptop_speak("Windows folder opened and I am ready for your next command.")
        except Exception as e:
            print(f"Could not open Windows folder: {e}")
            laptop_speak("The command is wrong. Try again.")
        return

    # ======================================
    # OPEN ANY FILE ON ANY DRIVE
    # ======================================
    # OPEN FOLDER / FILE
    # ======================================

    # A folder is searched only when the command explicitly ends with
    # "folder". A file is searched only when the command explicitly ends
    # with "file". Plain "open xyz" remains an application command.

    if text.startswith("open ") and text.endswith(" folder"):
        requested_folder = text[5:-7].strip()
        if requested_folder:
            if open_folder(requested_folder):
                return
            laptop_speak("The command is wrong. Try again.")
            return

    if text.startswith("open ") and text.endswith(" file"):
        requested_file = text[5:-5].strip()
        if requested_file:
            if open_file(requested_file):
                return
            laptop_speak("The command is wrong. Try again.")
            return

    # Remove spaces and trailing punctuation

    text = text.lower().strip().rstrip(".,!?")

    if not text:

        return


    print()

    print(
        "You said:",
        text
    )


    # ======================================
    # LOCK PC
    # ======================================

    if text in [
        "lock pc",
        "lock computer",
        "lock my pc",
        "lock my computer",
        "lock screen"
    ]:
        lock_pc()
        return



    # ======================================
    # SHUTDOWN PC
    # ======================================

    if text in [
        "shutdown pc",
        "shut down pc",
        "shutdown computer",
        "shut down computer"
    ]:
        shutdown_pc()
        return


    # ======================================
    # RESTART PC
    # ======================================

    if text in [
        "restart pc",
        "restart computer",
        "reboot pc",
        "reboot computer"
    ]:
        restart_pc()
        return


    # ======================================
    # VOLUME CONTROL
    # ======================================

    # MUTE
    if text in [
        "mute",
        "mute volume",
        "neut",
        "mut"
    ]:

        mute_volume()

        return


    # UNMUTE
    if text in [
        "unmute",
        "unmute volume",
        "un muted",
        "unmuted"
    ]:

        unmute_volume()

        return


    # INCREASE VOLUME
    if text in [
        "increase volume",
        "increase the volume",
        "volume up",
        "turn volume up",
        "turn up volume",
        "raise volume",
        "raise the volume"
    ]:

        change_volume(10)

        return


    # DECREASE VOLUME
    if text in [
        "decrease volume",
        "decrease the volume",
        "volume down",
        "turn volume down",
        "turn down volume",
        "lower volume",
        "lower the volume"
    ]:

        change_volume(-10)

        return


    # CURRENT VOLUME
    if text in [
        "volume",
        "current volume",
        "volume level",
        "what is the volume",
        "what's the volume",
        "check volume"
    ]:

        current_volume = get_volume()
        print(
            "Current volume:",
            current_volume,
            "%"
        )
        laptop_speak(f"The current volume is {current_volume} percent. I am ready for your next command.")

        return


    # SET VOLUME TO A NUMBER
    volume_value = extract_volume_number(text)

    if volume_value is not None:

        set_volume(volume_value)

        return



    # ======================================
    # BRIGHTNESS CONTROL
    # ======================================

    # INCREASE BRIGHTNESS
    if text in [
        "increase brightness",
        "increase the brightness",
        "brightness up",
        "turn brightness up",
        "turn up brightness",
        "raise brightness",
        "raise the brightness"
    ]:

        change_brightness(10)

        return


    # DECREASE BRIGHTNESS
    if text in [
        "decrease brightness",
        "decrease the brightness",
        "brightness down",
        "turn brightness down",
        "turn down brightness",
        "lower brightness",
        "lower the brightness"
    ]:

        change_brightness(-10)

        return


    # CURRENT BRIGHTNESS
    if text in [
        "brightness",
        "current brightness",
        "brightness level",
        "what is the brightness",
        "what's the brightness",
        "check brightness"
    ]:

        current = get_brightness()

        if current is not None:
            print("Current brightness:", current, "%")
            laptop_speak(f"The current brightness is {current} percent. I am ready for your next command.")

        return


    # SET BRIGHTNESS TO A NUMBER
    brightness_value = extract_brightness_number(text)

    if brightness_value is not None:

        set_brightness(brightness_value)

        return


    # ======================================
    # SPOTIFY + YOUTUBE MEDIA CONTROLS
    # ======================================

    media_service = None
    media_text = text

    # Optional explicit service prefix.
    # Examples: "spotify play music", "youtube next song"
    if text.startswith("spotify "):

        media_service = "spotify"
        media_text = text[8:].strip()

    elif text.startswith("youtube "):

        media_service = "youtube"
        media_text = text[8:].strip()


    # PLAY MUSIC
    if media_text == "play music":

        media_play(media_service)

        return


    # PAUSE MUSIC
    if media_text == "pause music":

        media_pause(media_service)

        return


    # NEXT SONG
    if media_text == "next song":

        media_next(media_service)

        return


    # PREVIOUS SONG
    if media_text == "previous song":

        media_previous(media_service)

        return


    # STOP MUSIC
    if media_text == "stop music":

        media_stop(media_service)

        return


    # ======================================
    # SCREENSHOT COMMAND
    # ======================================

    if text in [

        "take screenshot",

        "take a screenshot",

        "screenshot"

    ]:

        print("Screenshot command detected.")

        take_screenshot()

        return


    # ======================================
    # WHATSAPP SPECIAL HANDLING
    # ======================================

    whatsapp_words = [

        "whatsapp",

        "what's up",

        "whats up"

    ]

    whatsapp_detected = False


    # Just "WhatsApp"

    if text in whatsapp_words:

        whatsapp_detected = True


    # "Open WhatsApp"

    elif text.startswith("open "):

        app_name = text[5:].strip()

        if app_name in whatsapp_words:

            whatsapp_detected = True


    # "Launch WhatsApp"

    elif text.startswith("launch "):

        app_name = text[7:].strip()

        if app_name in whatsapp_words:

            whatsapp_detected = True


    # "Start WhatsApp"

    elif text.startswith("start "):

        app_name = text[6:].strip()

        if app_name in whatsapp_words:

            whatsapp_detected = True


    if whatsapp_detected:

        print(
            "WhatsApp command detected."
        )

        open_application("whatsapp")

        return


    # ======================================
    # CHATGPT SPECIAL HANDLING
    # ======================================

    chatgpt_words = [

        "chatgpt",

        "chat gpt",

        "charge gpt",

        "chat git cmd",

        "chat adobe",

        "chat git release"

    ]

    chatgpt_detected = False


    # Just "ChatGPT"

    if text in chatgpt_words:

        chatgpt_detected = True


    # "Open ChatGPT"

    elif text.startswith("open "):

        app_name = text[5:].strip()

        if app_name in chatgpt_words:

            chatgpt_detected = True


    # "Launch ChatGPT"

    elif text.startswith("launch "):

        app_name = text[7:].strip()

        if app_name in chatgpt_words:

            chatgpt_detected = True


    # "Start ChatGPT"

    elif text.startswith("start "):

        app_name = text[6:].strip()

        if app_name in chatgpt_words:

            chatgpt_detected = True


    if chatgpt_detected:

        print(
            "ChatGPT command detected."
        )

        open_application("chatgpt")

        return

    # ======================================
    # CLAUDE SPECIAL HANDLING
    # ======================================

    claude_words = [
       "claude",
       "cloud"
    ]

    claude_detected = False


    # Just "Claude" / "Cloud"

    if text in claude_words:

        claude_detected = True


    # "Open Claude" / "Open Cloud"

    elif text.startswith("open "):

        app_name = text[5:].strip()

        if app_name in claude_words:

            claude_detected = True


    # "Launch Claude" / "Launch Cloud"

        elif text.startswith("launch "):

            app_name = text[7:].strip()

        if app_name in claude_words:

            claude_detected = True


    # "Start Claude" / "Start Cloud"

    elif text.startswith("start "):

        app_name = text[6:].strip()

        if app_name in claude_words:

            claude_detected = True


    if claude_detected:

        print(
            "Claude command detected."
        )

        open_application("claude")

        return


    # ======================================
    # SPOTIFY SPECIAL HANDLING
    # ======================================

    spotify_words = [

        "spotify"

    ]

    spotify_detected = False


    # Just "Spotify"

    if text in spotify_words:

        spotify_detected = True


    # "Open Spotify"

    elif text.startswith("open "):

        app_name = text[5:].strip()

        if app_name in spotify_words:

            spotify_detected = True


    # "Launch Spotify"

    elif text.startswith("launch "):

        app_name = text[7:].strip()

        if app_name in spotify_words:

            spotify_detected = True


    # "Start Spotify"

    elif text.startswith("start "):

        app_name = text[6:].strip()

        if app_name in spotify_words:

            spotify_detected = True


    if spotify_detected:

        print(
            "Spotify command detected."
        )

        open_application("spotify")

        return


    # ======================================
    # LINKEDIN SPECIAL HANDLING
    # ======================================

    linkedin_words = [

        "linkedin",

        "linked in",

        "link link",

        "linkin",

        "linking",

        "link"

    ]

    linkedin_detected = False


    # Just "LinkedIn"

    if text in linkedin_words:

        linkedin_detected = True


    # "Open LinkedIn"

    elif text.startswith("open "):

        app_name = text[5:].strip()

        if app_name in linkedin_words:

            linkedin_detected = True


    # "Launch LinkedIn"

    elif text.startswith("launch "):

        app_name = text[7:].strip()

        if app_name in linkedin_words:

            linkedin_detected = True


    # "Start LinkedIn"

    elif text.startswith("start "):

        app_name = text[6:].strip()

        if app_name in linkedin_words:

            linkedin_detected = True


    if linkedin_detected:

        open_linkedin()

        return


    # ======================================
    # OPEN APPLICATION
    # ======================================

    if text.startswith("open "):

        app_name = text[5:].strip()

        if app_name:

            print(
                "Application:",
                app_name
            )

            open_application(app_name)

        return


    # ======================================
    # LAUNCH APPLICATION
    # ======================================

    if text.startswith("launch "):

        app_name = text[7:].strip()

        if app_name:

            print(
                "Application:",
                app_name
            )

            open_application(app_name)

        return


    # ======================================
    # START APPLICATION
    # ======================================

    if text.startswith("start "):

        app_name = text[6:].strip()

        if app_name:

            print(
                "Application:",
                app_name
            )

            open_application(app_name)

        return


    # ======================================
    # APPLICATION NAME ALONE
    # ======================================

    print(
        "Treating command as application name."
    )

    open_application(text)


# ==========================================
# VOICE COMMAND SYSTEM
# ==========================================

print()
print("========================================")
print("        VOICE COMMAND SYSTEM")
print("========================================")

print()

print(
    "Applications available:",
    len(applications)
)

print()

print("You can say:")

print()
print("  Volume 50")
print("  Set volume to 70")
print("  Volume 80 percent")
print("  Increase volume")
print("  Decrease volume")
print("  Volume up")
print("  Volume down")
print("  Mute")
print("  Unmute")

print("  Chrome")
print("  Open Chrome")

print()

print("  Calculator")
print("  Open Calculator")

print()

print("  Notepad")
print("  Open Notepad")

print()

print("  Word")
print("  Open Word")

print()

print("  Excel")
print("  Open Excel")

print()

print("  PowerPoint")
print("  Open PowerPoint")

print()

print("  WhatsApp")
print("  What's up")
print("  Open WhatsApp")
print("  Open What's up")

print()

print("  Take screenshot")
print("  Take a screenshot")
print("  Screenshot")

print()

print("  Brightness")
print("  Increase brightness")
print("  Decrease brightness")
print("  Set brightness 70")

print()

print("  ChatGPT")
print("  Chat GPT")
print("  Open ChatGPT")

print()

print("  Spotify")
print("  Open Spotify")

print()

print("  LinkedIn")
print("  Open LinkedIn")

print()

print("  Lock PC")
print("  Lock computer")
print("  Lock screen")
print("  Open any folder (example: open projects)")

print("  Shutdown PC")
print("  Restart PC")

print()
print("  Start dictation")
print("  Stop dictation")

print()

print("Press Ctrl+C to stop.")

print()


# ==========================================
# START MICROPHONE
# ==========================================

print("Whisper small.en is ready.")

# Model is loaded and the voice system is ready.
# Show the orb at the exact point where the activation message starts.
orb.set_visible(True)

laptop_speak(
    "NexaCore activated and I am ready for your command."
)

print("Listening...")

SAMPLE_RATE = 16000


# ==========================================
# VOICE DETECTION SETTINGS
# ==========================================

# Minimum RMS energy required to consider
# that the user has started speaking.

VOICE_THRESHOLD = 500


# Amount of silence required after speech
# before recording stops.

SILENCE_DURATION = 0.45


# Maximum time allowed for one command.

MAX_RECORD_SECONDS = 5


# Small amount of audio kept before speech
# begins so the first sound is not lost.

PRE_ROLL_SECONDS = 0.2


# Microphone block size.

BLOCK_SIZE = 800


# Number of blocks to keep before speech.

PRE_ROLL_CHUNKS = max(
    1,
    int(PRE_ROLL_SECONDS * SAMPLE_RATE / BLOCK_SIZE)
)


# ==========================================
# START MICROPHONE STREAM
# ==========================================

with sd.RawInputStream(

    samplerate=SAMPLE_RATE,

    blocksize=BLOCK_SIZE,

    dtype="int16",

    channels=1,

    callback=audio_callback

):

    while True:

        # ----------------------------------
        # WAIT FOR USER TO START SPEAKING
        # ----------------------------------

        audio_chunks = []

        speaking_started = False

        silence_start = None

        start_time = None

        pre_roll = []


        print()
        print("Waiting for voice...")
        orb.set_state("idle")


        while not speaking_started:

            chunk = audio_queue.get()


            # Keep a small amount of previous audio

            pre_roll.append(chunk)

            if len(pre_roll) > PRE_ROLL_CHUNKS:

                pre_roll.pop(0)


            # Convert chunk to int16

            audio_int16 = np.frombuffer(

                chunk,

                dtype="int16"

            )


            # Calculate RMS volume

            if len(audio_int16) > 0:

                rms = np.sqrt(
                    np.mean(
                        audio_int16.astype(
                            np.float32
                        ) ** 2
                    )
                )

            else:

                rms = 0


            # ----------------------------------
            # VOICE DETECTED
            # ----------------------------------

            if rms > VOICE_THRESHOLD:

                speaking_started = True

                start_time = time.time()

                audio_chunks = pre_roll.copy()

                print("Voice detected.")
                orb.set_state("listening")

                break


        # --------------------------------------
        # RECORD WHILE USER IS SPEAKING
        # --------------------------------------

        while speaking_started:

            chunk = audio_queue.get()

            audio_chunks.append(chunk)


            # Convert current chunk

            audio_int16 = np.frombuffer(

                chunk,

                dtype="int16"

            )


            # Calculate RMS

            if len(audio_int16) > 0:

                rms = np.sqrt(
                    np.mean(
                        audio_int16.astype(
                            np.float32
                        ) ** 2
                    )
                )

            else:

                rms = 0


            # ----------------------------------
            # CHECK SILENCE
            # ----------------------------------

            if rms < VOICE_THRESHOLD:

                if silence_start is None:

                    silence_start = time.time()

                elif (
                    time.time() - silence_start
                    >= SILENCE_DURATION
                ):

                    print(
                        "Speech ended."
                    )

                    break

            else:

                silence_start = None


            # ----------------------------------
            # MAXIMUM RECORDING TIME
            # ----------------------------------

            if (
                time.time() - start_time
                >= MAX_RECORD_SECONDS
            ):

                print(
                    "Maximum recording time reached."
                )

                break


        # --------------------------------------
        # COMBINE AUDIO
        # --------------------------------------

        audio_bytes = b"".join(
            audio_chunks
        )


        # --------------------------------------
        # CONVERT TO NUMPY
        # --------------------------------------

        audio_int16 = np.frombuffer(

            audio_bytes,

            dtype="int16"

        )


        audio_float32 = (

            audio_int16.astype(
                "float32"
            )

            / 32768.0

        )


        # --------------------------------------
        # WHISPER TURBO TRANSCRIPTION
        # --------------------------------------

        print("Transcribing...")
        orb.set_state("thinking")


        segments, info = model.transcribe(

            audio_float32,

            language="en",

            # CHANGED:
            # 5 -> 1
            # This reduces decoding work
            # and makes command recognition faster.

            beam_size=1,

            best_of=1,

            temperature=0,

            vad_filter=True,

            without_timestamps=True,

            condition_on_previous_text=False

        )


        # --------------------------------------
        # GET TEXT
        # --------------------------------------

        text = " ".join(

            segment.text.strip()

            for segment in segments

            if segment.text.strip()

        ).strip()


        # --------------------------------------
        # DICTATION MODE / NORMAL COMMAND MODE
        # --------------------------------------

        if text:

            # Keep the original transcription for dictation so the
            # typed text keeps Whisper's capitalization where available.
            command_text = text.lower().strip().rstrip(".,!?")

            if dictation_active:

                # Stop dictation when the user explicitly says so.
                if command_text in [
                    "stop dictation",
                    "dictation off",
                    "stop typing",
                ]:
                    stop_dictation()
                else:
                    type_dictation_text(text)

            else:

                process_command(text)