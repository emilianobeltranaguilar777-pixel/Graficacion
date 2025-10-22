#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")  # fuerza XWayland si no hay plugin wayland


import argparse
import cv2
import numpy as np
import time
import os
import platform
from collections import deque

# -------------------- Config --------------------
LOW_HSV = np.array([100, 120, 60], dtype=np.uint8)   # azul por defecto
HIGH_HSV = np.array([140, 255, 255], dtype=np.uint8)

PALETTE = {
    "rojo": (0, 0, 255),
    "azul": (255, 0, 0),
    "morado": (200, 60, 200),
    "amarillo": (0, 255, 255),
    "verde": (0, 200, 0),
    "rosa": (255, 80, 200),
    "naranja": (0, 140, 255),
    "negro": (0, 0, 0),
    "blanco": (255, 255, 255),
}
PALETTE_RECTS = {
    "rojo": (10, 10, 60, 60),
    "azul": (80, 10, 60, 60),
    "morado": (150, 10, 60, 60),
    "amarillo": (220, 10, 60, 60),
    "verde": (290, 10, 60, 60),
    "rosa": (360, 10, 60, 60),
    "naranja": (430, 10, 60, 60),
    "negro": (500, 10, 60, 60),
    "blanco": (570, 10, 60, 60),
}

HUD_HEIGHT = 90
UMBRAL_DISTANCIA = 50
DEFAULT_BRUSH = 5
MAX_BRUSH = 40

# -------------------- Utils --------------------
def now_ts() -> str:
    return time.strftime("%Y%m%d-%H%M%S")

class FPS:
    def __init__(self, avg_over: int = 30):
        self.times = deque(maxlen=avg_over)
        self.last = None
    def tick(self):
        t = time.time()
        if self.last is not None:
            self.times.append(t - self.last)
        self.last = t
    def value(self) -> float:
        if not self.times:
            return 0.0
        return 1.0 / (sum(self.times) / len(self.times))

class EMA:
    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self.prev = None
    def reset(self):
        self.prev = None
    def update(self, pt):
        if self.prev is None:
            self.prev = np.array(pt, dtype=np.float32)
        else:
            self.prev = self.alpha * np.array(pt, dtype=np.float32) + (1 - self.alpha) * self.prev
        return tuple(self.prev.astype(int))

# -------------------- HUD --------------------
def draw_hud(frame, current_color_name: str, brush: int, mode: str, fps: float):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (w, HUD_HEIGHT), (30, 30, 30), -1)
    frame[:] = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)

    idx = 1
    for name, (x, y, ww, hh) in PALETTE_RECTS.items():
        cv2.rectangle(frame, (x, y), (x+ww, y+hh), PALETTE[name], -1)
        cv2.rectangle(frame, (x, y), (x+ww, y+hh), (255,255,255), 2)
        cv2.putText(frame, str(idx), (x+ww-18, y+hh-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        if name == current_color_name:
            cv2.rectangle(frame, (x-3, y-3), (x+ww+3, y+hh+3), (255,255,255), 2)
        idx += 1

    base_y = 80
    cv2.putText(frame, f"Color: {current_color_name}", (10, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(frame, f"Pincel: {brush}px", (190, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(frame, f"Modo: {mode}", (320, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (520, base_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    help_x = max(10, w - 650)
    cv2.putText(frame, "Click o [1-9] color | [A] Auto-cal | [S] Guardar | [C] Limpiar | [ESC] Salir", (help_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230,230,230), 2)
    cv2.putText(frame, "Grosor: +/- | Goma: E | Cambia cam: --camera-index", (help_x, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230,230,230), 2)

# -------------------- Vision --------------------
def detect_pointer(hsv, low, high):
    mask = cv2.inRange(hsv, low, high)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.GaussianBlur(mask, (7,7), 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, 0, mask
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 150:
        return None, 0, mask
    (x, y), radius = cv2.minEnclosingCircle(c)
    M = cv2.moments(c)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"]); cy = int(M["m01"] / M["m00"])
    else:
        cx, cy = int(x), int(y)
    return (cx, cy), int(radius), mask

def inside_palette(pt):
    if pt is None:
        return None
    x, y = pt
    for name, (rx, ry, rw, rh) in PALETTE_RECTS.items():
        if rx <= x <= rx+rw and ry <= y <= ry+rh:
            return name
    return None

def auto_calibrate(hsv, roi_box=(0.45, 0.35, 0.1, 0.1)):
    h, w = hsv.shape[:2]
    rx = int(roi_box[0] * w); ry = int(roi_box[1] * h)
    rw = int(roi_box[2] * w); rh = int(roi_box[3] * h)
    roi = hsv[ry:ry+rh, rx:rx+rw]
    if roi.size == 0:
        return None, None
    mask = (roi[...,1] > 60) & (roi[...,2] > 60)
    if mask.sum() < 20:
        return None, None
    sel = roi[mask]
    mean = sel.mean(axis=0); std = sel.std(axis=0)
    low = np.clip(mean - 2.0*std - np.array([10, 30, 30]), [0,0,0], [179,255,255]).astype(np.uint8)
    high = np.clip(mean + 2.0*std + np.array([10, 30, 30]), [0,0,0], [179,255,255]).astype(np.uint8)
    return low, high

# -------------------- Cámara robusta --------------------
def backend_constant(name: str) -> int:
    name = name.lower()
    mapping = {
        'any': cv2.CAP_ANY,
        'v4l2': getattr(cv2, 'CAP_V4L2', cv2.CAP_ANY),
        'dshow': getattr(cv2, 'CAP_DSHOW', cv2.CAP_ANY),
        'avfoundation': getattr(cv2, 'CAP_AVFOUNDATION', cv2.CAP_ANY),
        'gstreamer': getattr(cv2, 'CAP_GSTREAMER', cv2.CAP_ANY),
    }
    return mapping.get(name, cv2.CAP_ANY)

def default_backend_for_os() -> int:
    sys = platform.system().lower()
    if 'linux' in sys:   return getattr(cv2, 'CAP_V4L2', cv2.CAP_ANY)
    if 'darwin' in sys:  return getattr(cv2, 'CAP_AVFOUNDATION', cv2.CAP_ANY)
    if 'windows' in sys: return getattr(cv2, 'CAP_DSHOW', cv2.CAP_ANY)
    return cv2.CAP_ANY

def try_open(idx: int, backend: int):
    cap = cv2.VideoCapture(idx, backend)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        return None
    return cap

def list_cameras(max_index: int = 10, backends=None):
    if backends is None:
        backends = [default_backend_for_os(), cv2.CAP_ANY]
    found = []
    for b in backends:
        for i in range(max_index+1):
            cap = cv2.VideoCapture(i, b)
            ok, frame = cap.read()
            if ok and frame is not None:
                found.append((i, b))
            cap.release()
    return found

def open_capture(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
        ok, _ = cap.read()
        if ok:
            return cap
        cap.release()
        raise RuntimeError(f"No se pudo abrir el video: {args.video}")

    backend = backend_constant(args.backend) if args.backend else default_backend_for_os()
    indices = [args.camera_index] + [i for i in range(6) if i != args.camera_index]
    backends = [backend] + ([] if backend == cv2.CAP_ANY else [cv2.CAP_ANY])

    for b in backends:
        for idx in indices:
            cap = try_open(idx, b)
            if cap is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                return cap

    raise RuntimeError("No se pudo acceder a la cámara. Usa --list-cams, --camera-index N o --backend {v4l2|dshow|avfoundation|gstreamer} y cierra apps que usen la webcam.")

# -------------------- Main --------------------
def main(args):
    global LOW_HSV, HIGH_HSV  # declarar globals ANTES de usarlas

    cap = open_capture(args)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError("No se pudo leer frames de la fuente de video")

    canvas = np.zeros_like(frame)
    current_color_name = 'verde'
    current_color = PALETTE[current_color_name]
    brush = DEFAULT_BRUSH
    erasing = False

    ema = EMA(alpha=0.35)
    last_pt = None
    fps = FPS()

    cv2.namedWindow('AirDraw Pro', cv2.WINDOW_NORMAL)

    # Click en paleta para cambiar color
    def on_mouse(event, mx, my, flags, param):
        nonlocal current_color_name, current_color, erasing
        if event == cv2.EVENT_LBUTTONDOWN:
            picked = inside_palette((mx, my))
            if picked is not None:
                current_color_name = picked
                current_color = PALETTE[picked]
                erasing = False
    cv2.setMouseCallback('AirDraw Pro', on_mouse)

    while True:
        fps.tick()
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        pt, radius, mask = detect_pointer(hsv, LOW_HSV, HIGH_HSV)

        # ROI para auto-calibración visual
        h, w = frame.shape[:2]
        rx, ry, rw, rh = int(0.45*w), int(0.35*h), int(0.1*w), int(0.1*h)
        cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), (255,255,255), 1)

        if pt is not None:
            spt = ema.update(pt)

            picked = inside_palette(spt)
            if picked is not None:
                current_color_name = picked
                current_color = PALETTE[picked]

            cv2.circle(frame, spt, max(6, brush//2), (0,255,255), 2)

            drawing_allowed = spt[1] > HUD_HEIGHT + 5
            if drawing_allowed:
                if last_pt is not None:
                    dist = np.linalg.norm(np.array(spt) - np.array(last_pt))
                    if dist < UMBRAL_DISTANCIA:
                        if erasing:
                            cv2.circle(canvas, spt, brush*2, (0,0,0), -1)
                        else:
                            cv2.line(canvas, last_pt, spt, current_color, brush)
                last_pt = spt
            else:
                last_pt = None
        else:
            ema.reset()
            last_pt = None

        draw_hud(frame, current_color_name, brush, current_color_name if not erasing else 'goma', fps.value())

        combined = cv2.add(frame, canvas)
        cv2.imshow('AirDraw Pro', combined)
        cv2.imshow('Mask', mask)
        cv2.imshow('Canvas', canvas)

        key = cv2.waitKey(1) & 0xFF

        # 1-9 colores (izq→der)
        if ord('1') <= key <= ord('9'):
            index = key - ord('1')
            names = list(PALETTE_RECTS.keys())
            if 0 <= index < len(names):
                current_color_name = names[index]
                current_color = PALETTE[current_color_name]
                erasing = False

        if key == 27:  # ESC
            break
        elif key in (ord('+'), ord('=')):
            brush = min(MAX_BRUSH, brush + 1)
        elif key in (ord('-'), ord('_')):
            brush = max(1, brush - 1)
        elif key in (ord('c'), ord('C')):
            canvas[:] = 0
        elif key in (ord('s'), ord('S')):
            os.makedirs('airdrawing', exist_ok=True)
            path = os.path.join('airdrawing', f"draw-{now_ts()}.png")
            cv2.imwrite(path, canvas)
            print(f"Guardado: {path}")
        elif key in (ord('e'), ord('E')):
            erasing = not erasing
        elif key in (ord('a'), ord('A')):
            low, high = auto_calibrate(hsv)
            if low is not None:
                LOW_HSV, HIGH_HSV = low, high
                print(f"HSV recalibrado -> LOW:{LOW_HSV.tolist()} HIGH:{HIGH_HSV.tolist()}")

    cap.release()
    cv2.destroyAllWindows()

# -------------------- CLI --------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='(interno) pruebas unitarias y salir')
    parser.add_argument('--camera-index', type=int, default=0, help='Índice de cámara (por defecto 0)')
    parser.add_argument('--list-cams', action='store_true', help='Lista cámaras y salir')
    parser.add_argument('--video', type=str, default='', help='Ruta a video como fuente en vez de cámara')
    parser.add_argument('--backend', type=str, default='', help='Backend: any|v4l2|dshow|avfoundation|gstreamer')
    args = parser.parse_args()

    if args.test:
        # mini tests sin webcam
        ema = EMA(alpha=0.5)
        assert ema.update((0,0)) == (0,0)
        _ = ema.update((10,0))
        assert isinstance(_[0], int)
        print("OK: tests básicos.")
    elif args.list_cams:
        cams = list_cameras()
        if not cams:
            print("No se detectaron cámaras.")
        else:
            print("Cámaras (index, backend):")
            for idx, b in cams:
                print(f"  - index={idx}, backend={b}")
    else:
        main(args)
