import cv2 as cv
import numpy as np
import os
import math
from collections import namedtuple

# ================================================================
# ACTIVIDAD 12 — Curvas Paramétricas (Métricas)
# ================================================================
# Dibuja varias curvas en un lienzo, con overlay de info y controles.
# Guarda video en _output/ y puedes tomar capturas con la tecla 's'.
# Controles:
#   0-9 = cambiar curva
#   ESPACIO = reiniciar animación
#   + / - = subir/bajar velocidad (theta_increment)
#   C = limpiar lienzo
#   S = guardar captura PNG
#   ESC = salir

# ---------- Config base ----------
WIDTH, HEIGHT = 1000, 1000
CX, CY = WIDTH // 2, HEIGHT // 2
SHOW_WINDOWS = True   # pon False si tu GUI (Wayland/SSH) anda dando guerra

# Salidas
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
VIDEO_PATH = os.path.join(OUTPUT_DIR, "act12_metricas.mp4")

# Velocidad y rango de t (puedes ajustar en runtime con +/-)
theta_increment = 0.05
theta = 0.0

# Estructura para definir cada curva
Curva = namedtuple("Curva", "nombre desc color tmax")

curvas = {
    0: Curva("Limaçon",               "r = a + b*cos(k*t)",                   (0, 0, 255),     8*np.pi),
    1: Curva("Cardioide",             "r = a*(1 + cos(t))",                   (255, 0, 0),     4*np.pi),
    2: Curva("Rosa (k=5)",            "r = a*cos(5*t)",                       (255, 0, 255),   4*np.pi),
    3: Curva("Espiral Arquímedes",    "r = a*t",                              (0, 255, 255),   10*np.pi),
    4: Curva("Lemniscata Bernoulli",  "r^2 = a^2*cos(2*t)",                   (128, 0, 128),   4*np.pi),
    5: Curva("Cicloide",              "x=a*(t-sin t), y=a*(1-cos t)",         (0, 165, 255),   8*np.pi),
    6: Curva("Epicicloide",           "R,r,d → (R+r) y d sobre el borde",     (255, 128, 0),   20*np.pi),
    7: Curva("Hipocicloide",          "R,r,d → (R-r) dentro del círculo",     (0, 255, 128),   20*np.pi),
    8: Curva("Espiral Logarítmica",   "r = a*e^(b*t)",                        (128, 128, 255), 8*np.pi),
    9: Curva("Lissajous",             "x=a*sin(n t), y=b*sin(m t)",           (255, 255, 0),   2*np.pi),
}
curva_actual = 0

# Lienzo
img = np.ones((HEIGHT, WIDTH, 3), dtype=np.uint8) * 255

# ---------- Video ----------
fps = 30.0
fourcc = cv.VideoWriter_fourcc(*"mp4v")
video_out = cv.VideoWriter(VIDEO_PATH, fourcc, fps, (WIDTH, HEIGHT))


# ---------- Cálculo de puntos ----------
def calcular_punto(t, idx):
    """Devuelve (x, y) para la curva idx en tiempo t (o None si no dibuja)."""
    if idx == 0:  # Limaçon
        a, b, k = 150, 100, 0.7
        r = a + b * math.cos(k * t)
        x = int(CX + r * math.cos(t))
        y = int(CY + r * math.sin(t))
        return x, y

    elif idx == 1:  # Cardioide
        a = 150
        r = a * (1 + math.cos(t))
        return int(CX + r * math.cos(t)), int(CY + r * math.sin(t))

    elif idx == 2:  # Rosa k=5
        a = 200
        r = a * math.cos(5 * t)
        return int(CX + r * math.cos(t)), int(CY + r * math.sin(t))

    elif idx == 3:  # Espiral Arquímedes
        a = 20
        r = a * t
        return int(CX + r * math.cos(t)), int(CY + r * math.sin(t))

    elif idx == 4:  # Lemniscata de Bernoulli
        a = 200
        c = math.cos(2 * t)
        if c < 0:
            return None
        r = a * math.sqrt(c)
        return int(CX + r * math.cos(t)), int(CY + r * math.sin(t))

    elif idx == 5:  # Cicloide
        a = 80
        x = int(CX + a * (t - math.sin(t)) - 400)
        y = int(CY - a * (1 - math.cos(t)) + 200)
        return x, y

    elif idx == 6:  # Epicicloide
        R, r, d = 100, 40, 40
        x = int(CX + (R + r) * math.cos(t) - d * math.cos((R + r) * t / r))
        y = int(CY + (R + r) * math.sin(t) - d * math.sin((R + r) * t / r))
        return x, y

    elif idx == 7:  # Hipocicloide
        R, r, d = 150, 50, 50
        x = int(CX + (R - r) * math.cos(t) + d * math.cos((R - r) * t / r))
        y = int(CY + (R - r) * math.sin(t) - d * math.sin((R - r) * t / r))
        return x, y

    elif idx == 8:  # Espiral Logarítmica
        a, b = 1, 0.2
        r = a * math.exp(b * t)
        return int(CX + r * math.cos(t)), int(CY + r * math.sin(t))

    elif idx == 9:  # Lissajous
        a, b = 300, 300
        n, m = 3, 4
        x = int(CX + a * math.sin(n * t))
        y = int(CY + b * math.sin(m * t))
        return x, y

    return None


def overlay_info(frame, idx, t, inc):
    info = curvas[idx]
    # fondo semi-transparente
    overlay = frame.copy()
    cv.rectangle(overlay, (10, 10), (560, 165), (50, 50, 50), -1)
    cv.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv.putText(frame, f"Curva {idx}: {info.nombre}", (20, 40),
               cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv.putText(frame, info.desc, (20, 70),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    cv.putText(frame, f"t: {t:.2f}  |  dt: {inc:.3f}  |  t_max: {info.tmax:.2f}", (20, 100),
               cv.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
    cv.putText(frame, "0-9: curva  |  +/-: velocidad  |  ESPACIO: reiniciar  |  C: limpiar  |  S: captura  |  ESC: salir",
               (20, 135), cv.FONT_HERSHEY_SIMPLEX, 0.45, (150, 255, 150), 1)


def reiniciar_lienzo():
    return np.ones((HEIGHT, WIDTH, 3), dtype=np.uint8) * 255


# ---------- Loop principal ----------
print("=" * 60)
print("CURVAS PARAMÉTRICAS — INTERACTIVO")
print("Controles: 0-9 (curva) | +/- (velocidad) | ESPACIO (reiniciar) | C (limpiar) | S (captura) | ESC (salir)")
print("=" * 60)

frame_idx = 0
while True:
    # Dibujar un paso (no redibujamos todo cada frame; vamos “pintando”)
    pt = calcular_punto(theta, curva_actual)
    if pt is not None:
        x, y = pt
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            col = curvas[curva_actual].color
            cv.circle(img, (x, y), 2, col, -1)

    # Overlay de info
    vis = img.copy()
    overlay_info(vis, curva_actual, theta, theta_increment)

    # Escribimos al video
    video_out.write(vis)

    # Mostrar ventana (si procede)
    if SHOW_WINDOWS:
        cv.imshow("Metricas - Curvas Parametricas", vis)
        key = cv.waitKey(1) & 0xFF
    else:
        # Sin ventanas: no hay teclado; puedes cortar por tiempo si quieres.
        key = 255

    # Avanzar t
    theta += theta_increment

    # Reinicio si se llegó a t_max
    if theta >= curvas[curva_actual].tmax:
        theta = 0.0
        img = reiniciar_lienzo()

    # --- Controles ---
    if key == 27:  # ESC
        break
    elif key == ord(' '):  # Reiniciar animación
        theta = 0.0
        img = reiniciar_lienzo()
    elif key in (ord('+'), ord('=')):  # subir velocidad
        theta_increment = min(theta_increment + 0.01, 0.5)
    elif key == ord('-'):  # bajar velocidad
        theta_increment = max(theta_increment - 0.01, 0.001)
    elif key == ord('c') or key == ord('C'):  # limpiar lienzo
        img = reiniciar_lienzo()
    elif key == ord('s') or key == ord('S'):  # captura PNG
        snap_path = os.path.join(OUTPUT_DIR, f"act12_snap_{frame_idx:06d}.png")
        cv.imwrite(snap_path, vis)
        print(f"📸 Captura guardada: {snap_path}")
    elif ord('0') <= key <= ord('9'):
        nuevo = key - ord('0')
        if nuevo in curvas:
            curva_actual = nuevo
            theta = 0.0
            img = reiniciar_lienzo()
            print(f"→ Curva {curva_actual}: {curvas[curva_actual].nombre}")

    frame_idx += 1

# ---------- Cierre ----------
video_out.release()
cv.destroyAllWindows()
print(f"✅ Video guardado en: {VIDEO_PATH}")
