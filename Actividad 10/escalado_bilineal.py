import cv2 as cv
import numpy as np
import math
import os

# ================================================================
# ACTIVIDAD 10 — Escalado (Bilineal) + ejercicios extra
# ================================================================
# Bilineal: interpola usando los 4 vecinos más cercanos.
# Sale más suave que el vecino más cercano.

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Rutas (ajusta si cambias nombre/carpeta)
IMG_PATH = os.path.join(os.path.dirname(__file__), "..", "Actividad Escalado", "sukuna.png")

# ---------- utilidades ----------

def resize_bilineal(img: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Escala imagen en gris con interpolación bilineal."""
    h, w = img.shape
    H = max(1, int(round(h * sy)))
    W = max(1, int(round(w * sx)))
    out = np.zeros((H, W), dtype=np.float32)

    # Mapeamos destino -> origen (coordenadas flotantes)
    for Y in range(H):
        y = (Y + 0.5) / sy - 0.5
        y0 = int(math.floor(y))
        y1 = min(y0 + 1, h - 1)
        wy = y - y0
        y0 = max(0, y0)

        for X in range(W):
            x = (X + 0.5) / sx - 0.5
            x0 = int(math.floor(x))
            x1 = min(x0 + 1, w - 1)
            wx = x - x0
            x0 = max(0, x0)

            # 4 vecinos
            p00 = float(img[y0, x0])
            p01 = float(img[y0, x1])
            p10 = float(img[y1, x0])
            p11 = float(img[y1, x1])

            # bilinear: primero en X, luego en Y
            a = p00 * (1 - wx) + p01 * wx
            b = p10 * (1 - wx) + p11 * wx
            val = a * (1 - wy) + b * wy
            out[Y, X] = val

    return np.clip(out, 0, 255).astype(np.uint8)

def rotar_manual(img: np.ndarray, ang_deg: float) -> np.ndarray:
    """Rotación manual alrededor del centro (gris) usando forward mapping."""
    h, w = img.shape
    cx, cy = w // 2, h // 2
    theta = math.radians(ang_deg)

    # lienzo grande para que no se corte
    diag = int(math.ceil(math.sqrt(h*h + w*w)))
    H = W = max(h, w, diag)
    out = np.zeros((H, W), dtype=np.uint8)
    CX, CY = W // 2, H // 2

    cos_t, sin_t = math.cos(theta), math.sin(theta)

    for y in range(h):
        for x in range(w):
            xr = int((x - cx) * cos_t - (y - cy) * sin_t + CX)
            yr = int((x - cx) * sin_t + (y - cy) * cos_t + CY)
            if 0 <= xr < W and 0 <= yr < H:
                out[yr, xr] = img[y, x]
    return out

def trasladar(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Traslada (dx, dy). Si se sale, lo recorta."""
    h, w = img.shape
    out = np.zeros_like(img)
    for y in range(h):
        for x in range(w):
            ny = y + dy
            nx = x + dx
            if 0 <= ny < h and 0 <= nx < w:
                out[ny, nx] = img[y, x]
    return out

# ---------- flujo principal ----------

# Cargar imagen (gris)
img = cv.imread("sukuna.png", 0)
if img is None:
    raise FileNotFoundError(f"No encontré la imagen: {IMG_PATH}")
print("Original:", img.shape)

# Guarda original
cv.imwrite(os.path.join(OUTPUT_DIR, "act10b_original.png"), img)

# ===== Ejercicio 1 =====
# escalar 2x -> bilineal -> rotar 45 -> bilineal
ej1 = resize_bilineal(img, 2.0, 2.0)
ej1 = resize_bilineal(ej1, 1.0, 1.0)   # (no cambia, pero aquí podrías meter un postprocesado si gustas)
ej1 = rotar_manual(ej1, 45)
ej1 = resize_bilineal(ej1, 1.0, 1.0)
cv.imwrite(os.path.join(OUTPUT_DIR, "act10b_ej1.png"), ej1)
print("Ejercicio 1 OK")

# ===== Ejercicio 2 =====
# escalar 2x -> rotar 45 -> bilineal
ej2 = resize_bilineal(img, 2.0, 2.0)
ej2 = rotar_manual(ej2, 45)
ej2 = resize_bilineal(ej2, 1.0, 1.0)
cv.imwrite(os.path.join(OUTPUT_DIR, "act10b_ej2.png"), ej2)
print("Ejercicio 2 OK")

# ===== Ejercicio 3 =====
# trasladar al centro -> rotar 90 -> trasladar 2px -> bilineal
h, w = img.shape
img_centrada = np.zeros((h*2, w*2), dtype=np.uint8)
# centramos la imagen original en un lienzo más grande
oy = (img_centrada.shape[0] - h) // 2
ox = (img_centrada.shape[1] - w) // 2
img_centrada[oy:oy+h, ox:ox+w] = img

ej3 = rotar_manual(img_centrada, 90)
ej3 = trasladar(ej3, 2, 2)
ej3 = resize_bilineal(ej3, 1.0, 1.0)
cv.imwrite(os.path.join(OUTPUT_DIR, "act10b_ej3.png"), ej3)
print("Ejercicio 3 OK")

print("✅ Salidas guardadas en _output/:")
print("- act10b_original.png")
print("- act10b_ej1.png")
print("- act10b_ej2.png")
print("- act10b_ej3.png")

