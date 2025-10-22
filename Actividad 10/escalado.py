import cv2 as cv
import numpy as np
import os

# ================================================================
# ACTIVIDAD 10 — Escalado (Vecino más cercano)
# ================================================================
# Idea: mapear cada pixel del destino al origen y tomar el más cercano.
# Rápido, cuadra bien para pixel-art, pero es "cuadrado" (sin suavizado).

# Carpeta de salida
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_PATH = os.path.join(os.path.dirname(__file__), "..", "Actividad Escalado", "gojo.png")

# Cargar imagen en gris
img = cv.imread("gojo.png", 0)
h, w = img.shape

# Factores de escala
scale_x, scale_y = 2.0, 2.0

# Tamaño destino
H = int(h * scale_y)
W = int(w * scale_x)
out = np.zeros((H, W), dtype=np.uint8)

# Vecino más cercano: para cada (Y,X) del destino, jalamos (y,x) del origen
for Y in range(H):
    for X in range(W):
        y = min(int(round(Y / scale_y)), h - 1)
        x = min(int(round(X / scale_x)), w - 1)
        out[Y, X] = img[y, x]

# Guardar resultados
cv.imwrite(os.path.join(OUTPUT_DIR, "act10_original.png"), img)
cv.imwrite(os.path.join(OUTPUT_DIR, "act10_escalado_nn.png"), out)

print("✅ Escalado (vecino más cercano) listo.")
print("→ _output/act10_original.png")
print("→ _output/act10_escalado_nn.png")
