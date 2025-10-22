import cv2 as cv
import os
import numpy as np

# Ruta de salida
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Carga en color (1)
img = cv.imread("cube.png", 1)
if img is None:
    raise FileNotFoundError("cube.png'. Verifica la ruta.")

h, w = img.shape[:2]
print("Dimensiones (alto, ancho):", (h, w))

# Ojo: OpenCV usa BGR. split devuelve (B, G, R), no (R, G, B).
b, g, r = cv.split(img)

# Imagen "vacía" de un canal
cero = np.zeros((h, w), dtype=np.uint8)

# Canales aislados como imágenes color
# - rojo: (B=0, G=0, R=r)
r_only = cv.merge([cero, cero, r])
# - verde: (B=0, G=g, R=0)
g_only = cv.merge([cero, g, cero])
# - azul:  (B=b, G=0, R=0)
b_only = cv.merge([b, cero, cero])

# Reordenamos canales
img_brg = cv.merge([b, r, g])

# Guardamos todo
cv.imwrite(os.path.join(OUTPUT_DIR, "act3_split_merge_original.png"), img)
cv.imwrite(os.path.join(OUTPUT_DIR, "act3_split_merge_r_only.png"), r_only)
cv.imwrite(os.path.join(OUTPUT_DIR, "act3_split_merge_g_only.png"), g_only)
cv.imwrite(os.path.join(OUTPUT_DIR, "act3_split_merge_b_only.png"), b_only)
cv.imwrite(os.path.join(OUTPUT_DIR, "act3_split_merge_brg.png"), img_brg)

print("GUARDADOOOOOOOOOOOOOOOOO", OUTPUT_DIR)
