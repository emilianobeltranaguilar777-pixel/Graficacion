import cv2 as cv
import os
import numpy as np

# Ruta de salida
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Carga en escala de grises (0). Asegúrate de que exista 'Actividad 3/cube.png'
img = cv.imread("cube.png", 0)
if img is None:
    raise FileNotFoundError("No encontré 'Actividad 3/cube.png'. Verifica la ruta.")

x, y = img.shape
print("Tamaño:", img.shape)

# Umbral binario (si quieres que sea tal cual a mano, dejamos el for;
# si prefieres vectorizar, abajo está la versión con cv.threshold)
TH = 150
binaria = img.copy()
for i in range(x):
    for j in range(y):
        binaria[i, j] = 255 if img[i, j] > TH else 0

# Versión vectorizada equivalente (más rápida). Si no la quieres, comenta estas dos líneas.
# _, binaria = cv.threshold(img, TH, 255, cv.THRESH_BINARY)

# Guardamos
cv.imwrite(os.path.join(OUTPUT_DIR, "act3_op_puntual_entrada.png"), img)
cv.imwrite(os.path.join(OUTPUT_DIR, "act3_op_puntual_binaria.png"), binaria)

print("Listo. Salidas guardadas en", OUTPUT_DIR)
