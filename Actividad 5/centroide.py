import cv2 as cv
import numpy as np
import os

# Carpeta de salida
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- lienzo con figuras (blanco = figura) ---
img = np.zeros((500, 500), np.uint8)
cv.circle(img, (250, 250), 50, 255, -1)                 # círculo
cv.rectangle(img, (100, 100), (150, 200), 255, -1)      # rectángulo
cv.ellipse(img, (350, 350), (40, 60), 0, 0, 360, 255, -1)  # elipse

# Encuentra contornos externos y calcula centroides con momentos
contornos, _ = cv.findContours(img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
img_result = cv.cvtColor(img, cv.COLOR_GRAY2BGR)

for k, c in enumerate(contornos, start=1):
    M = cv.moments(c)
    if M["m00"] == 0:
        continue
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    # marcamos centroide
    cv.circle(img_result, (cx, cy), 8, (0, 0, 255), -1)
    cv.putText(img_result, f"({cx},{cy})", (cx - 30, cy - 20),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

# guardamos
cv.imwrite(os.path.join(OUTPUT_DIR, "act5_centroide_figuras.png"), img_result)

# --- figura irregular para demostrar que momentos = más confiable ---
img_irreg = np.zeros((500, 500), np.uint8)
pts = np.array([[100, 100], [300, 150], [200, 400]], np.int32)  # triángulo chueco
cv.fillPoly(img_irreg, [pts], 255)

cont_i, _ = cv.findContours(img_irreg, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
img_irreg_res = cv.cvtColor(img_irreg, cv.COLOR_GRAY2BGR)

for c in cont_i:
    M = cv.moments(c)
    if M["m00"] == 0:
        continue
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    cv.circle(img_irreg_res, (cx, cy), 8, (0, 0, 255), -1)
    for p in pts:  # vértices, nomás pa’ comparar
        cv.circle(img_irreg_res, tuple(p), 5, (0, 255, 0), -1)

cv.imwrite(os.path.join(OUTPUT_DIR, "act5_centroide_irregular.png"), img_irreg_res)

print("guardoooo")

