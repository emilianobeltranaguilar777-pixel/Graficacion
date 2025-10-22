import cv2 as cv
import numpy as np
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Lienzo con varias figuras
canvas = np.zeros((600, 800), np.uint8)
cv.circle(canvas, (150, 150), 60, 255, -1)                         # círculo
cv.rectangle(canvas, (300, 100), (450, 200), 255, -1)              # rect
tri = np.array([[500, 100], [650, 200], [550, 250]], np.int32)     # triángulo
cv.fillPoly(canvas, [tri], 255)
cv.ellipse(canvas, (150, 350), (80, 40), 0, 0, 360, 255, -1)       # elipse
L1 = np.zeros_like(canvas); cv.rectangle(L1, (550, 350), (580, 450), 255, -1)
L2 = np.zeros_like(canvas); cv.rectangle(L2, (580, 420), (650, 450), 255, -1)
canvas = cv.bitwise_or(canvas, L1); canvas = cv.bitwise_or(canvas, L2)  # forma L

# --- Opción A: Centroides con Componentes Conectadas (sin contours) ---
# connectedComponentsWithStats te da centroides directo (cx, cy)
num, labels, stats, centroids = cv.connectedComponentsWithStats(canvas, connectivity=8)

canvas_cc = cv.cvtColor(canvas, cv.COLOR_GRAY2BGR)
for i in range(1, num):  # 0 es fondo
    area = stats[i, cv.CC_STAT_AREA]
    cx, cy = centroids[i]
    cx, cy = int(cx), int(cy)
    if area < 50:  # filtro anti basura
        continue
    cv.circle(canvas_cc, (cx, cy), 8, (0, 0, 255), -1)
    cv.putText(canvas_cc, f"({cx},{cy})", (cx - 40, cy - 20),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

cv.imwrite(os.path.join(OUTPUT_DIR, "act5_centroides_cc.png"), canvas_cc)

# --- Opción B: “Manual” sin nested loops (vectorizado con NumPy) ---
# Saca índice de todos los píxeles blancos y promedia (x,y)
ys, xs = np.where(canvas == 255)
if len(xs) > 0:
    cx = xs.mean(); cy = ys.mean()
    canvas_manual = cv.cvtColor(canvas, cv.COLOR_GRAY2BGR)
    cv.circle(canvas_manual, (int(cx), int(cy)), 8, (255, 0, 0), -1)
    cv.putText(canvas_manual, "centroide global", (int(cx) - 60, int(cy) - 15),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv.imwrite(os.path.join(OUTPUT_DIR, "act5_centroides_manual_global.png"), canvas_manual)

print("Listo:")
print("- _output/act5_centroides_cc.png (componentes conectadas)")
print("- _output/act5_centroides_manual_global.png (promedio global)")


