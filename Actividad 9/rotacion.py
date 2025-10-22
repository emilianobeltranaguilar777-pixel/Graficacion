import math
import cv2
import numpy as np
import os

# ================================================================
# ACTIVIDAD 9 — Rotación de imagen a puro cálculo (sin OpenCV.rotate)
# ================================================================
# Vamos a girar una imagen pixel por pixel usando las fórmulas clásicas.


# --- Configuración de salida ---
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUTPUT_DIR, "act9_rotada.png")

# --- Cargar imagen ---
img = cv2.imread("pacman malo.png", 0)  # en escala de grises
if img is None:
    raise FileNotFoundError("⚠️ No se encontró la imagen 'Actividad 9/tr.png'")

alto, ancho = img.shape  # tamaño original

# Crear una imagen más grande para que no se corte al girar
rotada = np.zeros((alto * 2, ancho * 2), dtype=np.uint8)
alto_r, ancho_r = rotada.shape

# --- Calcular centro ---
cx, cy = ancho // 2, alto // 2

# --- Definir ángulo de rotación ---
angulo = 45  # grados
theta = math.radians(angulo)

# ================================================================
# ROTACIÓN MANUAL
# ================================================================
# Fórmulas:
# x' = (x - cx)*cosθ - (y - cy)*sinθ + cx
# y' = (x - cx)*sinθ + (y - cy)*cosθ + cy

for y in range(alto):
    for x in range(ancho):
        nuevo_x = int((x - cx) * math.cos(theta) - (y - cy) * math.sin(theta) + cx)
        nuevo_y = int((x - cx) * math.sin(theta) + (y - cy) * math.cos(theta) + cy)
        if 0 <= nuevo_x < ancho_r and 0 <= nuevo_y < alto_r:
            rotada[nuevo_y, nuevo_x] = img[y, x]

# ================================================================
# GUARDAR Y MOSTRAR RESULTADOS
# ================================================================

cv2.imwrite(OUT_PATH, rotada)
# Mostrar (solo si tienes entorno gráfico)
try:
    cv2.imshow("Imagen Original", img)
    cv2.imshow("Imagen Rotada (modo manual)", rotada)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
except cv2.error:
    import math
    import cv2
    import numpy as np
    import os

    # ================================================================
    # ACTIVIDAD 9 — Rotación de imagen a puro cálculo (sin OpenCV.rotate)
    # ================================================================
    # Vamos a girar una imagen pixel por pixel usando las fórmulas clásicas.
    # Ideal para entender cómo se mueve cada punto cuando aplicas trigonometría.

    # --- Configuración de salida ---
    OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    OUT_PATH = os.path.join(OUTPUT_DIR, "act9_rotada.png")

    # --- Cargar imagen ---
    img = cv2.imread("Actividad 9/tr.png", 0)  # en escala de grises
    if img is None:
        raise FileNotFoundError("⚠️ No se encontró la imagen 'Actividad 9/tr.png'")

    alto, ancho = img.shape  # tamaño original

    # Crear una imagen más grande para que no se corte al girar
    rotada = np.zeros((alto * 2, ancho * 2), dtype=np.uint8)
    alto_r, ancho_r = rotada.shape

    # --- Calcular centro ---
    cx, cy = ancho // 2, alto // 2

    # --- Definir ángulo de rotación ---
    angulo = 45  # grados
    theta = math.radians(angulo)

    # ================================================================
    # ROTACIÓN MANUAL
    # ================================================================
    # Fórmulas:
    # x' = (x - cx)*cosθ - (y - cy)*sinθ + cx
    # y' = (x - cx)*sinθ + (y - cy)*cosθ + cy

    for y in range(alto):
        for x in range(ancho):
            nuevo_x = int((x - cx) * math.cos(theta) - (y - cy) * math.sin(theta) + cx)
            nuevo_y = int((x - cx) * math.sin(theta) + (y - cy) * math.cos(theta) + cy)
            if 0 <= nuevo_x < ancho_r and 0 <= nuevo_y < alto_r:
                rotada[nuevo_y, nuevo_x] = img[y, x]

    # ================================================================
    # GUARDAR Y MOSTRAR RESULTADOS
    # ================================================================

    cv2.imwrite(OUT_PATH, rotada)
    print(f"✅ Imagen rotada guardada en: {OUT_PATH}")

    # Mostrar (solo si tienes entorno gráfico)
    try:
        cv2.imshow("Imagen Original", img)
        cv2.imshow("Imagen Rotada (modo manual)", rotada)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        print("🖼️ No se pudo mostrar la ventana (modo headless). Solo se guardó el archivo.")

    print("🎯 Rotación terminada con éxito (ángulo = 45°)")

