import cv2 as cv
import numpy as np
import os

# Directorio de salida
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Canvas base (blanco)
img = np.ones((800, 800, 3), np.uint8) * 255

# === Colores ===
piel = (90, 180, 230)        # tono piel cálido
negro = (20, 20, 20)         # cabello / barba / camiseta
gris = (80, 80, 80)          # sombreado
azul_cielo = (180, 180, 255) # fondo leve (opcional)

# Fondo tipo cielo
img[:] = azul_cielo

# === Cabeza (rectángulo amarillo claro tipo LEGO) ===
cv.rectangle(img, (300, 150), (500, 350), piel, -1)

# Cabello (franja negra arriba)
cv.rectangle(img, (300, 140), (500, 190), negro, -1)

# Barba (rectángulo bajo)
cv.rectangle(img, (320, 310), (480, 350), negro, -1)

# === Ojos ===
cv.circle(img, (350, 250), 20, negro, -1)
cv.circle(img, (450, 250), 20, negro, -1)

# === Boca ===
cv.ellipse(img, (400, 300), (40, 15), 0, 0, 180, negro, 4)

# === Cuerpo ===
cv.rectangle(img, (250, 350), (550, 600), negro, -1)
cv.putText(img, "AC/DC", (320, 500), cv.FONT_HERSHEY_DUPLEX, 1.2, (220, 220, 220), 2)  # logo fake

# === Brazos ===
cv.rectangle(img, (200, 350), (250, 520), piel, -1)  # brazo izq
cv.rectangle(img, (550, 350), (600, 520), piel, -1)  # brazo der

# === Manos ===
cv.circle(img, (225, 530), 25, piel, -1)
cv.circle(img, (575, 530), 25, piel, -1)

# === Piernas  ===
cv.rectangle(img, (250, 600), (370, 750), gris, -1)
cv.rectangle(img, (430, 600), (550, 750), gris, -1)

# === Suelo===
cv.line(img, (0, 750), (800, 750), (100, 100, 100), 3)

# === Guardar imagen ===
out_path = os.path.join(OUTPUT_DIR, "yomero.png")
cv.imwrite(out_path, img)
print(f"✅ guardadoooooo: {out_path}")

