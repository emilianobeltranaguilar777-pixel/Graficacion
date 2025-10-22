import cv2 as cv
import os

# Crear carpeta de salida si no existe
output_dir = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(output_dir, exist_ok=True)

# Abrimos la imagen en modo color
img = cv.imread('colores_evidencia/pacman feliz.png', 1)

# Convertimos a escala de grises
img2 = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# Obtenemos dimensiones
x, y = img2.shape[:2]
print(f"Tamaño de la imagen: {x} x {y}")

# Invertimos los pixeles (negativo)
for i in range(x):
    for j in range(y):
        img2[i, j] = 255 - img2[i, j]

# Conversiones de color adicionales
img3 = cv.cvtColor(img, cv.COLOR_BGR2RGB)
img4 = cv.cvtColor(img, cv.COLOR_BGR2BGRA)

# Guardamos todas las imágenes generadas
cv.imwrite(os.path.join(output_dir, "original.png"), img)
cv.imwrite(os.path.join(output_dir, "gris_invertida.png"), img2)
cv.imwrite(os.path.join(output_dir, "rgb.png"), img3)
cv.imwrite(os.path.join(output_dir, "bgra.png"), img4)

print("Imágenes guardadas en:", output_dir)
