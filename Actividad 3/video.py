import cv2 as cv
import os

# Carpeta donde van a caer los videos
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Abrimos la cámara (la 0 casi siempre es la del compu)
cam = cv.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("No se pudo abrir la cámara, bro. Checa permisos o el puerto.")

# Config pa' guardar el video
FPS = 20.0
ancho  = int(cam.get(cv.CAP_PROP_FRAME_WIDTH))
alto   = int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))
size = (ancho, alto)

# Codec para MP4 (funciona en la mayoría)
fourcc = cv.VideoWriter_fourcc(*"mp4v")

# Creamos los archivos de salida
salida_normal = cv.VideoWriter(os.path.join(OUTPUT_DIR, "video_original.mp4"), fourcc, FPS, size)
salida_edit = cv.VideoWriter(os.path.join(OUTPUT_DIR, "video_editado.mp4"), fourcc, FPS, size)

print("Grabando... dale ESC si ya te hartas 😅")

while True:
    ok, frame = cam.read()
    if not ok:
        print("Ya no está mandando señal la cámara, se corta aquí.")
        break

    # Guardamos el original
    salida_normal.write(frame)

    # Hacemos un “negativo digital” (porque sí, se ve cool)
    negativo = 255 - frame

    # Intercambiamos los canales B, R, G solo por jugar
    b, g, r = cv.split(negativo)
    mix = cv.merge([b, r, g])

    # Guardamos el procesado
    salida_edit.write(mix)

    # Mostramos en vivo las dos vistas
    cv.imshow("Original", frame)
    cv.imshow("Modo hacker 😎", mix)

    # Salida con ESC
    if cv.waitKey(1) & 0xFF == 27:
        print("Corte, quedó chido el clip 🎬")
        break

# Cerramos todo el changarro
cam.release()
salida_normal.release()
salida_edit.release()
cv.destroyAllWindows()

print("✅ Listo, tus videos se guardaron en:", OUTPUT_DIR)
