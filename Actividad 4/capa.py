import cv2 as cv
import numpy as np
import os
from collections import deque

BACKGROUND_PATH = "wallhaven-y8wp1g.jpg"
USE_STATIC_BG = True

LOWER_WHITE = np.array([0,   0, 200], dtype=np.uint8)
UPPER_WHITE = np.array([180, 40, 255], dtype=np.uint8)
KERNEL = np.ones((3, 3), np.uint8)

# 4) Grabación
TARGET_FPS = 20.0
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

def capture_background(cap, seconds=2):
    """Plan B: captura mediana del fondo (si no usas imagen estática)."""
    frames = deque()
    total = int(TARGET_FPS * seconds)
    for _ in range(max(10, total)):
        ok, f = cap.read()
        if ok:
            frames.append(f)
    if not frames:
        raise RuntimeError("No se pudo capturar el fondo.")
    bg = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    return bg

def load_static_background(path, size):
    """Carga la imagen de fondo y la ajusta al tamaño del video."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No encontré la imagen de fondo: {path}")
    img = cv.imread(path, 1)
    if img is None:
        raise RuntimeError(f"No pude abrir la imagen de fondo: {path}")
    w, h = size
    return cv.resize(img, (w, h), interpolation=cv.INTER_AREA)

def main():
    cam = cv.VideoCapture(0)
    if not cam.isOpened():
        raise RuntimeError("No se pudo abrir la cámara.")

    width  = int(cam.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))
    size = (width, height)

    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    out_orig  = cv.VideoWriter(os.path.join(OUTPUT_DIR, "act4_original.mp4"),     fourcc, TARGET_FPS, size)
    out_final = cv.VideoWriter(os.path.join(OUTPUT_DIR, "act4_invisibility.mp4"), fourcc, TARGET_FPS, size)

    if USE_STATIC_BG:
        # Usar imagen de fondo (la pones en BACKGROUND_PATH)
        background = load_static_background(BACKGROUND_PATH, size)
        print(f"Usando imagen de fondo: {BACKGROUND_PATH}")
    else:
        print("Capturando fondo (quítate del cuadro 2s)...")
        background = capture_background(cam, seconds=2)
        print("Listo, fondo capturado.")

    print("Corriendo. Presiona 'q' para salir.")
    while True:
        ok, frame = cam.read()
        if not ok:
            print("Se perdió la señal de la cámara.")
            break

        # HSV para detectar blanco (la “capa”/tela blanca)
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        mask_white = cv.inRange(hsv, LOWER_WHITE, UPPER_WHITE)

        # Limpiar la máscara (menos ruido, bordes más decentes)
        mask_white = cv.medianBlur(mask_white, 3)
        mask_white = cv.morphologyEx(mask_white, cv.MORPH_OPEN, KERNEL, iterations=1)
        mask_white = cv.morphologyEx(mask_white, cv.MORPH_DILATE, KERNEL, iterations=1)

        mask_inv = cv.bitwise_not(mask_white)

        # Lo que NO es blanco se queda del frame actual
        keep_fg = cv.bitwise_and(frame, frame, mask=mask_inv)

        # Donde SÍ es blanco, ponemos el fondo (imagen o capturado)
        put_bg = cv.bitwise_and(background, background, mask=mask_white)

        final = cv.add(keep_fg, put_bg)

        # Guardar
        out_orig.write(frame)
        out_final.write(final)

        # Mostrar en vivo
        cv.imshow("Invisibility (white key)", final)
        cv.imshow("Mask (debug)", mask_white)

        if cv.waitKey(1) & 0xFF == ord('q'):
            print("Cerrando por 'q'.")
            break

    cam.release()
    out_orig.release()
    out_final.release()
    cv.destroyAllWindows()
    print("Listo. Videos guardados en:", OUTPUT_DIR)
    print("- act4_original.mp4")
    print("- act4_invisibility.mp4")

if __name__ == "__main__":
    main()
