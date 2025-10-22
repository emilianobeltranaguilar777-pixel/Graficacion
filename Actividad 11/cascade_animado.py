import cv2 as cv
import numpy as np
import os

# ================== Config ==================
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
VIDEO_PATH = os.path.join(OUTPUT_DIR, "cascade_animado.mp4")
SHOW_WINDOWS = True

# Cascade: tu archivo o el default de OpenCV
CASCADE_PATH = os.path.join(os.path.dirname(__file__), "..", "cascade", "haarcascade_frontalface_alt2.xml")
if not os.path.exists(CASCADE_PATH):
    CASCADE_PATH = os.path.join(cv.data.haarcascades, "haarcascade_frontalface_default.xml")

face_cascade = cv.CascadeClassifier(CASCADE_PATH)
if face_cascade.empty():
    raise RuntimeError("No se pudo cargar el cascade de rostro. Revisa la ruta/instalación.")

# ================== Cámara/Video ==================
cam = cv.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("No se pudo abrir la cámara.")

w = int(cam.get(cv.CAP_PROP_FRAME_WIDTH))
h = int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))
fps = 20.0
fourcc = cv.VideoWriter_fourcc(*"mp4v")
out = cv.VideoWriter(VIDEO_PATH, fourcc, fps, (w, h))

mouth_size = 0.0  # 0=cerrada, 1=abierta full

while True:
    ok, img = cam.read()
    if not ok:
        break

    gris = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gris, 1.3, 5)

    for (x, y, w0, h0) in faces:
        # factor de escala pa' que el dibujo se adapte al tamaño del rostro
        scale = max(0.5, min(((w0 + h0) / 2) / 150.0, 2.0))
        res = int((w0 + h0) / 8)

        # ---- Región de boca (parte baja del rostro) ----
        my = y + int(h0 * 0.65)
        mh = int(h0 * 0.3)
        mx = x + int(w0 * 0.3)
        mw = int(w0 * 0.4)

        # si cae dentro del frame, analizamos “oscuridad” (boca abierta)
        if my + mh < gris.shape[0] and mx + mw < gris.shape[1]:
            mouth_roi = gris[my:my+mh, mx:mx+mw]
            _, thresh = cv.threshold(mouth_roi, 50, 255, cv.THRESH_BINARY_INV)
            dark = cv.countNonZero(thresh)
            total = mouth_roi.size
            ratio = dark / total if total > 0 else 0.0

            # suavizado “a ojo”: sube/baja gradualmente
            if ratio > 0.25:
                mouth_size = min(mouth_size + 0.2, 1.0)
            else:
                mouth_size = max(mouth_size - 0.2, 0.0)

        # ---- Marco rostro ----
        thick = max(2, int(5 * scale))
        cv.rectangle(img, (x, y), (x + w0, y + h0), (234, 23, 23), thick)
        cv.rectangle(img, (x, y + h0 // 2), (x + w0, y + h0), (0, 255, 0), thick)

        # ---- Ojos ----
        eye_r_out = max(10, int(19 * scale))
        eye_r_in  = max(8, int(18 * scale))
        pupil_r   = max(2, int(5 * scale))

        # ojo izq
        cv.circle(img, (x + int(w0 * 0.3), y + int(h0 * 0.4)), eye_r_out, (0, 0, 0), max(1, int(2 * scale)))
        cv.circle(img, (x + int(w0 * 0.3), y + int(h0 * 0.4)), eye_r_in, (255, 255, 255), -1)
        cv.circle(img, (x + int(w0 * 0.3), y + int(h0 * 0.4)), pupil_r, (0, 0, 255), -1)
        # ojo der
        cv.circle(img, (x + int(w0 * 0.7), y + int(h0 * 0.4)), eye_r_out, (0, 0, 0), max(1, int(2 * scale)))
        cv.circle(img, (x + int(w0 * 0.7), y + int(h0 * 0.4)), eye_r_in, (255, 255, 255), -1)
        cv.circle(img, (x + int(w0 * 0.7), y + int(h0 * 0.4)), pupil_r, (0, 0, 255), -1)

        # ---- Boca animada ----
        mouth_thick = max(5, int(10 * scale))
        cx = x + int(w0 * 0.5)
        cy = y + int(h0 * 0.75)

        if mouth_size > 0.3:
            rx = max(10, int(20 * scale * (1 + mouth_size * 0.5)))
            ry = max(5, int(12 * scale * mouth_size))
            cv.ellipse(img, (cx, cy), (rx, ry), 0, 0, 180, (0, 0, 255), mouth_thick)
        else:
            cv.line(img, (x + int(w0 * 0.4), cy), (x + int(w0 * 0.6), cy), (0, 0, 255), mouth_thick)

        # ---- Orejas (elipses) ----
        ear_size = (max(5, int(res // 2 * scale / 2)), max(10, int(res * scale / 2)))
        cv.ellipse(img, (x + int(w0 * 0.001), y + int(h0 * 0.6)), ear_size, 0, 0, 360, (147, 66, 245), thick)
        cv.ellipse(img, (x + int(w0 * 0.999), y + int(h0 * 0.6)), ear_size, 0, 0, 360, (147, 66, 245), thick)

        # ---- Nariz (círculo) ----
        nose_r = max(5, int(res // 5 * scale))
        cv.circle(img, (x + int(w0 * 0.5), y + int(h0 * 0.5)), nose_r, (0, 255, 255), -1)

        # ---- Sombrero (rectángulos) ----
        brim_h  = max(15, int(h0 * 0.15 * scale))
        crown_h = max(40, int(h0 * 0.4  * scale))
        crown_w = int(w0 * 0.7)

        cv.rectangle(img, (x - int(w0 * 0.15), y - brim_h), (x + w0 + int(w0 * 0.15), y), (0, 0, 0), -1)
        crown_x = x + int(w0 * 0.15)
        cv.rectangle(img, (crown_x, y - brim_h - crown_h), (crown_x + crown_w, y - brim_h), (0, 0, 0), -1)
        band_h = max(8, int(h0 * 0.08 * scale))
        cv.rectangle(img, (crown_x, y - brim_h - band_h), (crown_x + crown_w, y - brim_h), (180, 50, 50), -1)

    # sello de texto
    cv.putText(img, "Cascade Animado", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)

    # grabar
    out.write(img)

    if SHOW_WINDOWS:
        cv.imshow("rostro animado", img)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break

cam.release()
out.release()
cv.destroyAllWindows()
print(f"✅ Video guardado en: {VIDEO_PATH}")
