import cv2 as cv
import os

# ================== Config ==================
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
VIDEO_PATH = os.path.join(OUTPUT_DIR, "cascade_basico.mp4")
SHOW_WINDOWS = True

# Ruta a tu cascade; si no está, usamos el que trae OpenCV
CASCADE_PATH = os.path.join(os.path.dirname(__file__), "..", "cascade", "haarcascade_frontalface_alt2.xml")
if not os.path.exists(CASCADE_PATH):
    CASCADE_PATH = os.path.join(cv.data.haarcascades, "haarcascade_frontalface_default.xml")

face_cascade = cv.CascadeClassifier(CASCADE_PATH)


# ================== Cámara y video ==================
cam = cv.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("No se pudo abrir la cámara.")

w = int(cam.get(cv.CAP_PROP_FRAME_WIDTH))
h = int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))
fps = 20.0
fourcc = cv.VideoWriter_fourcc(*"mp4v")
out = cv.VideoWriter(VIDEO_PATH, fourcc, fps, (w, h))

print("Detectando rostros... (q para salir)")
while True:
    ok, frame = cam.read()
    if not ok:
        print("Se perdió la señal de cámara.")
        break

    gris = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    # detectMultiScale: (imagen, escala, vecinos)
    rostros = face_cascade.detectMultiScale(gris, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w0, h0) in rostros:
        # caja verde
        cv.rectangle(frame, (x, y), (x + w0, y + h0), (0, 255, 0), 2)
        # círculo azul centrado
        cx = x + w0 // 2
        cy = y + h0 // 2
        r  = max(w0, h0) // 2
        cv.circle(frame, (cx, cy), r, (255, 0, 0), 2)

    # sello de texto
    cv.putText(frame, "Cascade Basico", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)

    # grabamos el frame
    out.write(frame)

    if SHOW_WINDOWS:
        cv.imshow("rostros", frame)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break
    else:
        # sin GUI: corta con 'q' no disponible; para demo, capturamos ~10s
        pass

cam.release()
out.release()
cv.destroyAllWindows()
print(f"✅ Video guardado en: {VIDEO_PATH}")
