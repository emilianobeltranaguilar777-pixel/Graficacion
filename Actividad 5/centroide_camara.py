import cv2 as cv
import numpy as np
import os

# Config
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
AREA_MIN = 500            # filtra basura pequeñita
SHOW_WINDOWS = True       # ponlo en False si Wayland/Qt te anda troleando
FPS = 20.0

cam = cv.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("No se pudo abrir la cámara.")

w = int(cam.get(cv.CAP_PROP_FRAME_WIDTH))
h = int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))
size = (w, h)
fourcc = cv.VideoWriter_fourcc(*"mp4v")
out_proc = cv.VideoWriter(os.path.join(OUTPUT_DIR, "act5_centroides_cam.mp4"),
                          fourcc, FPS, size)

print("Detectando centroides... (q para salir)")
while True:
    ok, frame = cam.read()
    if not ok:
        print("Sin señal de cámara, cerrando.")
        break

    frame = cv.flip(frame, 1)  # espejo pa’ que no te confundas
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)

    # Umbral adaptativo: aguanta variaciones de luz
    thr = cv.adaptiveThreshold(blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv.THRESH_BINARY_INV, 11, 2)

    contornos, _ = cv.findContours(thr, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    vis = frame.copy()

    for c in contornos:
        area = cv.contourArea(c)
        if area < AREA_MIN:
            continue
        M = cv.moments(c)
        if M["m00"] == 0:
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv.drawContours(vis, [c], -1, (0, 255, 0), 2)
        cv.circle(vis, (cx, cy), 8, (255, 0, 0), -1)
        cv.putText(vis, f"({cx},{cy})", (cx - 40, cy - 20),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv.putText(vis, f"Area:{int(area)}", (cx - 40, cy + 25),
                   cv.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    out_proc.write(vis)

    if SHOW_WINDOWS:
        cv.imshow("Centroides (cam)", vis)
        cv.imshow("Umbral", thr)
        if cv.waitKey(1) & 0xFF == ord('q'):
            print("Cierre por 'q'.")
            break
    else:
        pass

cam.release()
out_proc.release()
cv.destroyAllWindows()
print("Video guardado ")
