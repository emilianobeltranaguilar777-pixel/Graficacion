import cv2
import numpy as np
import os

# --- Configuración de salida ---
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Nombre de archivo de video y lienzo

VIDEO_PATH = os.path.join(OUTPUT_DIR, "actividad7_varita_magica.mp4")
IMG_PATH = os.path.join(OUTPUT_DIR, "actividad7_lienzo_final.png")

# --- Inicializar cámara ---
cam = cv2.VideoCapture(0)
if not cam.isOpened():
    raise RuntimeError("⚠️ No se pudo abrir la cámara, bro. Checa permisos o puerto.")

# --- Variables base ---
canvas = None
puntos = []

# --- Rango HSV para cada color detectable ---
colores_hsv = {
    "rojo1": ([0, 50, 50], [10, 255, 255]),
    "rojo2": ([170, 50, 50], [180, 255, 255]),
    "azul": ([100, 50, 50], [130, 255, 255]),
    "verde": ([40, 50, 50], [80, 255, 255]),
    "amarillo": ([20, 50, 50], [40, 255, 255]),
}

# --- Colores en BGR para dibujar ---
colores_bgr = {
    "rojo1": (0, 0, 255),
    "rojo2": (0, 0, 255),
    "azul": (255, 0, 0),
    "verde": (0, 255, 0),
    "amarillo": (0, 255, 255),
}

# --- Configurar grabación de video ---
fps = 20.0
ancho = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
alto = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_out = cv2.VideoWriter(VIDEO_PATH, fourcc, fps, (ancho, alto))

# ================================================================
# FUNCIONES
# ================================================================

def detectar_color(frame, hsv):
    """Detecta el color visible y devuelve su centroide (x, y)"""
    for nombre, (lower, upper) in colores_hsv.items():
        lower = np.array(lower)
        upper = np.array(upper)
        mask = cv2.inRange(hsv, lower, upper)

        # limpiar ruido
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contornos:
            mayor = max(contornos, key=cv2.contourArea)
            area = cv2.contourArea(mayor)
            if area > 300:
                M = cv2.moments(mayor)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.drawContours(frame, [mayor], -1, colores_bgr[nombre], 2)
                    cv2.circle(frame, (cx, cy), 10, colores_bgr[nombre], -1)
                    cv2.putText(frame, nombre.upper(), (cx - 30, cy - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, colores_bgr[nombre], 2)
                    return (cx, cy), colores_bgr[nombre]
    return None, None


# ================================================================
# LOOP PRINCIPAL
# ================================================================


ret, frame = cam.read()
if ret:
    canvas = np.zeros_like(frame)

while True:
    ret, frame = cam.read()
    if not ret:
        print("⚠️ Error al capturar video.")
        break

    frame = cv2.flip(frame, 1)  # espejo para controlarlo más fácil
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    pos, color = detectar_color(frame, hsv)

    # --- Dibujo dinámico ---
    if pos is not None:
        puntos.append(pos)
        if len(puntos) > 50:
            puntos.pop(0)
        for i in range(1, len(puntos)):
            cv2.line(canvas, puntos[i - 1], puntos[i], color, 8)
    else:
        puntos = []

    # Combinar video + lienzo
    resultado = cv2.addWeighted(frame, 0.7, canvas, 0.8, 0)

    # Agregar texto overlay
    cv2.putText(resultado, "Presiona 'c' para limpiar", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(resultado, "Presiona 'q' para salir", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Mostrar
    cv2.imshow("Varita Magica", resultado)
    cv2.imshow("Lienzo", canvas)

    # Guardar frame al video
    video_out.write(resultado)

    # Control de teclas
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    elif tecla == ord("c"):
        canvas = np.zeros_like(frame)
        puntos = []
        print("🧽 Lienzo limpiado")

# ================================================================
# CIERRE
# ================================================================

# Guardar la imagen final del lienzo
cv2.imwrite(IMG_PATH, canvas)

# Liberar recursos
cam.release()
video_out.release()
cv2.destroyAllWindows()

