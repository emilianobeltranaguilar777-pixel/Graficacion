import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

def crear_mr_robot_pixel_art():
    """
    Genera una imagen tipo pixel art del rostro de Mr. Robot.
    Cada valor representa un color en escala de grises (0-255).
    """

    # Tamaño de la imagen base
    alto, ancho = 40, 40
    img = np.full((alto, ancho), 255, dtype=np.uint8)  # Fondo blanco

    # Colores
    NEGRO = 0
    GRIS_OSCURO = 80
    GRIS = 150
    BLANCO = 255

    # Cabeza (forma tipo máscara)
    cabeza = [
        (10, range(12, 28)),
        (11, range(10, 30)),
        (12, range(9, 31)),
        (13, range(8, 32)),
        (14, range(8, 32)),
        (15, range(8, 32)),
        (16, range(9, 31)),
        (17, range(10, 30)),
        (18, range(12, 28)),
    ]
    for y, xs in cabeza:
        for x in xs:
            img[y, x] = GRIS

    # Ojos
    ojos = [
        (14, [15, 24]),
        (15, [15, 24]),
        (16, [15, 24]),
    ]
    for y, xs in ojos:
        for x in xs:
            img[y, x] = BLANCO

    # Cejas
    for x in range(13, 18):
        img[13, x] = NEGRO
    for x in range(22, 27):
        img[13, x] = NEGRO

    # Bigote clásico
    bigote = [
        (20, range(12, 17)),
        (20, range(23, 28)),
        (21, range(11, 18)),
        (21, range(22, 29)),
        (22, range(10, 30)),
    ]
    for y, xs in bigote:
        for x in xs:
            img[y, x] = NEGRO

    # Boca
    for x in range(16, 24):
        img[25, x] = GRIS_OSCURO
    for x in range(17, 23):
        img[26, x] = GRIS_OSCURO

    # Contorno de la cara
    contorno = [
        (9, range(13, 27)),
        (19, range(11, 29)),
        (27, range(14, 26)),
    ]
    for y, xs in contorno:
        for x in xs:
            img[y, x] = NEGRO

    return img

def mostrar_mr_robot(imagen):
    """Muestra la imagen con OpenCV y matplotlib."""
    factor = 12
    alto, ancho = imagen.shape
    imagen_escalada = cv.resize(imagen, (ancho * factor, alto * factor),
                                interpolation=cv.INTER_NEAREST)

    cv.imshow('Mr. Robot - Pixel Art', imagen_escalada)

    plt.figure(figsize=(8, 8))
    plt.imshow(imagen, cmap='gray', interpolation='nearest')
    plt.title('Mr. Robot - Pixel Art', fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.show()

    return imagen_escalada

def analizar_imagen(imagen):
    """Muestra datos básicos de la imagen."""
    print("=========================================")
    print("ANÁLISIS DE LA IMAGEN - MR. ROBOT")
    print("=========================================")
    print(f"Dimensiones: {imagen.shape[1]}x{imagen.shape[0]} px")
    print(f"Tamaño en memoria: {imagen.nbytes} bytes")
    print(f"Tipo: {imagen.dtype}")
    print(f"Colores únicos: {len(np.unique(imagen))}")

def guardar_imagen(imagen, nombre='mr_robot_pixel_art.png', escala=15):
    """Guarda la imagen escalada como PNG."""
    alto, ancho = imagen.shape
    imagen_hd = cv.resize(imagen, (ancho * escala, alto * escala),
                          interpolation=cv.INTER_NEAREST)
    cv.imwrite(nombre, imagen_hd)
    print(f"Imagen guardada como {nombre} ({ancho*escala}x{alto*escala} px)")

def main():
    """Función principal."""
    print("Generando pixel art de Mr. Robot...\n")

    mr_robot = crear_mr_robot_pixel_art()
    analizar_imagen(mr_robot)
    guardar_imagen(mr_robot)
    mostrar_mr_robot(mr_robot)

    print("\nProceso completado correctamente.")
    cv.waitKey(0)
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()
