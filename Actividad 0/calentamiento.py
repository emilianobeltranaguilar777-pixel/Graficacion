import cv2 as cv

# Cargar imagen en escala de grises
image = cv.imread('404-page_not_found.png', 0)

# Mostrar imagen en ventana emergente
cv.imshow('First Image', image)
cv.waitKey()
cv.destroyAllWindows()
