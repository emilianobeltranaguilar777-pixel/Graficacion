
# Apuntes de Clase 
Estos apuntes son un recordatorio rápido de fórmulas.

## 1. Líneas
- **Ecuación paramétrica:** P(t) = P0 + t (P1 - P0), t ∈ [0,1].
- **DDA:** incrementos fraccionarios; fácil de implementar, bonito para entender.
- **Bresenham:** aritmética entera; rápido y preciso para raster.

## 2. Circunferencia (Midpoint)
- Centro (xc, yc), radio r.
- Decisión: `d = 1 - r` y se actualiza con simetría de 8 octantes.

## 3. Transformaciones 2D
- Traslación T(tx, ty)
- Rotación R(θ)
- Escalado S(sx, sy)
- **Homogéneas:** matrices 3x3 para componer T·R·S sin dramas.

## 4. Window–Viewport
- Normaliza a [0,1] y luego escala a la ventana destino. Aguas con invertir ejes.

## 5. Paramétricas
- **Bézier cúbica:** B(t) = Σ C(3,k) (1−t)^{3−k} t^k Pk
- **Lissajous:** x = A sin(a t + δ), y = B sin(b t)

> Consejo compa: documenta con dibujitos y numera tus pasos; tu "yo del futuro" te lo va a agradecer.
