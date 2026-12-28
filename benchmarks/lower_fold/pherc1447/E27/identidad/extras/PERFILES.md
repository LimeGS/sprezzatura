# ¿Hay huecos en A −90?

Las 384 anclas siguen fuera de la cobertura a dos vóxeles. En **341** el primer cruce por proximidad del campo original queda a más de dos vóxeles del ancla y a dos o menos de A. El patrón favorece un desplazamiento relativo entre E23 y el nivel extraído. No determina cuál es la hoja correcta. De las otras 43, en 21 el cruce queda cerca de ambos, en cinco difiere de A y en 17 falta un cruce en la dirección probada.

La distancia al triángulo más próximo de A tiene mediana 4,285 y p95 6,388 vóxeles. El residuo absoluto mediano del nivel es 0,277 vueltas. En el ensamblado AB90 hay 9162 semiaristas de borde con pareja XYZ inversa y 3170 sin pareja. Las distancias mínimas respectivas a las anclas son 3,364 y 161,484 vóxeles. En ningún caso la mínima distancia al triángulo coincide con la de un borde a 10⁻⁶ vóxeles. No hay indicio de hueco con borde abierto local. Esto no excluye la omisión de una rama ni un salto entre hojas.

## Rayos de ±12 vóxeles

Se usa la dirección del gradiente por diferencias centradas a un vóxel de W/1,016 + ángulo en vueltas + 90. Se buscan cambios de signo cada 1/16 de vóxel con 35 pasos de bisección. A 1/32 se conservan los conteos y las raíces más cercanas a 10⁻⁸ vóxeles. Los extremos de intersección con el OBJ se consideran coincidentes si difieren en ≤10⁻⁴ vóxeles. Pueden escapar tangencias o cruces muy próximos.

| Cruces del campo | Sin corte en A | Único en A | Múltiple en A |
|---|---:|---:|---:|
| 0 | 16 | 0 | 1 |
| 1 | 0 | 313 | 1 |
| 2 | 0 | 2 | 42 |
| 3 | 0 | 9 | 0 |

En los 313 únicos compartidos la mediana de diferencia absoluta de profundidad es 0,329 vóxeles. En 311/324 cortes únicos de A el CT alcanza 80, sin garantía de identidad anatómica.

## Cinco casos sensibles al suavizado

Los índices E23 5816, 5817, 6075, 6337 y 6599 se agrupan en X 2896–2902, Y 5184–5186 y Z 21634–21636. La referencia raw pasa a 0,015–0,027 vóxeles. Las distancias son 2,49–5,21 en smooth, 2,60–5,21 en joint, 2,48–5,14 en A y 2,48–4,83 en C, sin cambio por ensamblar A o C. En los cinco rayos el campo original presenta tres cruces. Al aplicar solo a W una gaussiana de σ = 1 nodo y mantener los rayos fijos queda uno, a menos de 0,794 vóxeles del corte con A. Es una prueba de sensibilidad. Hace falta verificar en CT y por continuidad cuál de las ramas conservar.

Perfiles del campo y del CT (`profiles.png`)

## Repetición

Con R apuntando al ensayo E26 R2 y E27 a la carpeta del piloto, exportar ambas rutas absolutas. Desde una carpeta nueva con el entorno del piloto activo ejecutar

```sh
export PYTHONPATH="$R/code:$E27" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
src="$E27/identidad/extras"
c++ -O3 -std=c++20 -shared -fPIC "$R/code/kit-nativo/tools/recto_rays.cpp" -o rays.so
python "$src/probe.py" && python "$src/smooth.py" && python "$src/plot.py"
```

Perfiles por ancla (`profile.npz`) · Percentiles 0, 5, 50, 95 y 100 (`probe.json`) · Sensibilidad (`smooth.json`) · Controles (`controles.log`). La primera repetición de probe.py reprodujo exactamente el NPZ y el JSON. La revisión científica independiente reprodujo la partición 341/21/5/17 con pasos de 1/64 de vóxel y los cinco cambios de tres cruces a uno. La nueva clave root_beyond_2_near_A explicita el recuento de 341 usando la distancia entre cruce y superficie. La clave anterior root_and_A_beyond_2 comprueba que el rayo corta A y también da 341 aquí.
