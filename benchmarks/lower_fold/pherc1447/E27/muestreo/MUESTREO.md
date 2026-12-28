# PHerc1447 · E27 · Continuidad del muestreo

**Con el lector geométrico, ambos lados de las 15.477 aristas del núcleo dan el mismo nivel de gris.** El archivo PNG por sí solo conserva el salto. Para verlo corregido, el visor o el renderizador tiene que consultar el lector [SeamSampler](sampler.py) junto con los dos archivos full del atlas. Se mantuvieron las coordenadas XYZ, UV, la conectividad, la máscara y el PNG de entrada.

Dos lecturas de la misma arista de A −91 (`perfil.png`)

La imagen muestra una diferencia de 79 niveles en el centro de la arista 2251. Se eligió el caso extremo entre los pares de A −91 con valores PNG válidos en las 401 posiciones consultadas. Los cinco puntos de comprobación usan otra implementación y una lectura independiente del mismo CT. Datos en `example.json`.

## Reproducción del problema y control

Se verificó la identidad de mesh.npz y CT0.png de cada atlas de ensemble. En cada pareja de twin_uv_px se invirtió el recorrido del segundo lado. Se tomaron centros de píxel en coordenadas enteras y la interpolación bilineal del gris premultiplicado por el alfa. Se dividió por el alfa interpolado solo cuando superaba 10⁻⁶. La caja del núcleo y los criterios se fijaron en [el protocolo](PROTOCOLO.md). Se cuentan los extremos y el punto medio de cada arista cuyo punto medio XYZ pertenece al núcleo. Un vértice compartido por varias aristas puede aparecer más de una vez.

| Geometría | Pares de muestras | Falta al menos un lado en PNG | p95 del salto PNG¹ | Máximo PNG¹ | Máximo con el lector |
|---|---:|---:|---:|---:|---:|
| A −90 | 13.353 | 961 | 20,075 | 85,024 | 0 |
| A −91 | 9.972 | 693 | 19,525 | 87,000 | 0 |
| C −90 | 13.209 | 988 | 19,430 | 77,270 | 0 |
| C −91 | 9.897 | 696 | 19,704 | 66,015 | 0 |

¹ Diferencia absoluta de gris de 0 a 255, solo donde ambos lados tienen soporte. El lector cubre las 46.431 comparaciones. Antes faltaba al menos un lado en 3.338. Las diferencias de la imagen plana son compatibles con comparar dos entornos de píxel distintos, aunque la posición 3D sea idéntica. Ver control A −90 (`reference-AB90.json`), A −91 (`reference-AB91.json`), C −90 (`reference-CD90.json`) y C −91 (`reference-CD91.json`).

## Cómo se consulta

Para cada par se recuperan sus dos caras de origen y las esquinas en orden común. El parámetro t va de 0 a 1 en la dirección del lado 0. El parámetro inward es el peso baricéntrico del vértice opuesto al borde. No representa distancia en píxeles. A igual inward positivo, los dos lados describen puntos físicos distintos. En las caras de la costura se interpola el CT a partir de los ocho valores nativos de cada celda alcanzable. El resultado en un segmento es cúbico por intervalos de celda, sin ajuste de curvas. Paso nativo de 8,64 µm. El lector de consulta solo requiere NumPy, Pillow y los archivos guardados. No usa red.

La primera prueba, band-*, cubre costuras entre bloques. La comprobación posterior encontró discontinuidades adicionales en cortes UV entre caras de un mismo bloque y duplicados de borde de los OBJ. La versión **full-*** también cubre estas aristas. Se exigen dos incidencias opuestas y posiciones idénticas. La tabla de consulta conserva los índices separados. No modifica la conectividad.

La versión amplia contiene 778.271 valores nativos de CT en total entre los cuatro atlas. Sus cuatro archivos NPZ ocupan 2.491.019 bytes comprimidos. La zona de CT puro comprende 41.634 caras. Otras 67.038 forman una transición al PNG. Las marcas binarias de los vértices se interpolan sobre cada triángulo. El peso del CT es 3w² − 2w³ para la marca interpolada w. El peso del PNG es el complemento multiplicado por el soporte del alfa reescalado de [10⁻⁶, 1] a [0, 1]. Se normaliza la suma. El lector devuelve por separado el alfa original y la fracción de CT. Una posición geométrica sin muestra PNG puede tener una lectura de CT válida. Se devuelve NaN si ambas contribuciones son nulas. Nunca se extiende el soporte a una posición sin cara.

Desde esta carpeta, con E apuntando a E27, se puede ejecutar el siguiente ejemplo.

```python
import os
from pathlib import Path
from sampler import SeamSampler

folder = Path(os.environ["E"]) / "ensemble" / "AB91"
s = SeamSampler.open(folder, "full-AB91.npz")
centro = s.edge(2251, [0, 1], 0.5)
print(centro["png_gray"], centro["value"], centro["png_alpha"])
interior = s.edge(2251, 0, 0.4, inward=0.2)
corte = s.cut("chart", 0, [0, 1], 0.25)
```

Se necesita también el JSON del mismo nombre. Se validan las huellas de la imagen, malla y parche. Para otros cortes usar cut con original o chart. Para una cara arbitraria usar face con el índice global de triángulo y pesos en el orden de sus tres esquinas, o uv con ese índice y posición XY en el atlas empaquetado. Los índices comienzan en cero. No se busca la carta más cercana. Para el ensayo AB90-repair usar exclusivamente full-AB90-repair. En esta versión, la modificación de XYZ quedó fuera de todas las caras que usa la banda y se repitió la comprobación.

## Validación y límites

- Cinco posiciones interiores adicionales por arista, en t = 0,071 / 0,263 / 0,419 / 0,677 / 0,931. El PNG no cubrió ambos lados en 2.905 de las 77.385 comparaciones. El lector dio cero diferencia y cero ausencias en todas. También se evaluaron las mismas fracciones con inward de 0,173 y 0,583. El máximo error de gris en el borde y dentro de las dos caras fue inferior a 5 × 10⁻¹⁰ frente a otra lectura de los fragmentos originales y scipy.ndimage.map_coordinates de orden 1. No son anotaciones anatómicas independientes.
- Al aproximarse desde ambas caras con inward de 10⁻⁹ en t = 0,419, la diferencia máxima entre lados fue inferior a 4,3 × 10⁻⁷. Una validación adicional mediante UV recuperó los valores por baricéntricas a menos de 5,5 × 10⁻¹⁰. La continuidad se refiere al valor y no a la derivada.
- Se revisaron con la guarda 15.821 aristas entre bloques, 996 cortes UV, 450 aristas de borde duplicadas en el mismo bloque y 162.483 adyacencias ordinarias cercanas a la banda. A t = 0,629 todas dieron cero diferencia y ninguna ausencia en full. La prueba unitaria revisa cinco posiciones adicionales de los cortes UV y de borde. No se cerró el límite exterior de los ocho bloques.
- La transición conserva error respecto al CT. En una muestra por cara de transición, con pesos 0,197 / 0,311 / 0,492, el p95 del error de gris pasó de 3,444 a 1,988 en A −90, de 3,165 a 1,843 en A −91, de 3,476 a 2,015 en C −90 y de 3,201 a 1,853 en C −91. El error máximo residual fue 26,147. Fuera de la banda se comprobó que 31.608 consultas mantienen el valor del PNG. El soporte fuera de estas muestras no está certificado.
- La prueba garantiza correspondencia con la representación de CT en la geometría entregada. No prueba que la superficie esté sobre la hoja correcta ni mejora la legibilidad por sí sola. El resto del rollo y el cierre angular quedan fuera del piloto.

Las mediciones están en verification-full-*.json y adjacent-full-*.json. El registro `tests.log` incluye las seis pruebas y Ruff. Se guardó la evidencia de la prueba preliminar y se mantuvo AB90-repair fuera de los totales.

## Repetición

Copiar los scripts a una carpeta nueva con E apuntando a la carpeta privada E27 y R a E26/ensayos/R2. Usar rutas absolutas y el entorno Python 3.12 de E26 con el caché original. Las imágenes y mallas deben seguir en ensemble.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python reference.py
python build_band.py
python verify.py
python edges.py
python extend.py
python seam_profile.py
python -m unittest -v test_sampling
```
