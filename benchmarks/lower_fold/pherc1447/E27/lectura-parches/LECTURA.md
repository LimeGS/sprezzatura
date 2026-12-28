# Lectura del CT en los cortes de los parches ARAP

Se construyó una banda de CT para cada uno de los dos [atlas ARAP primarios](../parches/ARAP.md). En los **68.532 cortes** con guarda, el lector obtuvo el mismo gris a ambos lados en las 548.256 comparaciones. El error máximo frente a una segunda lectura trilineal del CT original fue inferior a 8,53 × 10⁻¹⁴ niveles. La correspondencia funciona a través de los cortes. Sigue haciendo falta recorrer cartas distintas para leer la superficie.

## Cortes nuevos respecto de turn-slim

| Atlas | Aristas nuevas | Pares evaluados | Falta algún lado al usar PNG | Salto p95 en PNG | Salto máximo en PNG | Ausencias y salto máximo con banda |
|---|---:|---:|---:|---:|---:|---:|
| A −90 | 37.086 | 296.688 | 42.961 | 20,85 | 103,74 | 0 |
| A −91 | 30.952 | 247.616 | 35.046 | 19,87 | 89,69 | 0 |

Un corte se cuenta como nuevo si la misma arista tenía coordenadas UV coincidentes en ambos extremos del atlas de referencia y ahora difiere al menos uno. Estos 68.038 cortes son parte del total. Las ocho posiciones corresponden a ambos extremos, el punto medio y las fracciones 0,071, 0,263, 0,419, 0,677 y 0,931. Un vértice común puede intervenir varias veces. El salto es la diferencia absoluta en gris de 0 a 255, con interpolación bilineal y normalización por el alfa de la textura. Los percentiles de PNG requieren que ambos lados tengan soporte.

## Todas las aristas separadas del atlas

| Atlas | Cortes interiores del OBJ | Cortes entre bloques | Pares evaluados | Falta algún lado en PNG | Salto p95 en PNG |
|---|---:|---:|---:|---:|---:|
| A −90 | 37.088 | 304 | 299.136 | 43.316 | 20,83 |
| A −91 | 30.986 | 154 | 249.120 | 35.256 | 19,88 |

Se comparan las aristas interiores por índice con dos caras de orientaciones opuestas y las parejas explícitas entre bloques en las mallas de partida (`../ensemble/`). La verificación exige extremos XYZ exactamente iguales en orden inverso. La prueba adicional de 51 y 183 pares de semiaristas duplicadas dentro de un mismo OBJ también dio cero diferencias con el lector. Esos duplicados quedan fuera de los totales.

La banda almacena 1.134.314 y 1.017.902 intensidades nativas respectivamente, extraídas por dirección XYZ con control de las huellas de los fragmentos. El paso del CT es 8,64 µm. Se reutilizó [SeamSampler](../muestreo/sampler.py) con las UV y texturas de ARAP. La referencia independiente vuelve a los fragmentos en orden ZYX y usa scipy.ndimage.map_coordinates. Los resultados completos están en −90 (`check-AB90.json`) y −91 (`check-AB91.json`). Las huellas y tamaños de las bandas están en `AB90.json` y `AB91.json`.

El ensayo se limita a la coincidencia del gris al cruzar por la arista exacta. No mide la derivada, el error de la transición al PNG ni la legibilidad de la tinta. No cambia el PNG, la topología, los cortes, la geometría 3D ni la distorsión. Los archivos corresponden únicamente al ajuste primario de los parches. El visor (`../visor.html`) permite recorrer 28 ejemplos en «Cortes de los parches». En cada bloque con núcleo se eligió el mayor salto de PNG con ambos lados disponibles en el centro y el primer caso con algún lado ausente. La sección «Costuras» corresponde a los ensamblados de referencia y al derivado reparado.

## Consulta

Desde esta carpeta, usar Python de E26 con NumPy y Pillow. El lector necesita ambas carpetas de resultados, ensemble y parches, y las bandas NPZ y JSON. Para consultar una banda basta la entrega privada de E27.

```sh
export E="$(cd .. && pwd)"
export PYTHONPATH="$E/muestreo" PYTHONDONTWRITEBYTECODE=1
python - <<'PY'
import numpy as np
from arap_read import reader
s = reader("AB91")
i = int(np.flatnonzero(s.patch["is_new"])[0])
p = s.cut("chart", i, [0, 1], 0.5)
print(p["png_gray"], p["value"], p["xyz_vox"])
PY
```

El método cut usa un índice de pareja y una fracción medida según el primer lado. Para los duplicados del OBJ usar original en lugar de chart. Para las costuras entre bloques se conserva también el método edge con la numeración del ensamblado original.

## Reproducción

Con E fijada como arriba, R apuntando a la carpeta E26/ensayos/R2 y el caché original de CT, copiar ambos archivos Python a una carpeta nueva. Desde allí ejecutar con SciPy y pytest en el entorno.

```sh
export E R PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$E/muestreo"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python arap_read.py AB90 AB91
python -m pytest -p no:cacheprovider -q test_arap_read.py
```

La segunda ejecución reprodujo ambos NPZ byte a byte y todos los valores de los cuatro JSON salvo tiempo y memoria. Las cinco pruebas (`tests.log`) comprueban el rechazo de un extremo desplazado una unidad de redondeo y las 4.530 y 3.416 costuras explícitas, incluidas las ya unidas en el plano. También verifican las etiquetas de las cartas y cada corte. La revisión encontró que la primera versión del lector exponía etiquetas y desplazamientos de la malla previa. La prueba de regresión (`../executed/lectura-parches/regression.log`) falló en ambas vueltas. El lector actual expone las etiquetas de metric.npz y omite shift_xy. Se repitió la comprobación (`confirmacion.log`). Las bandas y perfiles guardados permanecieron idénticos. El registro (`run.log`) indica 6,10 s en la primera ejecución. El sistema impidió que time consultara kern.clockrate. El valor máximo de memoria de proceso registrado en Python fue 1,50 GB. [Protocolo](PROTOCOLO.md).
