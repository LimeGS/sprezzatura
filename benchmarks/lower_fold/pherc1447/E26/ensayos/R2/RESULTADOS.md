# PHerc1447 · E26 R2 · repetición local

**Decisión**. Mantener turn-slim como referencia, E24 experimental y Vast en pausa. Hay una solución local para una frontera y una explicación comprobada de los cruces del pliegue. No se verificaron dos vueltas completas ni mejora de lectura de tinta.

Visor A/B/C/D (`merged/comparacion.html`) · [Tablas](TABLAS.md) · [CSV](merged/measurements.csv) · [Origen de vértices](ORIGEN.md) · Inspección de capas (`capas.html`) · [Fibras](FIBRAS.md) · [Método](METODO.md)

## Qué convergió

Los [18 grupos](attempts.csv) de la repetición cubren las nueve coordenadas en dos geometrías con dos vueltas y dos parametrizaciones. Se completaron 36 registros de nivel. Con 12 nodos de margen hubo 32 soluciones convergentes, dos de ellas solo en el halo, dos casos sin superficie y dos sin convergencia. Ocho bloques quedaron emparejados. Siete aportan superficie propia. El verificador de piloto completo sigue en rojo. El ensayo de 14 nodos se informa por separado.

| ZYX y vuelta | Margen | A/B, iteraciones | C/D, iteraciones |
|---|---:|---:|---:|
| 169, 8, 5 · −91 | 12 | 1.673 | 211 |
| 168, 9, 5 · −91 | 12 | 3.600 sin converger | 3.600 sin converger |
| 168, 9, 5 · −91 | 14 | 918 | 3.321 |
| 168, 9, 5 · −90 | 14 | 413 | 214 |

Los 4.293.185 nodos del núcleo común de (168,9,5), incluidas sus caras límite, son idénticos entre ambos tamaños de halo, antes y después de E24. Ampliar el margen en dos nodos del campo equivale a cuatro vóxeles de CT por lado. La dependencia del dominio es real en esta comparación. No sabemos si el mismo cambio funcionará para otros pliegues. No se relajó la tolerancia.

En ese bloque con halo 14 el p95 de error de borde subió de 3,283 a 3,426 vóxeles para −90 y de 3,302 a 3,515 para −91. El área de A retenida a dos vóxeles de C fue 99,38 % y 99,57 %. En −90 el RMS ponderado aumentó de 24,57 % a 26,09 % y los pares con autointersección de 4 a 32. En −91 el RMS bajó de 9,92 % a 7,16 %. Ambas geometrías dieron cero cruces estrictos entre vueltas dentro del núcleo evaluado. Los resultados de sensibilidad (`sensitivity.json`) incluyen ambos presupuestos de margen. Vistas CT0 con halo para A −90 (`h14-AB90.png`), C −90 (`h14-CD90.png`), A −91 (`h14-AB91.png`) y C −91 (`h14-CD91.png`).

## Costura y continuidad

Corte X (`frontera.png`)

En X=3072 entre (168,8,5) y (168,8,6), se reconstruyeron juntos los dos núcleos y se dividió la malla por el plano exacto con índices compartidos. En la banda de ±8 vóxeles:

| Grupo y vuelta | Cruces en la interfaz | Aristas compartidas | RMS área nativa antes → después | p95 máximo de normales |
|---|---:|---:|---:|---:|
| A/B −90 | 443 → 0 | 682 | 0,90 → 1,27 % | 1,97° |
| A/B −91 | 474 → 0 | 634 | 1,35 → 1,78 % | 2,41° |
| C/D −90 | 523 → 0 | 682 | 1,11 → 1,26 % | 2,15° |
| C/D −91 | 520 → 0 | 634 | 1,18 → 1,32 % | 2,83° |

La máxima distancia de centroide a malla en ambos sentidos fue 0,524 vóxeles. Se preservó el área por triángulo de la solución conjunta al cortarla. No se detectaron normales opuestas al comparar con la cara más próxima ni aristas de incidencia mayor que dos en la banda. El corte exacto quedó emparejado. En la banda quedaron entre 39 y 41 aristas de incidencia uno, que incluyen otros bordes. El RMS nativo empeoró en los cuatro casos. E21 mantiene un RMS local inferior a 10⁻¹⁰ en fracción, a costa de separar muchas cartas. No se ha validado la continuidad entre cartas, las esquinas ni el cierre angular. Archivos join-*.npz, join-*.json y band-*.json.

## Regresiones y prototipos

En el lote original se replicó la dirección de los siete pares anteriores y se verificaron sus archivos de geometría, atlas y CT por SHA-256. En las 14 comparaciones de bloque y vuelta aumentó el p95 de borde con E24. Aumentó el error medio en 8 y la distorsión RMS en 9. La referencia está condicionada por la geometría de A y la selección de perfiles válidos.

En (169,9,5), la proyección UV solapada genera puentes artificiales cuando se conectan píxeles vecinos. El ejemplo reproducible (`capas.html`) muestra una arista de 297,23 vóxeles en lugar de 0,79. Al seguir las caras originales, los 804 cruces entre vueltas en el bloque pasaron a cero. El prototipo de aristas (`lift.json`) deja 12 triángulos sin correspondencia y 9 autointersecciones en −90. La subdivisión de la OBJ (`refined.json`) conserva su soporte y las muestras CT con halo, con cero cruces estrictos en C, aunque quedan solapamientos UV y triángulos muy finos.

Hay una comprobación adicional en la unión de (168,9,5) con margen 14 y (169,9,5) con margen 12. Los 733 pares entre −91 del primero y −90 del segundo en C/D implican una arista de −90 de más de 16 vóxeles. Un segundo método confirmó todos. Al sustituir solo −90 por el prototipo que sigue la conectividad del OBJ se detectaron cero. Resultado (`boundary_pairs.json`) y otras fronteras (`margin-interfaces.json`). La prueba no acredita la cobertura, ni resuelve los cruces dentro de cada vuelta entre bloques aplanados de forma independiente.

En la región D restringida a Z > 21.634, sobre 3.098 anclas brillantes de E23 para −91, hubo 472 posiciones próximas a ambas vueltas con la grilla C. Con la subdivisión de la OBJ de E24 hubo cero. Las asignables exclusivamente a −91 subieron de 2.410 a 2.881. El control de grilla dio 2.887. El dominio de la OBJ incluye halo. En la misma comparación de OBJ con halo, A obtuvo 2.888 y C 2.881. Ver las cuatro referencias por nivel y método (`anchor-study.json`).

## Controles y alcance

- Diez pruebas locales (`suite.log`), Ruff y los dos visores pasaron. Se hizo revisión independiente de solo lectura. No se modificó el repositorio Git. Se conservaron ensayos, fallos y cambios pendientes de la ronda previa. Sin instancia ni cargos.
- El lanzador original terminó con un error de comillas después de ejecutar los nueve trabajos al editarlo durante la ejecución. Se conservaron la versión previa y la corregida. La versión actual pasa sh -n. El estado del lote se reconstruyó de los códigos individuales, registros y huellas validadas. El control de (168,9,5) impidió que el lanzador ejecutara automáticamente C/D, que se ejecutaron por separado con el mismo runner y tampoco convergieron. Los tiempos de TABLAS.md para ese bloque cubren solo A/B. C/D adicionales tardaron 769,34 s. Inventario (`inventory.json`), verificación parcial (`verification.json`) y repetibilidad (`reproducibility.json`).
- No se agregó el caso de margen 14 al visor de margen 12. No se ejecutó el control de las vueltas completas, la calificación de entrega ni un ensayo GPU. Los artefactos R2 son privados y no cambian el paquete para Vast.
- Siguiente criterio de avance local: evaluar un halo uniforme o adaptativo sobre una muestra independiente de pliegues. Conservar el OBJ como soporte, validar la separación de cartas sin solapamiento y medir distorsión y continuidad al cruzar múltiples costuras. Las [trazas de fibras](FIBRAS.md) siguen siendo exploratorias. Ningún parámetro de E26 se eligió por su resultado en ese modelo.
