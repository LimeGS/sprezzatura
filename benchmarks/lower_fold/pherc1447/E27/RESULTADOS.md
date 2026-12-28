# PHerc1447 · E27 · piloto de las vueltas −90 y −91

**Decisión. Mantener turn-slim sin fibras ni E24 como referencia. No escalar todavía a una hoja completa.** Se separaron las caras cuyos interiores se superponían en la proyección del piloto y el ensamblado enlaza las costuras de los ocho bloques contiguos. La distorsión del plano y la cantidad de cortes siguen impidiendo una lectura continua. No se contrató ninguna instancia.

Visor de CT y costuras (`visor.html`) · [Validación de los cuatro brazos](VALIDACION.md) · Comparación por parches (`parches/comparacion.png`) · Comparación del pliegue (`pliegue.png`) · [Atlas por caso](atlas.csv) · [Perfiles CT](CT.csv) · [Procedimiento](REPETIR.md) · [Presupuesto condicional](VAST.md)

Las dos preimágenes del píxel de control (`pliegue.png`)

## Repetición desde el campo

Se verificaron los 36 casos de las nueve coordenadas y sus dos vueltas. Los 236 productos comparables coincidieron byte por byte con E26 R2 para los márgenes indicados. Los cuatro brazos están en [ABCD.csv](ABCD.csv). Los 16 casos con superficie propia por brazo explican la diferencia entre reducir la distorsión y obtener una página legible. E21 satisface el 1 % en B y D sobre la grilla mediante 10.138 y 9.843 tiras independientes. El análisis que sigue se concentra en conservar el OBJ.

## Qué queda resuelto

- **Topología y UV.** Las 34 mallas de A y C incluyen halo. Los dos niveles vacíos de −91 se cuentan aparte. La lectura posterior a la exportación confirmó exactamente las XYZ, normales e índices de todas las 5.475.910 caras. De 434.932 pares de caras con interiores UV superpuestos quedaron cero. Se separaron 166 cartas y se cortaron 2.309 aristas solo en textura. No se introdujeron inversiones. Los cortes suman 34,95 mm incluyendo márgenes y geometrías repetidas.
- **Muestreo.** Las 7.601.120 muestras del OBJ terminaron en direcciones unívocas a 8,64 µm. La comparación entre la primera preimagen y el atlas recuperó 81.894 direcciones antes ocultas. La primera proyección tiene 57 posiciones adicionales frente a la máscara de grilla del CLI. Son efectos de etapas distintas. Hay 662.767 caras sin centro de píxel en su interior o borde. Se preservan geométricamente. Estas cifras no estiman cuánta superficie real del rollo se recuperó. [Comprobaciones](verified-geometry.json).
- **Costuras.** De 48 comparaciones de fronteras, 34 tenían superficie a ambos lados y las otras 14 estaban vacías. En el [derivado ensamblado](costuras/COSTURAS.md) se emparejaron 15.477 aristas en núcleo y se verificaron 32 encuentros de tres o cuatro bloques. Ningún borde artificial quedó sin pareja en el núcleo. No hubo cruces estrictos entre bloques ni entre vueltas. El ajuste máximo de extremos fue de 0,749 vóxeles. No se detectó área perdida a más de dos vóxeles por centroides. La elección del límite de propiedad se ajustó en el propio piloto.
- **Continuidad visual.** Los PNG dejan saltos p95 de 19,43 a 20,08 niveles de gris. El [lector de costura](muestreo/MUESTREO.md) volvió al CT sobre la malla. Dio cero diferencias y cero ausencias en 46.431 comparaciones de extremos y centros y 77.385 posiciones interiores adicionales. El visor muestra perfiles calculados con ese lector. Los PNG siguen siendo las imágenes de base. En la transición fuera del borde queda un error máximo de 26,147 niveles. No se ha validado el cierre angular.

## Qué impide escalar

| A en los ocho bloques con guarda | −90 | −91 |
|---|---:|---:|
| Caras seleccionadas | 870.542 | 789.045 |
| Componentes UV conexos del ensamblado | 69 | 88 |
| Componentes con centroide en el núcleo | 26 | 28 |
| Distorsión RMS ponderada por área | 31,73 % | 22,89 % |
| Diferencia p95 de longitud en la costura, píxeles | 1,221 | 0,382 |
| Autointersecciones estrictas residuales sin índice común | 1 | 0 |
| RMS auxiliar con límite del 1 % por cara | 0,1883 % | 0,1882 % |
| Cartas con ese límite | 7.466 | 7.357 |
| Aristas cortadas con ese límite | 269.602 | 243.188 |

El atlas por traslación conserva la distorsión inicial. En C −90 del pliegue aislado la RMS llega a 48,67 %. En el despliegue de −90 (`intrinsic/AB90/report.json`) y de −91 (`intrinsic/AB91/report.json`) la reducción de distorsión se paga con cortes en más del 20 % de aristas interiores. Las cartas no acreditan continuidad para lectura. El recuento de [componentes](components.json) distingue zonas desconectadas dentro de la misma etiqueta tras recortar el halo. En una arista de A −91 las normales ya diferían 90,09° antes y después de coser.

El [ajuste local por parches](parches/ARAP.md) ofrece un resultado intermedio. Reduce la RMS a 5,33 % en −90 y 4,89 % en −91. Conserva juntas en el plano 4.226 de 4.530 costuras y 3.262 de 3.416, contando la guarda. Aún divide esas superficies en 2.813 y 2.181 cartas. En más del 55 % del área, la distorsión supera el 1 %. Mantiene las XYZ y las caras de las dos mallas ensambladas de referencia. No se aplicó sobre la reparación.

En un ensayo posterior recalculamos [el lector de CT para los parches](lectura-parches/LECTURA.md). En los 68.532 cortes, incluidos los 68.038 nuevos, las 548.256 comparaciones devolvieron idéntico gris en ambos lados. Al consultar solo el PNG faltaba algún lado en 78.572 comparaciones. La lectura sobre el borde 3D conserva la intensidad. Los fragmentos siguen separados en el plano. En el visor, «Cortes de los parches» permite recorrer 28 de estos ejemplos.

El [estudio por área y por cara](sampling-area.json) distingue las caras conservadas de los centros de píxel. En −90 con guarda, 7,814 de 89,222 mm² corresponden a caras sin ningún centro de píxel en turn-slim. En el despliegue intrínseco son 6,539 mm². Sin embargo, 73.518 caras pierden su última muestra y 85.220 ganan una. En −91 la superficie sin centro pasa de 6,422 a 5,954 mm² sobre 80,367 mm². Cambian las posiciones de muestreo. No se ha demostrado una ganancia de cobertura física del papiro.

La [reparación separada](reparacion/REPARACION.md) del único cruce de A −90 mueve dos vértices interiores hasta 0,00147 vóxel. La variante de margen 0,002 elimina ese cruce, sin cruces estrictos nuevos ni entre vueltas. El CT0 de 8 bits queda idéntico. Una normal gira 14,38° y el p95 de borde de las doce caras afectadas sube 0,00050 vóxel. El parche permanece experimental. No se modificaron los OBJ originales ni el ensamblado de referencia.

## E24, fibras e identidad

- **E24.** Sobre 795.581 perfiles comunes válidos de 1.791.172 centroides de A, el p95 de error de borde aumentó en 16 de 16 comparaciones con superficie propia. El error medio aumentó en diez. En los núcleos se midieron 182,298 mm² de A y 181,290 mm² de C, sumando ambas vueltas por bloque. De A quedan 1,144 mm² a más de dos vóxeles de C. A la inversa son 0,602 mm². Son discrepancias direccionales de soporte entre OBJ, sin una referencia anatómica que determine qué parte corresponde al papiro. Las distancias son relativas al detector de bordes en el CT y la selección está condicionada por A. Los resultados no respaldan cambiar el valor predeterminado.
- **Fibras.** En −91 se usó la única traza reproducida en ocho vistas de E26. El [control sin curva](fib27/RESULTADOS.md) dio un error de orientación de 19,3623° en la continuación reservada. Con curva y peso cero fue 19,3989° y con peso 0,025 fue 19,3999°. El archivo de curvas cambia la inicialización incluso con peso cero. La [reserva espacial](reserva/RESERVA.md) excluyó el recorte y 16 vóxeles adicionales. En 146.442 sitios comunes no apareció ganancia de concentración de textura a ninguna de las cinco profundidades. La anatomía H/V no está confirmada. Una traza no permite descartar futuros beneficios del modelo.
- **Identidad.** Entre las 12.065 anclas brillantes E23 −90 de D se encontraron 1.047 solo cerca de −91 en A. El campo sitúa las 1.047 alrededor de −91 y en 974 casos E23 ya las situaba cerca de su propia malla −91. Ninguna cambió de clase al ensamblar. Hay indicios de mezcla de capas en la referencia. Las etiquetas se conservaron. De las 1.721 sin coincidencia en A, 384 siguen teniendo −90 como nivel más próximo. [Auditoría de identidad](identidad/IDENTIDAD.md) y comparación con cuatro referencias (`references.json`).

En [384 anclas examinadas con más detalle](identidad/extras/PERFILES.md), 341 tienen el cruce cercano del campo a más de dos vóxeles de la referencia pero a dos o menos de la malla A. Esto favorece una explicación por desplazamiento. No se contabilizaron como cubiertas. En cinco casos el campo cambia de tres cruces a uno al suavizarlo, un motivo para revisar el pliegue sobre el CT.

## Para inspeccionar el resultado

Abrí el visor (`visor.html`) con las carpetas adjuntas. El primer caso muestra dos preimágenes de un píxel separadas por 297,00 vóxeles. Desde el píxel vecino, las distancias son 297,23 y 0,79 vóxeles. En Costuras elegí una arista y recorré el deslizador para consultar ambos lados. El visor informa el gris de PNG y del lector de superficie. Los archivos de −90 (`ensemble/AB90/report.json`) y de −91 (`ensemble/AB91/report.json`) corresponden a un subconjunto local, con guarda exterior. Un archivo NPZ de cada caso conserva el mapeo a la cara y al bloque. Para geometría original con halo, usar las carpetas en results (`results/`) en vez de los derivados de ensamblado.
