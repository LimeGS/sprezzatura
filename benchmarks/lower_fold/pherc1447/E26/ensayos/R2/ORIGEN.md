# De dónde sale el vértice en (169, 9, 5)

Inspeccionar el ejemplo (`capas.html`) · Coordenadas y pesos originales (`example.json`) · Resultados por malla (`anchor-study.json`)

## Un salto entre píxeles adyacentes

En la vuelta −90, brazo C, los tres vértices del triángulo de grilla 228663 corresponden a los píxeles (134,81), (134,80) y (133,81), en alguna permutación. El raster de CPU recorre caras del OBJ y toma la primera que cubre cada centro de píxel. El punto de la grilla interpola los tres vértices de esa cara por coordenadas baricéntricas. El refinamiento puede desplazarlo después. Los puntos no son necesariamente vértices del OBJ. Las caras aquí empiezan en 0 y los índices v del archivo OBJ en 1.

| Píxel | Cara de origen | Índices v del OBJ | XYZ en vóxeles del CT |
|---|---:|---|---|
| (133,81) | 118137 | 59182, 59883, 59884 | 3020,19 · 5346,89 · 21656,45 |
| (134,81) primera | 54606 | 27833, 27209, 27208 | 2929,90 · 5064,19 · 21640,05 |
| (134,81) alternativa | 118138 | 59182, 59884, 59183 | 3019,41 · 5346,90 · 21656,56 |

La primera muestra de (134,81) pertenece al halo, Y < 5088. El testigo del cruce con la cara 155064 de −91 está en el núcleo, cerca de XYZ (2953,95 · 5139,80 · 21644,32). La asignación por centro de celda no impide que un vértice salga del núcleo. El otro extremo del triángulo, (134,80), tiene una sola muestra en la cara 118138. La cara 118138 comparte dos vértices con 118137. Al elegirla, la distancia al punto de (133,81) pasa de 297,23 a 0,79 vóxeles. El primer valor mide la arista de grilla exportada y el segundo la alternativa previa al refinamiento. La diferencia primera muestra↔exportación en ambos extremos es inferior a 0,001 vóxeles.

Proyección UV (`ambiguedad.png`)

El origen geométrico está en la malla extraída y ajustada al CT. El origen de esta arista falsa se puede rastrear desde el solapamiento en UV hasta la elección de la primera muestra y la triangulación de la grilla regular. La malla OBJ de C tiene un componente y cero caras invertidas según el solver. Esto es compatible con solapamiento global. No se identificó una única causa de la superposición UV en el optimizador. Ver engine/src/workflow/sheet_extract.cpp en las líneas 11084–11096, 7934–7967 y 10118–10155.

## Factores aislados

Mismo núcleo, vuelta y paso. Los conteos entre vueltas se informan una vez. Todas las extracciones convergieron en este bloque. Los errores de borde se miden en 172.363 rayos comunes de −90 y 126.166 de −91, usando planos impares de X. Rayos (`common-b_0169_0009_0005-5.json`).

| Variante | Pares entre vueltas OBJ | Pares entre vueltas grilla | Auto −90 en grilla | p95 CT −90 / −91 en vóxeles |
|---|---:|---:|---:|---:|
| A | 0 | 0 | 2.126 | 3,291 / 3,288 |
| Solo suavizado E24 | 0 | 0 | 3.097 | 3,363 / 3,368 |
| C | 0 | 804 | 13.516 | 3,450 / 3,534 |
| C sin refinamiento final | 0 | 808 | 13.516 | 3,450 / 3,534 |
| C sin sheet_lock | 0 | 981 | 11.757 | 3,695 / 3,656 |

Hay 231 caras distintas de −90 en los 804 pares de C. Cada una tiene al menos un píxel donde otra muestra dista más de 16 vóxeles de la primera. El 37,8 % del área de la triangulación de −90 en C proviene de caras con aristas de más de cuatro vóxeles. Es una señal de área artificialmente inflada. Al desactivar el refinamiento, el mayor error entre las primeras muestras interpoladas y la grilla antes de refinar fue 1,47 × 10⁻¹¹ vóxeles en los vértices propios. Las 808 intersecciones siguen presentes. Por lo tanto, el refinamiento final no es necesario para que aparezca este defecto. En (169,9,6) las autointersecciones de −90 en grilla pasan de 0 a 50 con suavizado y a 82 con E24 completo.

## Pruebas de conectividad

- Elección por triángulo (`local-trace.json`). Se ensayaron todas las combinaciones de muestras de las tres esquinas de las 231 caras afectadas. Se aceptó la combinación de menor arista máxima entre las conectadas por igualdad o adyacencia de caras en el OBJ. 146 admiten esta solución local. Sus 540 pares iniciales bajaron a cero al probar esos triángulos aislados contra −91. El triángulo del ejemplo pasa de 12 a cero. La prueba no fuerza elecciones consistentes entre triángulos.
- Seguimiento de aristas UV (`lift.json`). Se recorrieron segmentos en ambas direcciones sobre caras contiguas del OBJ y se exigió cierre al volver a la muestra inicial. Se conservó cada solución por separado. La entrada son las celdas propias del raster y todas las muestras del OBJ con halo. La pertenencia al núcleo no se reevaluó para cada alternativa. Los 231 identificadores problemáticos conservan al menos una solución. Sobre 424.810 caras de grilla en −90, 12 no tienen solución, 20.980 tienen varias y se generan 447.368 triángulos. Hay 9 autointersecciones en −90 y cero en −91. Los cruces entre vueltas bajan a cero tanto contra −91 original de grilla como contra la versión reconstruida. No es un reemplazo completo.
- Subdivisión de la OBJ (`refined.json`). Se conservan los vértices, las aristas originales y todos los triángulos como regiones de la superficie. Las muestras de CT se insertan en el interior de su cara por subdivisión, sin unir píxeles entre caras distantes. Se conservan las caras originales que no reciben muestras. Es el dominio entero con halo. En C para −90 se insertaron 305.451 muestras en una malla de 203.770 caras. Para −91 fueron 228.418 en 156.092 caras. Resultado local de C en ambas vueltas sin cruces estrictos ni autointersecciones detectadas. Persisten el solapamiento en UV y triángulos muy finos. No se usó esta subdivisión para volver a optimizar ni como entrada de E21.
- Control de subdivisión (`validated-refinement.json`). Se verificaron área orientada por padre, conservación de muestras, aristas de borde y pares originales de todas las intersecciones estrictas. En A, −90, una comprobación inicial falló al comparar conteos excluyendo caras que comparten vértice. La subdivisión puede separar caras hijas de dos padres con un vértice común. El análisis corregido iguala los tres pares de padres originales y subdivididos antes de excluir las adyacencias, y luego aplica el filtro a los índices de los padres. Queda un par no adyacente de origen en A, frente a dos pares al aplicar el filtro solo a hijos. Todas las cifras principales siguen el criterio original sobre cada malla.

Las áreas de estos prototipos no se deben comparar directamente. Cambian los dominios. La subdivisión garantiza conservación respecto de su OBJ de entrada, no respecto de la superficie física del papiro. La prioridad siguiente es resolver el solapamiento global de las cartas UV y medir continuidad sobre más bloques antes de considerar la ejecución completa.
