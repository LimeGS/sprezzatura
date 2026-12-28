# E26 · Qué impide ensamblar las vueltas

**Decisión**. El control nativo sigue como referencia. E24 continúa en evaluación. Los resultados son de recortes y bloques individuales. Ensamblar los raster actuales sin cambiar el tratamiento de bordes dejaría superficies que se cruzan. El visor excluye los intentos sin convergencia. Una extracción convergente aún puede tener geometría inválida.

Comparación visual (`ensayos/merged/comparacion.html`) · Medidas (`ensayos/merged/measurements.csv`) · [Intentos](ensayos/attempts.csv) · [Plan y presupuesto](PLAN.md) · [Auditoría E0–E25](AUDITORIA.md)

## Cierre del piloto de nueve bloques

Cinco bloques pasaron el control de ambos métodos con límite de 300 iteraciones. Otros dos lo hicieron al repetir con límite de 1.200. De los siete, (169, 8, 6) no tiene superficie propia. En (168, 9, 5) y (169, 8, 5) el control −91 agotó las 1.200 iteraciones. La selección favorece los casos que convergen y mezcla dos presupuestos. No se puede extrapolar al rollo.

En las 12 comparaciones con superficie, el p95 de distancia al borde del CT aumentó con E24. El indicador usa solo perfiles válidos y depende del control. No proporciona una verdad de terreno independiente. La retención estima el porcentaje de área de A a dos vóxeles o menos de C en el bloque. Las autointersecciones cuentan pares de caras dentro de una vuelta. Cada flecha indica A → C.

| ZYX | Vuelta | Límite | RMS área % | p95 CT (vóxeles) | Retención % | Autointersecciones |
|---|---:|---:|---:|---:|---:|---:|
| 100, 5, 4 | -90 | 300 | 4,068 → 4,294 | 3,219 → 3,307 | 99.48 | 0 → 0 |
| 100, 5, 4 | -91 | 300 | 3,890 → 4,061 | 3,229 → 3,398 | 98.43 | 0 → 0 |
| 168, 8, 5 | -90 | 300 | 38,331 → 38,553 | 3,309 → 3,502 | 99.69 | 0 → 0 |
| 168, 8, 5 | -91 | 300 | 8,111 → 7,637 | 3,290 → 3,484 | 99.74 | 0 → 0 |
| 168, 8, 6 | -90 | 300 | 2,054 → 2,143 | 3,282 → 3,474 | 99.82 | 0 → 0 |
| 168, 8, 6 | -91 | 300 | 2,085 → 2,221 | 3,285 → 3,430 | 99.99 | 0 → 0 |
| 168, 9, 6 | -90 | 1200 | 23,546 → 25,762 | 3,305 → 3,472 | 99.65 | 7 → 166 |
| 168, 9, 6 | -91 | 1200 | 28,637 → 25,923 | 3,280 → 3,447 | 98.04 | 426 → 263 |
| 169, 9, 5 | -90 | 1200 | 60,219 → 100,214 | 3,290 → 3,457 | 86.82 | 2126 → 13516 |
| 169, 9, 5 | -91 | 1200 | 45,185 → 44,195 | 3,284 → 3,526 | 98.31 | 212 → 0 |
| 169, 9, 6 | -90 | 300 | 26,620 → 32,102 | 3,307 → 3,452 | 98.48 | 0 → 82 |
| 169, 9, 6 | -91 | 300 | 13,275 → 13,903 | 2,894 → 2,948 | 100.00 | 0 → 0 |

En (168, 9, 6) los cruces entre vueltas bajaron de 231 a 5. Esa mejora parcial coexiste con más autointersecciones en −90. Las cifras de cruces entre vueltas se cuentan una vez por bloque y geometría, aunque se repitan en el CSV para cada brazo y vuelta.

Con límite de 300 iteraciones, los 18 grupos tardaron entre 4.17 y 336.47 s por grupo. Con límite de 1200 iteraciones, los 6 grupos tardaron entre 234.90 y 747.64 s por grupo. Los tiempos incluyen distintas condiciones de caché y concurrencia.

## Hallazgo principal en el pliegue

En el bloque ZYX **(169, 9, 5)**, tras elevar el límite a 1.200 sin relajar la tolerancia, las dos vueltas de ambas geometrías convergieron. En AB se detectaron cero cruces estrictos entre vueltas y en CD **804 pares de caras cruzadas**. Los 804 se confirmaron por resolución independiente de segmentos y triángulos. Son pares y pueden concentrarse en una misma zona. En −90 el RMS ponderado por área pasó de 60,22 % a 100,21 %. En −91 pasó de 45,19 % a 44,20 %.

Para examinar D sin depender del bloque vecino no convergente, restringí el análisis a Z > 21.634 dentro de la ROI previa. Es un análisis posterior al piloto. De los 804 pares, 448 tienen el primer testigo en ese subconjunto y 445 el testigo del segundo método. En 444 casos ambos testigos están dentro. Los métodos pueden devolver puntos distintos del mismo segmento de intersección. No sumar estos conteos.

De 11.570 anclas históricas deduplicadas de esa subregión, 10.163 están a dos vóxeles o menos de algún nivel en AB y 10.160 en CD. Las cercanas a ambos niveles pasan de 0 a 573. En las 3.098 referencias brillantes de −91 de E23, las asignables exclusivamente a su propio nivel bajan de 2.887 a 2.410 y las cercanas a ambos pasan de 0 a 472. La cifra conjunta oculta la ambigüedad. Comparación (`ensayos/merged/d-stratum.json`) y pares con ambos testigos (`ensayos/merged/accepted-CD-crossings.npz`).

## Bloque de control

En ZYX (100, 5, 4), la CPU reprodujo el sentido y las magnitudes de los cuatro p95 R2 de E25. La desviación respecto del valor publicado es menor que 0,000001 vóxeles. El perfil se estimó en los planos impares del eje X y se emparejó sobre los centroides del control.

| Vuelta | RMS A → C por área | MAE CT en vóxeles | p95 CT en vóxeles | Soporte del borde | Área de A a >2 vóxeles de C |
|---|---:|---:|---:|---:|---:|
| −90 | 4,068 → 4,294 % | 1,405 → 1,373 | 3,219 → 3,307 | 99.562 / 213.814 | 0,04148 mm² |
| −91 | 3,890 → 4,061 % | 1,528 → 1,396 | 3,229 → 3,398 | 106.770 / 208.940 | 0,12190 mm² |

La MAE baja en ambos casos mientras el p95 empeora. El área de C es mayor en bruto, pero no recupera todo el soporte de A. La retención por área estimada a dos vóxeles es 99,478 % y 98,428 %. Para comparación con E25, la métrica por vértices es 99,480 % y 98,383 %. Ninguna acredita la cobertura real del papiro.

B y D reducen la distorsión local al orden de precisión numérica. Para −90 usan 358 y 360 cartas, y para −91 usan 371 y 376. Al cambiar solo el mapa UV, tanto la geometría como la precisión de borde son idénticas dentro de cada par. Las dimensiones globales y la lectura entre tiras siguen abiertas.

El control inicial completo tardó 136,20 s y alcanzó 688.259.072 bytes de RSS máxima reportada por time. El grupo AB tardó 91,22 s al leer datos fríos y CD 25,76 s con la caché ya cargada. La repetición sin recalcular verificó los dos grupos. Esos tiempos no permiten atribuir una mejora de velocidad a E24.

## Regresión en un par convergente

En (169, 9, 6) −90, con el mismo presupuesto de 300 iteraciones, el control tuvo cero pares de caras no adyacentes que se atravesaban y la variante E24 tuvo **82**, repartidos en 28 vóxeles distintos. Se confirmó cada par con una segunda resolución segmento–triángulo en doble precisión. Los testigos están entre X 3.071,71 y 3.078,60, cerca de la frontera del bloque. En el mismo caso, el RMS ponderado por área aumenta de 26,62 % a 32,10 % y el 1,52 % del área de A queda a más de dos vóxeles de C dentro de ese bloque. El ensayo documenta la regresión de la cadena completa. No identifica por separado la contribución del suavizado, la actualización de campo o el remuestreo.

Comprobación (`ensayos/merged/self.json`) · Pares y coordenadas (`ensayos/merged/self-b_0169_0009_0006-CD90.npz`)

## Una frontera que falla aunque ambos bloques converjan

En la frontera X = 3.072 entre (168, 8, 5) y (168, 8, 6), ambos lados tenían cero autointersecciones internas y cero cruces entre niveles en los núcleos examinados. La unión de ambas triangulaciones independientes dentro de cada nivel produce los siguientes cruces estrictos.

| Vuelta | A/B | C/D | p95 máximo bidireccional de separación de secciones A/B | C/D |
|---|---:|---:|---:|---:|
| −90 | 443 | 523 | 0,00714 vóxeles | 0,00645 vóxeles |
| −91 | 474 | 520 | 0,00724 vóxeles | 0,00878 vóxeles |

Cruces en la frontera compartida (`ensayos/merged/costura.png`)

Son pares de caras y pueden acumularse en una sola zona. Los 1.960 testigos de ambas geometrías y niveles quedan a menos de 0,502 vóxeles del plano. El segundo método confirmó los pares detectados. No certifica la ausencia de contactos coplanares o tangencias.

El ensayo adicional secciona las grillas completas con halo en el plano exacto, toma puntos medios de segmentos dentro del núcleo y calcula distancias a la polilínea contraria en ambos sentidos, ponderadas por longitud. El p95 pequeño es compatible con dos mallas casi coincidentes que se solapan por la asignación de triángulos enteros según su centroide. No demuestra una unión topológica. Testigos (`ensayos/merged/seam.json`) y secciones (`ensayos/merged/sections.json`).

**Siguiente prueba local acotada**. Recortar contra el mismo plano, construir una única curva de frontera en XYZ y compartir sus vértices e índices entre ambas triangulaciones. Conservar el vínculo XYZ↔UV, comparar longitudes y normales y repetir cruces y distorsión en una banda de costura. Validar esquinas y cierres de 360°. No aceptar un simple pegado de píxeles ni eliminar caras para esconder cruces.

## Sensibilidad al dominio y al solver

Repetí el recorte monolítico de D (`ensayos/monolith/results.json`) con el código histórico sobre la Mac. Las cuatro extracciones convergieron. Se observaron cero cruces estrictos entre niveles en AB y CD. En −90 el RMS de área pasó de 37,134 % a 38,606 %, en dirección opuesta al registro de E25. En −91 pasó de 12,336 % a 12,073 %. Los p95 de borde subieron de 3,339 a 3,481 y de 3,304 a 3,607 vóxeles. Las anclas a dos vóxeles de cualquier nivel pasaron de 18.279 a 18.106, frente a 18.281 y 18.129 archivadas. La comparación reproduce la señal de riesgo, con diferencias de plataforma o ejecución todavía sin aislar. Distancias y rayos (`ensayos/monolith/compare.json`).

Los dos núcleos nativos que cubren la ROI D son (168, 9, 5) y (169, 9, 5). Comparé el campo en 165.168 y 207.792 nodos respectivamente, dentro de las coordenadas comunes del recorte pequeño. **Los 372.960 valores coinciden exactamente para cada geometría**, tanto antes como después de E24. También se verificó la huella del escalar corregido usado en cada extracción grande. Es una prueba del campo sobre ese soporte, no una equivalencia de las mallas. Datos (`ensayos/d-diagnostic/field.json`).

### Solo diagnóstico, excluido de la decisión cuantitativa

En los intentos nativos de 300 iteraciones de esos dos núcleos hubo casos sin convergencia en ambos grupos. La sonda del resultado provisional detectó cero cruces entre vueltas en AB y 1.046 pares en CD. De estos, 557 tienen un testigo dentro del núcleo D y 375 de esos testigos están a más de dos vóxeles del plano Z = 21.632. Se confirmaron los pares detectados con una segunda prueba numérica. Son datos de depuración que no permiten concluir que E24 cause esos cruces en una solución convergente.

Las 20.612 anclas deduplicadas cercanas a cualquiera de las superficies dan 18.300 en AB y 18.358 en CD. En el conjunto específico de −91 de E23, con 8.132 anclas brillantes, las que están cerca de ambos niveles pasan de 0 a 849. Las cercanas exclusivamente al nivel previo bajan de 7.001 a 6.123. Una cifra conjunta más alta puede ocultar ambigüedad de hoja. Los conjuntos por nivel no están deduplicados entre sí. Todos los intentos de esta sección quedan excluidos de la comparación principal.

Motivos de exclusión (`ensayos/d-diagnostic/EXCLUDED.json`) · Identidad de hoja (`ensayos/d-diagnostic/identity.json`) · Cruces entre niveles (`ensayos/d-diagnostic/interlevel.json`)

## Criterio de continuación

Antes de gastar en la campaña, resolver la costura compartida, aislar los casos no convergentes y la inversión de la tendencia RMS en D, y fijar una receta idéntica en CPU y GPU. Después, ejecutar un piloto GPU de alcance acotado, con el control pequeño y las mismas condiciones de borde. Exigir evidencia geométrica de ambas vueltas completas y una lectura ciega independiente antes de atribuir una mejora a la detección de tinta.
