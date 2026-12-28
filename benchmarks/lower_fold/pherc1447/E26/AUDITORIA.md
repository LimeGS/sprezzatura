# PHerc1447 · Estado científico y recuperación

Esta carpeta conserva el trabajo local de E26. La [síntesis del investigador](resumen-usuario.md) complementa el contexto histórico (`../E22-E25/CONTEXTO.md`), las instrucciones originales de recuperación (`../E22-E25/RESTAURAR.md`) y la conversación (`../conversacion.md`). El historial documenta hipótesis y observaciones. Los permisos de ejecución corresponden a esta sesión.

## Procedencia

La copia de trabajo sprezzatura (`../sprezzatura/`) continúa en `experiment/turn-slim-metric`. El único commit local de recuperación es `8fec944e024b038b488b34b465176dcdc520facc`, sobre `7edeb127505a0f97bc7318c91f8c7998cfa83241`. Lo creó Codex con identidad local codex@localhost. El árbol consolidado es `8bc58d2b14ee42d5f2fe0d4833ee9202aeada666`. Los cuatro identificadores de procedencia quedaron en el mensaje. El ZIP contiene los árboles de fuentes y el delta final. No contiene los objetos commit necesarios para reconstruir la ascendencia privada.

El ZIP tiene SHA-256 `d5ad03462cd560cc86b074fa57d068f0bd54c822731a9b6dd97297af00c1ad22`. Se verificaron 1.878 archivos y el árbol lower_fold `14159746d1666706d6c53d30c23f726f2a0b8d09`, con 132 rutas y nueve enlaces. Las anotaciones compartidas E22–E24 se reconstruyeron contra las preimágenes del parche E25. El commit incluye las 21 líneas de contexto previas recuperadas. Las otras 56 líneas de records/state.json siguen sin preparar y coinciden byte a byte con el parche pendiente (`../recuperacion/pendiente/despues-de-E25.patch`). El registro E26 vive aquí para conservar esa separación. Ningún resultado voluminoso entró en Git.

## Qué aprendimos

| Etapa | Observación | Consecuencia para E26 |
|---|---|---|
| E0–E3 | En 46.308 perfiles, la transición V→H parecía más oscura. La evidencia de orientación era débil, p = 0,08594. | Separar orientación, borde y cara de escritura. |
| E4–E5 | Borde adaptativo y contactos sintéticos. En E4 se informaron 11,47 µm. | Anotar los contactos que no permiten identificar un borde. |
| E6–E8 | ExtraTrees, perfiles reales, fibras e inversión. En la cohorte de cubos E6 informó 10,08 µm sobre la fracción medible. En las mallas por bloques w058 y w060, el error pasó de 29,34 a 6,95 y de 29,06 a 7,20 µm. | Conservar los denominadores por cohorte. La referencia se deriva del CT. Estas mallas son controles. |
| E9–E12 | SLIM, optimización XYZ/UV, Adam y grillas. La suma angular de los abanicos incompatibles impone máximos superiores a 76,46 % y 88,96 % en los controles originales bajo las hipótesis de continuidad, geometría y conectividad fijas. | Medir también cambios de área y cortes. Los límites locales no se transfieren automáticamente a −90/−91. |
| E13–E15 | Fibras escasas, Lasagna y partición. E15 alcanzó 0,999996 % en 4.649 dominios. | Contar fragmentación junto con distorsión. |
| E16–E20 | Perfiles opuestos, límites de desplazamiento, fase, rayos y guardas. E20 preservó 11.069.260 intersecciones únicas. Persistían 16.378 ambiguas. | Publicar las ambiguas y ausentes, además de los aciertos. |
| E21 | En modo continuo los controles tuvieron p95 de 9,223 % y 9,204 %. Las 1.667 y 1.663 tiras independientes redujeron el error local. | Conservar ambos modos. Las distancias entre tiras carecen de garantía. |
| Campo propio | En 0,36288 mm de altura y 360°, RMS 15,56→3,01 % y 15,67→2,95 %. El área triangulada cayó 2,85 % y 6,61 %. | Una caída del RMS puede deberse a descarte. |
| E22 | En el pliegue, torsión aparente 16,31→12,95° y 14,31→12,17°. Se conservaron 139.707.626 triángulos y las intersecciones únicas del conjunto de sondas. | La orientación de textura módulo 90° no demuestra torsión física. |
| E23 | Cruces A/B/C de 136/704/336 a cero. D/E retuvieron 868/212. Total 2.256→1.080. Posibles saltos de hoja en B. | Recomprobar cruces propios, entre niveles y dentro de costuras. |
| E24 | En D, dos isosuperficies del campo tetraédrico eliminaron 868 cruces y 1.171 autointersecciones. De 20.612 anclas brillantes, 2.217 quedaron lejos. Se clasificaron 1.307 como posibles saltos previos, 395 como posible pérdida y 515 como indeterminadas. | Estas etiquetas son hipótesis. La variante nativa requiere su propio control. |
| E25 | En los dos recortes reales el control nativo ya tenía cero cruces estrictos. El piloto de ocho bloques coincidió en 1.442.448 nodos, XYZ, máscaras y CT, con 531.658 triángulos y error máximo de interpolación de 0,00000763 sobre 255 en 268.775 píxeles. | Validación limitada a esa región. Quedan abiertas la identidad de vuelta y la continuidad global. |

## Auditoría de E25

La relectura independiente de las matrices (`baseline.json`) contó **295 anclas que salen y 143 que entran** en el radio de dos vóxeles. El saldo es −152, de 18.281 a 18.129. Entre las 2.217 pendientes, el control acerca 96, de las que 71 quedan más cerca del nivel previo y 25 del otro. E24 acerca 165, repartidas en 125 y 40. Son conjuntos de comparación distintos. El mínimo entre dos superficies puede ocultar saltos de hoja.

| Región y vuelta | RMS antes → con actualización | Retención a 2 vóxeles | Caras con borde R2 válido | p95 del error de borde en vóxeles |
|---|---:|---:|---:|---:|
| D −90 | 36,598 → 35,873 % | 99,282 % | 46.154 / 142.240 | 3,334 → 3,484 |
| D −91 | 12,352 → 12,054 % | 99,944 % | 34.797 / 95.354 | 3,303 → 3,599 |
| 100 −90 | 4,068 → 4,294 % | 99,480 % | 99.562 / 213.814 | 3,219 → 3,307 |
| 100 −91 | 3,890 → 4,061 % | 98,383 % | 106.770 / 208.940 | 3,229 → 3,398 |

La retención histórica se calculó sobre vértices de referencia. E26 agrega una estimación de área por centroides y mantiene el indicador por vértices. Los p95 provienen de los informes archivados (`../E22-E25/evidencia/CT-E25/comparacion/rayos/full/`). El filtro exige un rayo único, desplazamiento de hasta dos vóxeles y borde válido. Solo entró entre 32,45 % y 51,10 % de las caras. Un aumento de intensidad no acredita precisión anatómica ni más letras visibles.

### Hallazgos de código

- e24_apply.py (`../sprezzatura/benchmarks/lower_fold/native_pair/e24_apply.py`) aplica corrección escalar con suavizado y actualización CT acotada a 0,14 vueltas. El extractor usa Surface Nets. El resultado tetraédrico de D no garantiza la topología de esta variante. Un control adicional de solo suavizado ayuda a atribuir efectos.
- fullrun.py (`../sprezzatura/benchmarks/lower_fold/native_pair/fullrun.py`) calcula E21 después de extraer. A/B comparten XYZ y CT. C/D también. Las cuatro etiquetas representan dos geometrías y dos parametrizaciones. El tiempo del proceso incluye ambas evaluaciones.
- La recuperación original validaba archivos y firma, pero podía aceptar un recibo de otra coordenada. El resumen permitía falta de convergencia y el multirrango podía terminar antes del resumen. E26 verifica coordenadas, niveles, configuración, archivos, convergencia, comparación de insumos y cierre independiente. El primer sellado de un recibo presupone que el host es confiable.
- El tiempo de pilot.py (`../sprezzatura/benchmarks/lower_fold/native_pair/measure/pilot.py`) es acumulativo entre niveles. No se deben sumar ambos valores. Los recuentos de normales discordantes D −90 fueron 224/267/199 con halo. Se observaron 20–38 vértices huérfanos en los doce casos. Conservar los productos completos del piloto permite inspeccionarlos.
- Las pruebas de intersección estricta excluyen tangencia, coplanaridad y contacto solo por arista. Los bloques adyacentes pueden perder o duplicar material aun si los halos del campo coinciden. La partición por centroide determina el dueño local y no proporciona por sí sola una identidad global.

**Decisión vigente**. Mantener E24 experimental. Volver a evaluar por vuelta y región, separando superficie descartada, cambio de hoja, calidad de borde y continuidad de lectura.
