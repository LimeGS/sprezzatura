# E27 · cierre de la prueba local

**Aprobado para reproducir y examinar el piloto. Pendiente para una vuelta completa.** La repetición desde el campo incluye las dos vueltas, los cuatro brazos y el rescate de margen 14. No se sustituyeron los intentos anteriores con margen 12. Se procesó un control y una zona de ocho bloques contiguos. No se probaron el cierre de la vuelta, la legibilidad de la tinta ni la identidad física de toda la hoja.

[Informe](RESULTADOS.md) · Visor local (`visor.html`) · [Cómo repetir](REPETIR.md) · [Matriz de ejecuciones](replay.csv) · [Resultados por brazo](ABCD.csv) · Comprobación completa (`integrated.log`)

## Repetición de la extracción

La matriz contiene nueve coordenadas × dos geometrías × dos niveles. En 32 ejecuciones se obtuvo una superficie con celdas propias, en dos solo hubo malla en el margen y otras dos quedaron vacías. Son 34 extracciones convergentes con cero caras invertidas informadas por el solver. Las dos vacías de −91 en (169,8,6) reprodujeron el error de superficie vacía de Surface Nets. No entraron en los promedios de deformación.

- Los 36 recibos y todas las mediciones de nivel coincidieron con E26 R2. Se cotejaron los SHA-256 de 236 productos. Hay siete por nivel con grilla propia, seis por nivel de solo halo y ninguno en los vacíos. Son OBJ, posiciones de grilla, normales, máscara, propiedad de celdas, CT0 y, cuando corresponde, atlas E21. Esta comparación excluye las fechas, rutas temporales y contadores del sistema.
- Un nivel vacío se ejecutó en la comprobación inicial y los otros 35 se lanzaron con hasta cinco procesos. El lote inicial (`native.log`) devolvió código 1 por dos errores del verificador. En −90 de (169,8,6), AB y CD no poseen celdas y E21 no escribe atlas. El código nuevo exige cero triángulos y ausencia de atlas tanto en la ejecución como en la referencia. Se conservaron los dos intentos (`executed/halo/`) y se repitieron ambos (`checkpoint.log`) con la caché permanente. El verificador final leyó todos los archivos de nuevo.
- Para (168,9,5) en −91, A/B convergió en 918 iteraciones y C/D en 3.321 con margen 14. En −90 usaron 413 y 214. El margen se eligió con evidencia de R2. No es una regla de convergencia fuera de esta región.
- La mediana por ejecución fue de 39,56 s y el p95 de 1.033,16 s. El máximo fue de 1.821,33 s en C/D −91 de (168,9,5). La suma de duraciones de los 36 trabajos fue de 8.591,46 s. El lote paralelo duró aproximadamente 30 minutos y medio. El máximo RSS registrado fue de 1,54 GB en un proceso Python y 0,93 GB en un proceso hijo. Son máximos individuales en macOS, sin medición del pico simultáneo ni del tiempo de CPU acumulado. El cálculo de los 34 atlas OBJ sumó 467,96 s entre todos los trabajos, con solapamiento temporal con la repetición nativa.

## A, B, C y D sobre la grilla histórica

Se releyeron los 16 casos con celdas propias por brazo. A usa turn-slim y B aplica E21 a la misma grilla. C usa E24 y turn-slim, y D le aplica E21. La tabla reúne las dos vueltas por suma de áreas de triángulos de grilla de cada núcleo. La RMS ponderada es la raíz del cociente entre la suma de errores cuadráticos por área y el área total. [Detalle](ABCD.csv) y [agregados](ABCD.json).

| Brazo | Triángulos propios | Área de grilla, mm² | RMS ponderada | Casos íntegros bajo la cota del 1 % | Tiras E21 | Aristas rotas por E21 |
|---|---:|---:|---:|---:|---:|---:|
| A | 4.940.364 | 182,804 | 29,51 % | 0/16 | — | — |
| B | 4.940.364 | 182,804 | < 10⁻¹⁰ % | 16/16 | 10.138 | 2.456.142 |
| C | 4.877.208 | 187,795 | 41,72 % | 0/16 | — | — |
| D | 4.877.208 | 187,795 | < 10⁻¹⁰ % | 16/16 | 9.843 | 2.424.385 |

Las tiras independientes se despliegan prácticamente sin deformación. Cada una tiene su propio origen. Los conteos de grilla proceden de celdas de cuatro muestras vecinas válidas. No garantizan que esas muestras pertenezcan a la misma hoja o a caras adyacentes del OBJ. En las 16 grillas con halo se contaron 1.880 discrepancias de normales en A/B y 2.276 en C/D, además de 691 y 560 muestras huérfanas. En las dos grillas sin celdas propias hubo dos y cuatro huérfanas adicionales. La superficie estimada con grilla difiere de la calculada por los centroides de los OBJ originales en [CT.csv](CT.csv). Un aumento del área de grilla en C no demuestra mayor cobertura.

## Revisión independiente y regresiones

- Se contrastó la detección de interiores superpuestos con un predicado racional y se revisó el testigo en C −90. La revisión de archivos incluyó 34 OBJ de bloques, cuatro extracciones dobles de control y tres casos de fibras. Se verificó por separado el número de componentes tras recortar el halo. Las etiquetas solas no indican conectividad.
- La revisión de las costuras verificó parejas entre bloques, cortes UV y bordes duplicados. El resultado se limita al núcleo y a las parejas verificadas. En la periferia de la guarda se detectaron también consultas sin soporte. No se certificó una extensión del atlas fuera del dominio medido. El máximo error de la transición hacia PNG fue de 26,147 niveles en el control.
- Se recalcularon las intersecciones de los 384 perfiles de identidad, el área de caras sin centro de píxel, el jacobiano y la conectividad de los parches. Se confirmaron 13.083 muestras de los cuatro atlas ARAP de las variantes primaria y ponderada tras redondeo a 8 bits. Una nueva banda permite [consultar los cortes del ARAP primario](lectura-parches/LECTURA.md). Esa comprobación es posterior al [informe de parches](parches/ARAP.md). La revisión detectó etiquetas heredadas al consultar el lector. La corrección pasó la regresión, la repetición completa de ambas bandas y la comprobación independiente de los 68.532 pares de etiquetas.
- La revisión independiente volvió a verificar los 36 recibos, los 236 productos y las 64 filas A/B/C/D. Reconstruyó las 19.981 tiras E21 y verificó que cubren las 9.817.572 caras de grilla de B y D. Las coincidencias numéricas comprueban la repetibilidad. No proporcionan una anotación anatómica nueva.
- Se archivaron los primeros errores de importación (`executed/earlier/case.log`), colisión en la fase de muestreo auxiliar (`executed/earlier/intrinsic.log`) y carga de la biblioteca nativa (`executed/tests-first.log`). Se corrigió la exportación de símbolos de Python, se trasladó la fase auxiliar medio píxel y se distinguió develop_kernel.so de develop.py. Después se volvieron a verificar geometría y muestras. Los registros de ejecución preservan las rutas temporales originales.

## Comprobaciones reproducibles

| Área | Pruebas que pasaron | Registro |
|---|---:|---|
| Atlas, CT, predicados, reanudación y verificador | 9 | pytest y Ruff (`tests.log`) |
| Costuras y muestreo de referencia | 7 + 6 | Costuras (`costuras/tests.log`) · Lector (`muestreo/tests.log`) |
| Fibras y reserva espacial | 4 + 2 | Fibras (`fib27/tests.log`) · Reserva (`reserva/controles.log`) |
| Identidad y perfiles | 6 + 2 | Anclas (`identidad/controles.log`) · Rayos (`identidad/extras/extra.log`) |
| Reparación y aplanado por parches | 3 + 3 | Reparación (`reparacion/replica.log`) · ARAP (`parches/tests.log`) |
| Lectura sobre los cortes de parches | 5 | Lector de parches (`lectura-parches/tests.log`) |

Son 47 pruebas en total, sin contar repeticiones. Se ejecutaron python verify27.py y python arms27.py frente al R2 permanente. El ensayo del visor (`viewer.log`) ejercitó las 54 comparaciones con Node en un DOM simulado y verificó enlaces, imágenes y controles. Falta la inspección en un navegador real. Desde esta carpeta se puede comprobar la integridad del archivo privado con `shasum -a 256 -c MANIFEST.sha256`.

No se modificó ningún repositorio. La rama recuperada sigue en 8fec944 y el diff pendiente coincide con el parche guardado. Las comprobaciones de distribución, make check-fast, make verify-pilot y make qualify PLAN=1 no se repitieron para este experimento externo. Los resultados y fallos de la recuperación siguen en [PRUEBAS.md](../E26/PRUEBAS.md). No hay calificación de entrega ni validación GPU o remota.
