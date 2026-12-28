# E27 · ¿Conviene imponer la fibra a turn-slim?

**Mantener el control sin curvas.** Al asignar peso 0,025 a la única traza de ocho vistas, la orientación en el tramo de ajuste mejora 0,0354° frente a suministrar la misma curva con peso cero. En la continuación reservada el error sube 0,0010°. Para orientar ese recorte, el giro rígido del control sin curva deja el menor error residual. El ensayo no muestra un beneficio geométrico generalizable.

CT con ajuste y reserva y barras de error angular (`orientacion.png`)

[Protocolo](PROTOCOLO.md) · Comparación (`results.json`) · Geometría y CT (`support.json`) · Procedencia de los datos (`input.json`) · [Reproducción local](REPETIR.md)

## Qué se comparó

Se utilizó la reconstrucción conjunta de (168,8,5) y (168,8,6) de la vuelta −91, margen 12, campo original sin E24, exportación a 8,64 µm. Se repitió la extracción en los tres brazos. El control sin curva reprodujo el OBJ completo de E26 R2 por SHA-256. Las mediciones de esta sección corresponden al OBJ previo a separar cartas e incluyen halo.

Se conservó la única predicción de atlas-fiber-2D que persistió al combinar ocho vistas en E26, con puntuación 0,4986 en el CT a −2 vóxeles. La inclinación de la traza de ajuste respecto de XY, estimada a partir de la razón entre recorrido axial absoluto y longitud 3D, es 9,17°. Se usó la hipótesis H provisional. Se verificaron los pesos y se reprodujo el recorte de entrada (`detector.json`) directamente desde el CT, con igualdad de intensidades en sus 195.622 posiciones válidas y la misma máscara. Se reutilizó la inferencia de E26. La red no estableció una familia anatómica. El marco de la lámina puede diferir de los ejes globales.

Se recortaron los 16 segmentos UV de la polilínea contra cada triángulo candidato del OBJ. Se verificó que los intervalos cubrieran el recorrido una vez, que los triángulos sucesivos compartieran al menos una arista y que los extremos 3D coincidieran. Se guardaron 192 subtramos con índices y coordenadas baricéntricas en `trace.npz`. El motor recibió 119 puntos (`fit.spz`) en vóxeles locales del CT, correspondientes a los primeros 10 segmentos sobre la superficie base y a 95,64 vóxeles de recorrido. El segmento siguiente separa el ajuste de los últimos cinco, reservados para evaluación. La reserva mide 47,61 vóxeles. El ajuste cruza el plano X = 3.072. La reserva pertenece a la misma predicción y no constituye una réplica independiente.

El motor registró una curva H, 746 caras H y cero caras V en las dos ejecuciones con archivo de fibras. La suma de pesos fue 0 y 18,65. El radio de observación fue 47,73 µm. El centroide más cercano de las caras de reserva queda a 92,59 µm de las muestras de ajuste. No recibe peso directo. Puede haber influencia por suavizado del marco, por la resolución global y por el recorte común de origen.

**El control con peso cero y el control sin curva producen UV distintas.** El código nativo modifica el marco local al suministrar curvas y usa ese marco en la inicialización, incluso con penalización nula. Ver `engine/src/workflow/sheet_extract.cpp`, líneas 5939–5945, 6080–6125 y 6454–6630. La comparación entre pesos aísla la penalización. La comparación con la ejecución sin curva mide el efecto de incorporar el archivo y darle peso.

## Orientación y distorsión

| Brazo | Ajuste | Reserva | Reserva tras giro | Distorsión RMS global | RMS cercana | P95 cercano | Píxeles nativos |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sin curva | 18,5347° | 19,3623° | 0,9012° | 9,11917 % | 2,0866 % | 4,1844 % | 479.136 |
| Curva de peso 0 | 18,5631° | 19,3989° | 0,9069° | 9,12132 % | 2,0876 % | 4,1852 % | 479.150 |
| Curva de peso 0,025 | 18,5277° | 19,3999° | 0,9209° | 9,12146 % | 2,0855 % | 4,2700 % | 479.154 |

El ángulo medio absoluto con U se ponderó por longitud 3D de cada subtramo y se calculó módulo 180°. El giro del control fue −18,5318°, estimado en el tramo de ajuste a partir de la media de ángulos dobles. En el control se usó la traza solo para medir y orientar virtualmente el resultado. Ese giro cambia la dirección de lectura del recorte y conserva la forma del OBJ aplanado. No demuestra la orientación real de toda una hoja.

Se informó el mayor error absoluto de los valores singulares del jacobiano XYZ tangente → UV respecto de uno, ponderado por área 3D. La zona cercana agrupa las 747 caras dentro del radio de las muestras antes del filtro direccional del motor. La RMS cercana bajó ligeramente con peso 0,025. El p95 cercano y la RMS global subieron. Los cambios angulares y métricos entre pesos son diminutos. Una sola predicción no permite estimar incertidumbre entre fibras.

Los tres OBJ conservan 35,6493 mm². El recuento de píxeles cubiertos puede cambiar por fase de muestreo u orientación. No implica recuperar superficie física. El motor informa cero inversiones en los tres casos, pero ninguno pasa el límite métrico de la grilla ni cuenta con validación física. El ensayo por sí solo no certifica ausencia de solapamientos UV globales. La separación y verificación de cartas corresponde al atlas de E27.

## Evidencia geométrica

Las tres ejecuciones convergieron en 87 iteraciones, con 177.189 vértices y 351.036 triángulos de índices, coordenadas XYZ y orden idénticos. El soporte 3D se preservó al 100 %. La auditoría sobre el OBJ detectó cero pares de autointersección estricta entre triángulos sin vértices comunes, cero cruces estrictos con la −90 conjunta y un p95 de ángulo diedro de 25,69°. Los ensayos de intersección no excluyen tangencias o contactos coplanares.

La validación por perfiles del CT con X impar y la dirección del gradiente del campo se hizo una vez sobre el soporte común. De 351.036 centroides pasaron 341.553 por los controles de gradiente y rayo y 169.280 por la selección de perfiles. El p95 del error absoluto de borde fue 3,299 vóxeles y la media 1,658. Esta prueba incluye el halo y se aplica al OBJ original. Difiere del dominio de malla de grilla de E26, por lo que no se deben comparar directamente los percentiles. La coincidencia observada entre brazos es consecuencia de usar exactamente las mismas caras 3D.

## Verificación y recursos

| Ejecución | Duración inicial | Duración de réplica | RSS máximo de réplica |
|---|---:|---:|---:|
| Sin curva | 25,65 s | 23,18 s | 802 MiB |
| Curva de peso 0 | 21,98 s | 100,78 s | 788 MiB |
| Curva de peso 0,025 | 25,66 s | 124,75 s | 553 MiB |

Los tiempos reflejan cargas simultáneas distintas y no permiten ordenar el rendimiento de los brazos. Las seis ejecuciones nativas terminaron con código 0. En la primera ronda, el medidor externo de macOS `time -l` devolvió 1 después de finalizar la extracción porque el entorno no permitió consultar `sysctl kern.clockrate`. Se verificaron los eventos de cierre del motor y se repitieron las ejecuciones con `os.wait4`. En dos réplicas el motor advirtió que el espacio libre era inferior al 10 % del disco. No interrumpió la extracción. Se comprobó la igualdad por SHA-256 (`replay.log`) de OBJ, XYZ, máscara, normales e informe nativo entre ejecuciones de cada brazo. El primer intento de análisis se adelantó a la finalización de la réplica de peso cero y se detuvo por falta del registro de recursos. Se repitió el análisis (`comparison-final.log`) tras completar las tres réplicas.

Cuatro pruebas sintéticas y Ruff (`tests.log`) cubren el cruce de una arista, la ausencia o ambigüedad de preimagen, la invariancia métrica bajo giro y el rechazo de inversiones. Se verificó además la reconstrucción de las entradas desde la copia permanente de E26.
