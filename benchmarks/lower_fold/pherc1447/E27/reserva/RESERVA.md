# E27 · Textura de CT fuera de la traza de ajuste

**La orientación asistida no mejoró la textura de la zona reservada.** En la vuelta −91, dominio doble jointAB de turn-slim, la concentración de ejes del CT pasó de 0,198308 a 0,198292 al subir el peso de la misma traza de 0 a 0,025. La diferencia fue muy pequeña. El control sin curva dio 0,198502. La señal estudia textura, que puede incluir fibras, bordes u otras estructuras.

Reserva y cambio en la concentración de orientaciones (`out/reserva.png`)

## Comparación

Se excluyó todo el recorte de 512 × 512 píxeles usado por atlas-fiber-2D, con una separación adicional de 16 vóxeles 3D. Sobre 300.155 centros de muestra del núcleo inicial quedaron 146.442 ubicaciones comunes, únicas en los tres mapas UV. Esto permite 478 mosaicos completos sin saltos mayores de 3 vóxeles entre vecinos ortogonales. De ellos, 215 pertenecen al componente de la traza, 263 a otro componente desconectado y ninguno a los otros tres componentes. Se analizan los mosaicos con coherencia de textura ≥ 0,15 en el control sin curva. El CT se leyó de la caché verificada de E26 a 8,64 µm. Las coordenadas 3D reconstruidas independientemente en ambos brazos concuerdan a menos de 1,1 × 10⁻¹¹ vóxeles con las de la referencia OBJ en los sitios comunes.

La concentración C va de 0 a 1 y aumenta cuando los ejes de textura coinciden módulo 90°. Una rotación rígida de todas las direcciones deja C sin cambios. Se comparó la misma textura física, transportando la orientación de sus isointensidades según el jacobiano de cada cara a los dos UV. Se mantuvieron constantes el muestreo de los sitios, las normales, las profundidades y los pesos de contraste. La traza original no recibe puntuación. Cada dato de la tabla se limita al componente con la traza. Los signos de profundidad siguen la normal de E26.

| Profundidad en vóxeles | Mosaicos | Sin curva | Curva de peso 0 | Curva de peso 0,025 | Δ frente a peso 0 en millonésimas |
|---:|---:|---:|---:|---:|---:|
| −4 | 201 | 0,221429 | 0,221278 | 0,221266 | −11,67 |
| **−2** | **205** | **0,198502** | **0,198308** | **0,198292** | **−15,17** |
| 0 | 206 | 0,213950 | 0,213822 | 0,213811 | −10,18 |
| +2 | 206 | 0,234953 | 0,234741 | 0,234723 | −18,14 |
| +4 | 207 | 0,282668 | 0,282635 | 0,282625 | −10,19 |

La prueba principal a −2 usó 23 bloques UV de 64 × 64. El intervalo descriptivo del 95 % de Δ por remuestreo emparejado de bloques fue de −23,25 a −6,77 millonésimas. Ninguna de las cinco profundidades mejoró en el componente de ajuste. En el componente desconectado el cambio quedó por debajo de 10⁻¹⁴ en las cinco profundidades. El criterio de señal favorable del [protocolo](PROTOCOLO.md) no se cumplió.

El efecto es mínimo frente a la escala de la medida. Las profundidades y las posiciones de cada zona están correlacionadas. Se trata de la misma malla, cuyo solver ya utilizó información del CT. La reserva separa espacialmente el ajuste de fibra y la medición de textura. No hay validación externa con etiquetas, nuevas fibras ni otra vuelta. La alineación también puede aumentar con una deformación anisótropa. Medirla de forma aislada sería insuficiente para aceptar un aplanado.

## Procedencia y verificación

- El primer control falló al exigir que las posiciones interpoladas de la malla original coincidieran con las del raster exportado. El registro (`job.log`) y la [aclaración previa al contraste](ADDENDUM.md) se conservan. En la referencia 8fec944, engine/src/workflow/sheet_extract.cpp, líneas 10120–10161, el exportador refina la grilla con turn_metric y guarda la malla original aparte. La comparación usa el OBJ. Se verificó por separado el CT0 de la grilla con un error máximo inferior a 0,000008 niveles de gris. En la reserva, el p95 de la diferencia entre la posición del OBJ y la de la grilla fue 0,032 vóxeles, con máximo 0,334. Las máscaras de núcleo y de separación se aplicaron a ambas representaciones.
- Resultados completos (`out/holdout.json`) y ángulos axiales en radianes y coordenadas de los mosaicos (`out/angles.npz`). En el NPZ, las claves angles_d, baseline_d, xy_d y component_d corresponden a las dos columnas peso 0 y peso activo, el control sin traza, la esquina superior izquierda XY y la identidad del componente, respectivamente, para cada profundidad d.
- Para repetir desde esta carpeta, usar el Python 3.12 de E26 con NumPy, SciPy y matplotlib. Definir R2 como la ruta absoluta de E26/ensayos/R2 y PAR como la del ensayo de fibras E27 que contiene zero, low, input.json y fit.spz. Se necesitan los OBJ originales de esos brazos, sin reempaquetar. Elegir una carpeta de salida nueva.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python hold.py "$R2" "$PAR" nueva
python audit.py nueva "$PAR"
python figure.py "$R2" nueva
python -m pytest -q test_hold.py
```
