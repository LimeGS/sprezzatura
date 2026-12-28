# PHerc1447 · E26 R2 · método y reproducción

Campaña local de CPU en la Mac sobre la extracción nativa del campo de PHerc1447. Se mantuvieron el CLI, los niveles −90/−91, el paso de hoja 1,016, el CT original de 8,64 µm, el campo de 17,28 µm, el halo de 12 nodos, el filtrado de componentes y los controles de la primera ronda. Cada geometría alimenta dos parametrizaciones. A y C usan el raster aplanado mediante turn-slim. B y D usan E21 sobre los mismos triángulos que A y C. E24 corrige un único campo para ambas vueltas. La grilla de muestras no se considera una malla válida hasta comprobar su conectividad.

## Procedencia

- La base es la carpeta privada E26 v2. El checkout de referencia es 8fec944 en experiment/turn-slim-metric. No se editaron los repositorios Git ni la corrida anterior. El código científico y los resultados de esta iteración son locales. Ver [protocolo](protocol.md), [campaña anterior](../../HALLAZGOS.md) y [pruebas anteriores](../../PRUEBAS.md).
- Se eligió un límite uniforme de 3.600 iteraciones para todo el piloto tras agotar 1.200 en R1. No se especificó rtol, se conserva el 1e-6 del motor en CPU. En engine/src/workflow/sheet_extract.cpp, líneas 7394–7426, la parada por disminución relativa de energía es diferente de una prueba sobre el gradiente. La convergencia no acredita cobertura, normal correcta ni ausencia de cruces.
- Los recibos de ejecución (`run/pilot/`) y registros (`log/`) conservan comandos, tiempos, rutas temporales y acuses del CLI. Cada grupo registra los SHA-256 de fuentes, insumos, herramientas y resultados. El runner generado se conserva en run/retry-kit/tools. Su única diferencia científica con v2 es el presupuesto del solver. Se usaron hasta cinco coordenadas en paralelo, un proceso por coordenada, con cuatro lectores cada uno. Se ejecutaron también ablaciones independientes. La red se usó para los metadatos públicos y se reutilizó la caché local. Sin SSH ni GPU.
- Comparación de huellas (`reproducibility.json`) y [solver](solver.csv). Las dos celdas fallidas de la primera ronda tienen como precedente el reintento AB de 1.200 y CD diagnóstico de 300. Para los siete bloques emparejados de R1 se exige identidad de archivos de geometría, máscaras, atlas, CT, distorsión y errores de borde. Los archivos de configuración y tiempos cambian. Las ablaciones y los prototipos usan esas salidas verificadas de R1 como referencia.
- Los scripts originales de control y los análisis previos al formato están en executed. El monitor inicial permitía finalizar si había nueve archivos de estado, independientemente del código de salida. Se agregó una validación separada en code/certify.py para este piloto. El monitor y el script de lote entregados comprueban estados fallidos y la caché del análisis está vinculada a los recibos. La verificación comprueba integridad y alcance. No decide la validez científica.

## Criterios y limitaciones

1. Solo se incluyen pares validados por el runner. Los casos vacíos o con superficie solo en el halo se conservan con su estado. El denominador de borde lo forman los rayos correspondientes, con gradiente y borde inequívocos. La distancia a mallas de referencia y la retención por centroides a dos vóxeles son indicadores geométricos. No miden la fracción conocida de papiro real ni la legibilidad de la tinta.
2. Un cruce es un par de caras con intersección estricta de segmento y triángulo. Una autointersección excluye caras que comparten un índice. No se descartan contactos tangenciales, aristas coincidentes ni coplanaridad. Los pares pueden concentrarse en un solo defecto. En stages se distingue total de testigo en el núcleo. El OBJ incluye halo y la grilla usa celdas de propiedad local. Las caras y denominadores difieren. El soporte común también se informa por separado.
3. El ensayo de costura vuelve a resolver el dominio doble de (168,8,5) y (168,8,6), con halo exterior. Se parte la misma malla en X=3.072. Se comparte cada vértice de corte por clave de arista y se interpola UV por esquina y carta. Se comprueban áreas orientadas por cara, bordes emparejados en sentidos opuestos, longitudes, topología, cruces, retención y normales. El área de los fragmentos se compara contra la malla conjunta antes de cortar. Las dos mallas iniciales son otra reconstrucción. No se soldaron dos triangulaciones arbitrarias. La banda de ±8 vóxeles usa centroides y distancias a la cara más cercana, con p95 por cara y RMS de distorsión ponderado por área. Los bordes abiertos de la banda se contabilizan por separado. El indicador local_checks no contempla el aumento de RMS ni acredita cierre global.
4. Las ablaciones modifican un factor por vez respecto del tratamiento que se especifica. Suavizado solo conserva el filtro común de E24. Sin refinamiento usa turn_metric.iterations=0. Sin anclaje desactiva sheet_lock por completo. Las últimas dos parten del campo E24. common.py vuelve a medir los errores en la intersección de rayos válidos sobre los planos X impares. El tratamiento E24 usa planos pares para su actualización. El anclaje del CLI usa el CT, de modo que esos planos no son una validación totalmente independiente.
5. El visor de capas (`capas.html`) conserva la primera intersección de cada píxel UV como vista base e inspecciona las demás en orden de cara. El motor de CPU usa la primera cara que cubre el píxel. La reproducción independiente enumera por coordenadas baricéntricas todas las muestras en centros de píxel. Se marca una separación mayor a 2 vóxeles respecto de la primera. Los NPZ layers-* conservan el OBJ indexado, UV, todas las muestras y el CT interpolado. Los PNG -last son solo una vista de una muestra adicional. El muestreo a 8,64 µm no alcanza todas las caras subpíxel. Los puntos de una misma posición UV no se fusionan. Cada archivo se coteja en 4.096 posiciones con interpolación trilineal independiente. La rama de capas es un diagnóstico y conserva también cualquier defecto previo de la malla original.

## Uso local

Desde R2 en la carpeta privada, para inspeccionar un píxel de columna x y fila y en el NPZ de −90 de E24 se puede usar el entorno de E26.

```python
import numpy as np
a = np.load("layers-CD90.npz")
x, y = 0, 0
i = y * a["shape_yx"][1] + x
s = slice(*a["offsets"][i:i + 2])
print(a["source_face"][s], a["sample_xyz_vox"][s], a["ct"][s])
```

Para repetir el piloto, copiar code y protocol.md en una carpeta nueva hermana de R2 bajo ensayos. Desde esa carpeta, con el CLI para Mac y Python 3.12 del entorno E26, ejecutar el lote y el monitor. No reutilizar las salidas de esta campaña para una receta distinta. El procesamiento de referencias y rayos puede tardar varios minutos después de las extracciones.

```sh
export SPZ_CLI="$(cd ../.. && pwd)/bin/sprezzatura"
source ../../.venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sh code/batch.sh && python code/monitor.py && python code/tabulate.py
```

Para las ablaciones usar code/isolate.py con jointAB y jointCD en 168 8 5 y smooth en 169 9 5, 169 9 6 y 100 5 4. code/ablate.py acepta unlock y unrefined. Requieren las configuraciones del lote y salidas nuevas. code/join.py AB CD y code/band.py miden la frontera. code/contrast.sh reúne los contrastes después de los diagnósticos y requiere sus archivos de salida .exit. code/bridges.py y code/overlap.py analizan AB CD smooth unrefined unlock. code/layers.py y code/viewer_layers.py construyen la vista interactiva del bloque conflictivo. Los ensayos exploratorios no cambian las opciones de ejecución remota.
