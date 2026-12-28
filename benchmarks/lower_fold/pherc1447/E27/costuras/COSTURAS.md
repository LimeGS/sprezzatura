# PHerc1447 · E27 · Costuras físicas

**La unión derivada cerró las 34 interfaces con superficie de este piloto en XYZ.** Se recorrieron los ocho bloques adyacentes de la región D de R2. El control separado (100,5,4) no tiene vecinos. Se preservan los OBJ y los ensayos fallidos. La malla derivada reutiliza triángulos completos de origen y asigna coordenadas comunes a extremos de costura. Es diferente del atlas que conserva todas las XYZ originales. Una autointersección previa persiste en A −90. Esta prueba no certifica continuidad de la imagen UV en una vuelta ni de la superficie fuera del dominio.

Comparación de los extremos antes y después de compartir XYZ (`costura.png`)

Los bloques 0 y 1 de la figura son (168,8,5) y (169,8,5) en ZYX. La línea de puntos corresponde a 6,47 µm. Se muestra la proyección ortogonal que conserva la dirección del mayor ajuste y una dirección de la costura. El ajuste canónico sigue el extremo de menor índice. La coincidencia geométrica deja visible una punta de ese bloque. Desconocemos cuál de las dos propuestas representa mejor el papiro.

## Medición inicial

[Protocolo y cambios tras cada diagnóstico](PROTOCOLO.md). Se tomó la geometría de turn-slim de R2 con y sin E24 en los bloques ZYX (168–169, 8–9, 5–6), con halo 14 en (168,9,5) y 12 en los otros siete. A/B comparten OBJ. C/D también. Las UV aquí corresponden al OBJ original, sin aplicar E21. El bloque (169,8,6) tiene solo halo en −90 y carece de superficie en −91. Las entradas de cada nivel se cotejaron con el SHA-256 de su recibo.

Se intersectó cada par de OBJ vecinos con su plano común de CT, X=3072, Y=5088 o Z=21632. Se limitaron las secciones al rectángulo de la cara común. De 48 comparaciones de pares, 34 tenían segmentos en ambos lados y 14 en ninguno. Ninguna tenía segmentos en un solo lado. La distancia se muestreó en los puntos medios hacia el segmento más cercano de la sección opuesta en ambos sentidos. Los máximos muestreados por grupo fueron 0,130 / 1,388 / 0,143 / 0,231 vóxeles en orden A −90, A −91, C −90, C −91. No es una cota de Hausdorff. Los elementos de partida están en baseline-*.json. Los valores exact cuentan coincidencias bit a bit entre segmentos orientados en cualquier sentido.

## Cómo se obtiene el derivado

1. Se buscaron vecinos mutuos únicos a un máximo de un vóxel en una banda de 12 por lado. Se incluyeron los contactos diagonales. No se aceptó una clase transitiva con dos índices de un mismo bloque. El primer representante por orden de bloque e índice da las XYZ canónicas. El orden de bloques recorre XYZ de 000 a 111, con Z como bit menos significativo. Los archivos stitch-*.json indican nombres en ese orden.
2. Se eligió la propiedad de cada cara por su centroide canónico. En los planos originales sobraron 9, 25, 14 y 0 semiaristas de costura en el núcleo. trial-*.json y reject-*.npz conservan el fallo. Se exploraron desplazamientos de propiedad de −8 a +8 vóxeles por eje en incrementos de 0,5. El primer recorrido de menor suma absoluta entre los candidatos de puntuación mínima por eje fue (+0,5, −4,5, −1) para las cuatro mallas. Las opciones y los 100 candidatos explorados quedan en route.json. Se ajustó en el propio piloto. No se probó en otros pliegues.
3. Los cortes existentes por parametrización pueden usar índices distintos en posiciones idénticas. Se exigieron dos semiaristas de bloques distintos con la misma geometría en sentido inverso y sin tercera incidencia. El ensayo zip-*.npz exigía igualdad directa y dejó cuatro semiaristas por resolver en cada −90. Distaban una unidad del último bit en X, 4,55 × 10⁻¹³ vóxeles. El segundo ensayo, stitch-*.npz, llevó un extremo por malla −90 a una de las dos representaciones. Se rechazan cadenas ambiguas. La comparación final de XYZ es exacta. Las caras nunca se crean por vecindad de píxeles.
4. Solo se cambiaron XYZ de extremos en el derivado. Se preservan por separado los índices y UV de origen. La vecindad se guarda por pares de semiaristas. En cada −90 hay dos clases virtuales que contienen dos índices de un bloque por cortes anteriores. No se debe soldar indiscriminadamente por posición. En las 15.458 clases de vértices de costura con posición en el núcleo, la estrella virtual de cada vértice tiene por enlace un solo camino o ciclo. Hay 32 encuentros de tres o cuatro bloques. Todos pasaron. corners-*.json informa las multiplicidades y excepciones.
5. La caja del dominio es XYZ [2560,3584) × [4576,5600) × [21504,21760) en vóxeles de CT. Las aristas de costura se emparejaron hasta seis vóxeles más allá del núcleo por punto medio. Fuera de ese margen quedaron 7, 45, 8 y 39 semiaristas sin pareja del halo exterior. El derivado conserva los triángulos asignados cuya caja toca el núcleo extendido en dos vóxeles y las caras de cada pareja hasta el margen de seis. La banda exterior sirve de guarda y no está cerrada. Se repitió la búsqueda de bordes sobre la selección final contando toda arista cuya caja toca el núcleo. Ningún borde artificial quedó sin pareja y no se rompió ningún borde heredado.

## Comprobaciones

| Geometría | Pares en núcleo¹ | Longitud mm | Encuentros de ≥3 bloques | Máximo ajuste XYZ, vóx. | Máxima distancia de centroide de origen, vóx. | Pares con cruce estricto² |
|---|---:|---:|---:|---:|---:|---:|
| A −90 | 4.451 | 70,910 | 8 | 0,2894 | 0,2101 | 5 → 1 |
| A −91 | 3.324 | 52,506 | 6 | 0,7485 | 0,4795 | 10 → 0 |
| C −90 | 4.403 | 70,238 | 10 | 0,2279 | 0,1385 | 2 → 0 |
| C −91 | 3.299 | 52,348 | 8 | 0,1849 | 0,2589 | 2 → 0 |

¹ Por punto medio. El total de 15.477 pares incluye contactos diagonales cerca de aristas de bloque. Las 34 interfaces de entrada por cara y los 32 encuentros de tres o cuatro bloques son recuentos independientes. Las cajas de arista que tocan el núcleo dan un denominador algo mayor.

² Caras de la misma selección con XYZ originales frente a las ajustadas, incluida la guarda. Se excluyen caras que comparten un índice. Un cruce estricto exige que un segmento atraviese el interior de un triángulo, lejos de los extremos. No descarta tangencia, contacto coplanario ni incidencia solo por arista. El derivado dio cero pares nuevos, cero entre bloques y cero entre vueltas. En A −90 quedó un par interno previo. No hubo inversión de normal de una misma cara ni área de origen a más de dos vóxeles por centroides de propiedad original. Las áreas de partida fueron 87,733 / 78,760 / 87,091 / 78,251 mm². Es una prueba de soporte y no una estimación de cobertura del papiro real. Consulte audit-*.json y between-*.json.

| Geometría | RMS de deformación local antes → después | p95 de ángulo de normales, ° | Máxima diferencia CT antes → después |
|---|---:|---:|---:|
| A −90 | 33,5640 → 33,5650 % | 21,885 → 21,885 | 3,734 → 0 |
| A −91 | 12,4204 → 12,4251 % | 26,404 → 26,255 | 8,708 → 0 |
| C −90 | 34,0788 → 34,0793 % | 22,265 → 22,585 | 8,864 → 0 |
| C −91 | 9,8952 → 9,8941 % | 29,015 → 28,934 | 3,526 → 0 |

Se mide la máxima desviación respecto a 1 de los valores singulares de XYZ → UV por cara incidente única, con RMS ponderado por su área 3D en cada estado. Aumenta en tres de los cuatro casos. Una arista de A −91 supera los 90° entre normales de caras vecinas tanto antes como después (90,092°). En las 46.431 correspondencias de extremos y puntos medios, los niveles de gris trilineales del CT nativo tras compartir XYZ coinciden por construcción. Se verificaron las huellas de los fragmentos de CT en la caché. La prueba detectaría una discrepancia de coordenadas o de muestreo. No demuestra que la elección del extremo acerque la superficie al borde anatómico. Archivos continuity-*.json, curves-*.npz y ct-inputs-*.json.

Un contraste exploratorio adicional promedió las coordenadas de cada extremo por bloque, sin generar otra malla. El desplazamiento máximo bajaría de 0,749 a 0,374 vóxeles. En A −91 y C −91 el p95 de desplazamiento sobre todos los extremos únicos por bloque crece. No se evaluaron distorsión ni cruces de esa alternativa y se mantuvo el derivado canónico. Ver symmetric-*.json.

## Contraste con un dominio compartido

Como control se tomaron los cuatro OBJ de jointAB y jointCD de R2 que abarcan (168,8,5) y (168,8,6). Se subdividieron sucesivamente por X, Y y Z sin desplazar los vértices originales. X atraviesa el dominio doble. Los planos Y y Z usan el halo de esa misma solución. Se conservaron los 1.349.502 identificadores de cara madre, las UV por esquina y el vector área por cara con error máximo por componente menor que 4 × 10⁻¹² vóxeles² en cada paso. Tras los tres cortes hubo 13.616 aristas compartidas por índice con sentidos opuestos y cero cruces estrictos entre semiespacios. Ver partition-*.json y partition-*.npz. Este contraste no es una resolución conjunta de los ocho bloques.

## Reproducción

Desde una copia nueva de esta carpeta, con R apuntando a la carpeta privada E26/ensayos/R2, su entorno Python 3.12, NumPy, SciPy, Matplotlib y compilador C++20, se puede ejecutar la siguiente secuencia. R debe ser una ruta absoluta. La prueba del CT usa la caché original y no requiere red.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -- AB90 AB91 CD90 CD91
python baseline.py
python fusion.py "$@"
python inspect_overlap.py AB90 AB91 CD90
python route.py "$@"
python partition.py "$@"
python stitch.py "$@"
python zip_exact.py "$@"
python validate.py AB CD
python corners.py "$@"
python continuity.py "$@"
python symmetric.py "$@"
python figure.py
python -m unittest -v test_seams
python replay_check.py
```

Para recuperar una superficie, por ejemplo A −90, se puede usar el siguiente código desde esta carpeta. La máscara keep actúa sobre la concatenación de las caras originales. Los índices de vértice de twin_edges son globales. Los índices de cara twin_faces son locales a twin_tiles. starts y face_starts son los desplazamientos por bloque. El campo indices selecciona las únicas filas de XYZ distintas de la entrada. Los archivos de esta carpeta forman un parche de las entradas con SHA comprobado.

```python
from baseline import tiles
from validate import replay

data = tiles("AB", 90)
report, z, xyz_original, xyz_vox, faces, owner, masks = replay(data, "AB90")
pairs = z["twin_edges"]
```

Las pruebas cubren distancia, empates, partición en tres planos, multiplicidad de aristas, precisión de representación, enlaces locales, deformación y consistencia de los archivos del piloto. El registro replay-check.log documenta la comparación de arreglos y métricas independientes del tiempo tras aplicar formato. Todo el análisis es local. La evidencia no habilita el procesamiento de una vuelta completa por sí sola.
