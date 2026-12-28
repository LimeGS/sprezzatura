# E27 · método, archivos y reproducción

La campaña es privada, junto a E26. La base de Git de referencia es `experiment/turn-slim-metric` en 8fec944, el commit de recuperación. Los cambios pendientes de E25 siguen aparte en recuperación (`../recuperacion/pendiente/despues-de-E25.patch`). No hay un commit de E27. No se modificó el motor, la rama de fibras ni el paquete de Vast. Se emplea el ejecutable verificado de E26 para macOS. La [validación previa de la recuperación](../E26/PRUEBAS.md) registra sus adaptaciones de compilación y sus comprobaciones pendientes. Las pruebas de aquí son experimentales. No confieren calificación de entrega al repositorio.

## Insumos y diseño

- Campo WSM a 17,28 µm y CT original de nivel cero a 8,64 µm, revisión y origen indicados en [E26](../E26/PLAN.md). Se restauran fragmentos en caché con control SHA-256, se verifican el campo corregido o sin corregir y el volumen de CT reconstruidos en formato NPY contra los recibos de [R2](../E26/ensayos/R2/METODO.md). La constancia del CT, la identidad de los archivos y la exactitud de la interpolación son afirmaciones distintas de la validez anatómica.
- La matriz de nueve coordenadas ZYX contiene el control (100,5,4) y el producto cartesiano (168–169, 8–9, 5–6). El [protocolo](PROTOCOLO.md) fija 12 nodos de margen, salvo los 14 del bloque (168,9,5) en ambas vueltas y geometrías. No se mezcló su fallo de 12 nodos con el rescate. Este ajuste utiliza el resultado conocido de R2, sin validación externa.
- A y B parten de un mismo OBJ. C y D parten del campo actualizado con E24. La repetición por nivel calcula determinísticamente el mismo campo E24 para −90 y −91, verificado contra su SHA. El solver conserva el tope de 3.600 iteraciones y el criterio de R2. E21 se ejecuta sobre la grilla como referencia histórica B y D. E27 aplica el nuevo atlas al OBJ de A y C. Las UV de E21 son un control de distorsión y fragmentación de la grilla. No se les atribuye la identidad topológica del OBJ.
- La rama de análisis se ejecutó en paralelo a la repetición nativa sobre los OBJ ya congelados en R2. La comprobación final vincula los datos nuevos a los mismos OBJ por SHA-256, en vez de usar la proximidad geométrica como prueba de igualdad. Los tres brazos de fibras se ejecutaron en un dominio doble separado. Ver [protocolo de fibras](fib27/PROTOCOLO.md) y [reserva de textura](reserva/RESERVA.md).

## Cómo se conserva la topología

En `results/<caso>/`, el OBJ estándar conserva posiciones y normales en el orden de entrada, las tres referencias XYZ de cada cara, su orientación y el número de caras. Las nuevas referencias a vértices de textura dependen del par carta e índice de origen. El archivo se relee y se compara numéricamente sin tolerancia en XYZ, normales e índices. El material necesita `atlas.obj`, `atlas.mtl` y `material.png` juntos. Los UV se normalizan tomando centros de píxel y se invierte verticalmente la textura de material por la convención OBJ. La vista directa con alfa es `CT0.png`. La vista `antes.png` muestra la primera preimagen sobre el soporte OBJ, sin la corrección de la grilla posterior del CLI.

Se enumeran parejas candidatas por cajas en una grilla espacial. Se prueban los seis ejes de separación de cada pareja de triángulos, con predicado de orientación filtrado y cálculo racional de respaldo para signos dudosos. Se permiten contactos sin área positiva. Los solapamientos se cuentan por pareja de caras, no por píxel ni por defecto físico. El grafo dual usa aristas del OBJ. Al añadir una cara, se excluyen las incompatibles de la misma carta. Entre seis órdenes deterministas, se elige la menor longitud total de aristas cortadas y, en empate, la menor cantidad de cartas. El empaquetado usa traslaciones enteras y márgenes. No se añadió textura a la máscara. Se reexamina la totalidad del OBJ exportado. Los errores de redondeo se miden por separado.

En `map.npz`, `labels` tiene una entrada por cara original. `shift_xy` contiene el desplazamiento por carta, en píxeles. `cut_vertices_faces` contiene los dos extremos de cada arista y sus dos caras. `source_conflicts` guarda todas las parejas solapadas de origen. Las referencias de los NPZ comienzan en cero. Para cada vértice de cara, la coordenada en píxeles de la imagen nueva es `(uv_um - uv_origin_um) / 8.64 + shift_xy[labels[face]]`. Los centros enteros se interpolan por baricéntricas y se cotejan contra una segunda rasterización de las UV guardadas. Se verifica manualmente la trilineal en hasta 4.096 posiciones por caso y el gris redondeado en todos los impactos. El CT muestra intensidades del volumen original en la cara de la malla antes del refinamiento de `xyz.npy`. Los píxeles no definen adyacencia.

## Métricas y derivados

- La distorsión por cara es el máximo de los dos errores absolutos de los valores singulares del jacobiano que transforma una base ortonormal tangente de XYZ en UV, frente a uno. La RMS se pondera por área 3D. El p95 de flexión usa el ángulo entre normales de caras de arista común. Es una medida local de cambio de normal, sin estimación de torsión física de las fibras.
- En [CT.csv](CT.csv) se evalúan centroides de A en cada núcleo semiabierto. Los rayos siguen el gradiente del campo original y las dos superficies conservan sus halos al detectar intersecciones. Se usan perfiles con intersección única, desplazamiento ≤2 vóxeles y borde inequívoco en los planos X impares, según el detector congelado de E25. El operador de ajuste del motor también ve el CT. El p95 no es verdad de terreno. La retención usa área de caras cuyos centroides están a dos vóxeles o menos del otro método. Las intersecciones estrictas de E26 excluyen coplanaridad, tangencias y contactos solo en el borde. La tabla excluye autointersecciones que comparten índice. La reparación incluye comprobaciones adicionales.
- En `ensemble/<grupo>/mesh.npz` se conserva la concatenación de posiciones XYZ en vóxeles para trazar cada índice. `tri` selecciona las caras de la malla derivada. `source_tile`, `source_face` y `tile_vertex_offsets` permiten reconstruir su origen. No contar los vértices sin cara. `uv_px` contiene tres puntos por cara, `twin_vertices` y `twin_uv_px` enlazan las dos semiaristas en sentidos opuestos. Una etiqueta de carta puede quedar desconectada al retirar el halo. Usar [components.json](components.json) para el recuento por componentes, no el campo charts de los recibos de ensemble. Se volvió a muestrear el CT después de ajustar los extremos. Los PNG son cortes de un atlas, sin afirmación de continuidad bilineal. El lector de [muestreo](muestreo/MUESTREO.md) corresponde a esta representación ensamblada.
- En `intrinsic` se desplegaron caras del derivado A a partir de aristas comunes. Se rechaza la adición a una carta si la cara se invierte, supera la cota de deformación o causa solapamiento con otra. Se inicia una carta nueva con cada semilla restante. Se da prioridad a las aristas entre bloques y se comprueba el resultado con otra medición de valores singulares. `metric.npz` conserva UV por esquina y etiquetas. La malla correspondiente está en ensemble. Solo se usan las equivalencias exactas de los extremos para la propagación. El índice 3D permanece intacto. La fase de muestreo se eligió a medio píxel de las semillas para no muestrear justo el origen compartido de caras de bloques distintos. No se compara identidad de píxeles entre dos parametrizaciones diferentes.
- Referencias (`references.json`) superpone las referencias raw, smooth, joint y E23 en la ventana histórica D por distancias de punto a triángulo. [Identidad](identidad/IDENTIDAD.md) examina las discordancias. [Reparación](reparacion/REPARACION.md) describe el parche interior y su sensibilidad. Los resultados en `ensemble/AB90-repair` usan `margin-0.002.npz`. Verificar cruces y calidad local antes de reutilizarlo.

## Repetición privada

Usar la carpeta original como origen de solo lectura. El lanzador de abajo crea un directorio nuevo. Son necesarios los recibos y cachés de E26, sus binarios para la misma plataforma, NumPy, SciPy, numcodecs, Pillow, un compilador C++20 y cabeceras de Boost.Multiprecision para el predicado robusto. Se reutilizó la instalación local. En otra plataforma deben reconstruirse las bibliotecas nativas y documentarse nuevas huellas. El protocolo de igualdad por bytes es específico de esta plataforma.

```sh
set -eu
export ORIG="/Users/user/Documents/ChatGPT/PHerc1447-90-91/E27"
export E26="$(dirname "$ORIG")/E26"
export R="$E26/ensayos/R2" SPZ_CLI="$E26/bin/sprezzatura"
export FIB27="$ORIG/fib27" SEAMS="$ORIG/costuras"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH="$E26/.venv/bin:/opt/homebrew/bin:$PATH" PYTHONPATH="$R/code"
export CPLUS_INCLUDE_PATH="/opt/homebrew/include"
export ATLAS=results JOBS=5 WORKERS=2
DEST="$(mktemp -d /private/tmp/PHerc1447-E27.XXXXXXXX)"
cp "$ORIG"/*.py "$ORIG"/*.cpp "$ORIG"/compile.sh "$DEST/"
cd "$DEST"
sh compile.sh
python repeat27.py
python atlas27.py
python physical.py
for group in AB90 AB91 CD90 CD91; do python assembly.py "$group"; done
python assembly.py AB90 "$ORIG/reparacion/margin-0.002.npz"
python components27.py
python develop.py AB90
python develop.py AB91
python references27.py
cp -R "$ORIG/costuras" "$ORIG/reparacion" "$ORIG/parches" .
python coverage27.py
python verify27.py
python arms27.py
cp -R "$ORIG/muestreo" "$ORIG/lectura-parches" .
cp "$ORIG/viewer.html.in" "$ORIG/viewer-test.js" .
python profiles.py
python cuts27.py
python viewer.py
python -m pytest -q -p no:cacheprovider test_e27.py
node viewer-test.js
```

El bloque de prueba final requiere pytest y Node. Las bandas de lectura se recuperan de la entrega. Se comprueban las huellas de malla, atlas y lector antes de consultar los perfiles. Los informes de [muestreo](muestreo/MUESTREO.md) y [lectura de parches](lectura-parches/LECTURA.md) explican cómo reconstruirlas. El ejemplo recupera los parches ya publicados y comprueba que su malla de entrada sea idéntica a la recién generada. Para recalcularlos seguir la sección de reproducibilidad de [ARAP](parches/ARAP.md) antes de ejecutar coverage27.py. Para repetir las intervenciones independientes consultar cada informe. Los códigos de la campaña original están en [executed](executed/). Las versiones entregadas en la raíz incluyen un control adicional de reanudación y usan el directorio results por defecto. Para reanudar, volver al mismo directorio de trabajo con las variables anteriores y volver a ejecutar el paso interrumpido. Los lotes de extracción, atlas y CT conservan la huella de receta y archivos, verifican el contenido y apartan las salidas parciales o inválidas bajo .interrupted. Las pruebas de ensamblado y despliegue auxiliar son por grupo, requieren una carpeta de salida nueva si el grupo quedó parcial. No se debe combinar un checkpoint de macOS con un binario Linux ni usar una salida de otro margen como si fuera la misma. El archivo de entrega queda bloqueado contra el relanzamiento de los lotes por MANIFEST.sha256.
