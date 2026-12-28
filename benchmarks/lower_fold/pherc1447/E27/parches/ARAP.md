# PHerc1447 · E27 · Compromiso entre deformación y cortes

**Resultado exploratorio en ocho bloques, con guarda.** El aplanado local por parches redujo el RMS ponderado por área de 31,73 % a 5,33 % en −90 y de 22,89 % a 4,89 % en −91. Conservó exactamente las 870.542 y 789.045 caras escogidas y sus coordenadas XYZ. Las cartas no se solapan. El resultado satisface [el objetivo exploratorio](PROTOCOLO.md). **No pasa el criterio del 1 %** y sigue fragmentando la superficie en miles de cartas.

Comparación de los seis atlas (`comparacion.png`)

CT de los parches sin reducción de resolución para −90 (`AB90/CT0.png`) y −91 (`AB91/CT0.png`). Ambas imágenes contienen un canal gris y una máscara alfa. El valor gris cero y la ausencia de soporte son estados diferentes. Cada atlas se ordenó para ocupar un rectángulo. El orden no indica continuidad ni orientación de lectura.

## Mismo soporte, tres aplanados

| Vuelta y método | RMS | p95 por área | Área sobre 1 % | Cartas conexas | Aristas separadas | Pares de costura en una misma carta |
|---|---:|---:|---:|---:|---:|---:|
| −90 · turn-slim | 31,73 % | 63,69 % | 88,52 % | 69 | 4.738 | 0 de 4.530 |
| −90 · parches | 5,33 % | 12,65 % | 56,35 % | 2.813 | 37.392 | 4.226 de 4.530 |
| −90 · intrínseco | 0,188 % | 0,480 % | 0 % | 7.466 | 269.602 | 3.564 de 4.530 |
| −91 · turn-slim | 22,89 % | 47,94 % | 93,55 % | 88 | 3.733 | 0 de 3.416 |
| −91 · parches | 4,89 % | 11,30 % | 55,71 % | 2.181 | 31.140 | 3.262 de 3.416 |
| −91 · intrínseco | 0,188 % | 0,479 % | 0 % | 7.357 | 243.188 | 2.704 de 3.416 |

Una carta es una componente conexa por aristas 3D cuyos dos extremos tienen las mismas UV orientadas en sentido contrario. Se cuentan 1.304.177 aristas interiores en −90 y 1.181.427 en −91, sumando aristas propias del OBJ y los pares explícitos entre bloques. No se presumen adyacencias por proximidad. Los pares originales tienen contacto físico también en el control. La última columna indica si la arista común queda además representada una sola vez en el plano del atlas.

Los cortes de parches afectan al 2,87 % y al 2,64 % de las aristas. El máximo de distorsión por cara llega prácticamente al 25 %. El error por cara es la mayor desviación de los valores singulares del jacobiano tangente XYZ → UV respecto a la unidad. Tanto el RMS como el p95 y las fracciones de área se ponderan por área 3D. Cifras de −90 (`AB90/check.json`) y −91 (`AB91/check.json`) obtenidas releyendo las coordenadas de los archivos. Incluyen la guarda. El área de las caras comunes suma 89,22 y 80,37 mm².

## Cuánto ocupa cada carta

Ordenadas por área, las 150 cartas más grandes de −90 y las 139 de −91 reúnen al menos el 95 % del soporte de los parches. El control requiere 9 y 7 para alcanzar ese porcentaje y el método intrínseco requiere 832 y 933. Las 1.545 y 1.110 cartas de una sola cara en los parches apenas suman el 0,17 % y el 0,14 % del área. La carta más grande alcanza solo 1,68 y 1,72 mm², respectivamente. La cantidad de cartas y su extensión importan para la lectura, y una carta grande puede contener muchos bordes internos abiertos. Concentración en −90 (`AB90/areas.json`) y en −91 (`AB91/areas.json`).

## Cómo se construyó

1. Se conservaron como referencia los archivos ensemble/AB90/mesh.npz y ensemble/AB91/mesh.npz originales de E27, sin reparar la autointersección heredada en −90. Se comprobó su SHA-256. XYZ e índices proceden de esos archivos, en su orden original. Cada cara i usa las tres esquinas de uv_px[i] de los archivos `AB90/metric.npz` y `AB91/metric.npz`. Solo cambia la parametrización de la malla seleccionada. Este ensayo no modifica la extracción ni el winding field.
2. Se dividió por centroide en celdas XYZ fijas de 96 vóxeles, unos 0,83 mm por lado. Se usaron coordenadas compartidas solo en los extremos emparejados de las costuras para resolver el atlas. Los índices 3D originales permanecen intactos. Se ajustaron 354 y 339 componentes iniciales. La inicialización sincroniza marcos tangentes por direcciones complejas en el grafo de caras. Se resuelve un laplaciano de conexión con un anclaje y estabilización de 10⁻⁷. El ajuste ARAP alterna seis pasos de mínimos cuadrados globales y estimación local de rotaciones propias, ponderados por área. El último giro toma como orientación aproximada la proyección de Z. No hay orientación anatómica garantizada.
3. Inicialmente hubo 410 y 141 inversiones. Se desplegaron de nuevo todas las caras invertidas o con error superior al 25 %, 19.455 y 11.474 en total, mediante el desarrollo acotado de E27. Tras ello aún había 18.584 y 2.259 pares solapados en el plano. El crecimiento por aristas evitó esos conflictos al separar cartas. Se revalidaron los atlas empaquetados con el detector de interiores de E27. Cero inversiones y cero solapamientos positivos finales.
4. Se muestreó el CT original por interpolación trilineal en los centros de píxel, a 8,64 µm por píxel, sobre posiciones baricéntricas de las caras. Las muestras de control difirieron menos de 10⁻⁶ niveles. En −90 quedaron 1.190.958 píxeles cubiertos frente a 1.210.637 del control, y en −91 quedaron 1.073.211 frente a 1.096.655. La cantidad cambia con el jacobiano y la fase de muestreo. El área de las caras sin ningún centro de píxel bajó del 8,76 % al 7,51 % y del 7,99 % al 7,60 %. Se preservaron también esas caras. El indicador describe el muestreo, sin equivalencia directa con cobertura física del papiro.

## Alcance

Se mantienen las limitaciones del soporte cosido de partida. No hay validación de la continuidad visual al atravesar cada corte de estas nuevas cartas. El lector de banda de E27 se generó para las UV de la referencia y no es compatible con este despliegue. Sería necesario recalcular esa banda. El error físico respecto al CT y las autointersecciones de XYZ son los de la malla inicial. No se valida otra hoja, el cierre angular ni la lectura de tinta. La comparación no permite promover E24 ni atribuir una mejora a fibras.

## Sensibilidad de ponderación

Se ensayó una segunda parametrización en los parches con caras problemáticas, después de conocer los resultados de la primera. La [regla de ponderación](SENSIBILIDAD.md) permitió cambiar 36 y 44 parches. En −90 el número de cortes bajó de 37.392 a 35.985 y las cartas de 2.813 a 2.804, pero el RMS aumentó de 5,33 % a 5,68 %. En −91 los cortes bajaron de 31.140 a 30.003, las cartas de 2.181 a 2.154 y el RMS subió de 4,89 % a 5,22 %. La mejora en continuidad es reducida. Se conserva el ensayo primario como referencia para este compromiso. −90 ponderada (`weighted/AB90/check.json`) · −91 ponderada (`weighted/AB91/check.json`).

## Reproducibilidad

Entorno nativo de E26 para Python 3.12, con NumPy, SciPy, Pillow y matplotlib. Usar una carpeta nueva y copiar allí solo los archivos Python de esta carpeta. Exportar R con la ruta absoluta de E26/ensayos/R2 y E con la carpeta de E27 que contiene los scripts, assembly, ensemble, intrinsic, costuras, charts27.so y develop_kernel.so. Las bibliotecas se pueden compilar en una copia de trabajo con el script de E27. No se necesita red. Los resultados primarios requirieron 41,61 s y 36,53 s en la Mac, con trabajos de fondo, y un máximo de aproximadamente 1,14 GB por proceso. Las variantes ponderadas tardaron 55,39 s y 44,52 s en las mismas condiciones generales. La medición excluye las comprobaciones adicionales de audit_patches.py y areas.py.

```sh
export R
export PYTHONPATH="$E:$R/code"
export PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python patches.py AB90 && python patches.py AB91
python audit_patches.py AB90 AB91
python weighted.py AB90 && python weighted.py AB91
(cd weighted && python ../audit_patches.py AB90 AB91)
python areas.py AB90 AB91
python figure.py
python -m pytest -q test_patches.py
```

Cada report.json identifica por SHA-256 la malla de entrada y los productos locales. El archivo check.json correspondiente repite con otra fórmula el cálculo de deformación, comprueba la máscara de salida y reconstruye la conectividad por coincidencia exacta de los extremos UV en aristas válidas. Se utiliza el detector de solapamientos de E27 en ambas comprobaciones. Se añadió un control para conjuntos sin aristas de costura después de calcular estas vueltas. Ambas contienen miles de aristas de costura.

## Controles locales del ensayo

Pasaron los tres ensayos sintéticos de [test_patches.py](test_patches.py) y los controles de Ruff sobre los seis scripts. Se comprobó una costura con diedro de 90°, la detección de caras invertidas y del umbral local del 25 %, y la separación de dos láminas con la misma proyección. Registro de las pruebas (`tests.log`). Para comprobar la integridad de la copia se puede ejecutar `shasum -a 256 -c SHA256SUMS` en esta carpeta.
