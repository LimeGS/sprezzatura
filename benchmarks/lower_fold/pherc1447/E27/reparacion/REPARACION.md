# PHerc1447 · E27 · Cruce residual del ensamblado A

**El candidato de margen 0,002 vóxel separa el único par de caras no adyacentes que todavía se atravesaba en −90.** Queda como derivado experimental. El cambio es inferior a la resolución física del CT. Los doce triángulos modificados siguen muy distorsionados y el error del indicador de borde sube levemente.

[Protocolo inicial](PROTOCOLO.md) · Datos de entrada (`baseline.json`) · Ensayo inicial (`audit.json`) · [Estudio de sensibilidad](SENSIBILIDAD.md) · Sensibilidad por margen (`sensitivity.json`) · Revisión de la alternativa (`sensitivity-audit.json`) · Muestreo CT (`pixels.json`)

## Localización

El piloto utiliza las ocho coordenadas contiguas de los índices de bloque Z 168–169, Y 8–9 y X 5–6. A conserva el campo sin E24. Se usó la selección de caras y coordenadas de costura de E27, con su franja de guarda y el rescate de margen 14 en (168,9,5). Los conteos corresponden a esta selección. Los OBJ originales de los bloques completos siguen intactos.

La intersección se localizó en el bloque (169,9,5), cerca de XYZ (2842,8043, 5173,1014, 21713,9997) en vóxeles de CT. Las caras 405929 y 406959 del ensamblado corresponden a las caras 60981 y 62351 del OBJ de ese bloque, contando desde cero. Al admitir también parejas que comparten un vértice, aparecen dos cruces adicionales en el mismo defecto. Las dos posiciones de vértice que se modifican están separadas originalmente solo 0,01370 vóxel, unos 0,1184 µm. Esta escala explica por qué pequeños desplazamientos pueden modificar mucho las normales locales.

| Prueba estricta | Original ensamblado | Margen 0,01 | Margen 0,002 |
|---|---:|---:|---:|
| −90, pares sin índices comunes | 1 | 0 | 0 |
| −90, pares que comparten índices | 2 | 0 | 0 |
| −91, todos los pares distintos | 0 | 0 | 0 |
| −90 frente a −91 | 0 | 0 | 0 |
| Caras en −90 | 870.542 | 870.542 | 870.542 |
| Caras en −91 | 789.045 | 789.045 | 789.045 |

El criterio global es el de E26 para un segmento que atraviesa estrictamente el interior de un triángulo. El recuento se amplía también a los pares que comparten un índice, informados por separado. Una segunda prueba local resuelve el sistema lineal de cada segmento contra la cara opuesta y exige separación positiva de los pares sin vértices compartidos que puedan entrar en contacto. El control global no descarta coplanaridad, tangencias ni todas las formas de contacto entre bordes.

## Procedimiento

Se inmovilizan las aristas abiertas, los vértices de las parejas de costura y las actualizaciones previas de la unión. Para las dos caras se prueban normales a planos separadores obtenidas de sus propias normales y productos cruzados de aristas, en ambos sentidos, y 4.096 direcciones sobre una esfera. Por dirección se proyectan los vértices sobre los dos semiespacios y se elige por bisección la posición del plano que minimiza la suma cuadrática del desplazamiento. Las propuestas se ordenan por esa suma. La de menor norma del conjunto pasó el control local en cada margen. La búsqueda discreta no prueba un mínimo global. Se mantienen todas las caras, índices y coordenadas UV. Deben recalcularse las normales derivadas y remuestrearse el CT al cambiar posiciones.

El primer ensayo de margen 0,01 conservó la orientación, pero cambió la normal de una cara hasta 45,52°. Se ensayaron después cinco márgenes. A 0,001 y 0,0005 reaparece el cruce al redondear las coordenadas locales de la zona a precisión simple en vóxeles absolutos. Entre los márgenes probados, 0,002 fue el menor que pasó la comprobación de vecindad redondeando a precisión simple en vóxeles absolutos y también en µm absolutos. Estas dos pruebas de redondeo son locales. Las verificaciones sobre el ensamblado completo se hicieron en doble precisión.

| Medida sobre las 12 caras modificadas | Antes | Margen 0,01 | Margen 0,002 |
|---|---:|---:|---:|
| Desplazamiento máximo, vóxeles | 0 | 0,005472 | 0,001472 |
| Mayor giro de normal | 0° | 45,52° | 14,38° |
| Máximo aumento de área por cara | 0 % | 30,48 % | 0,855 % |
| Área total de las 12 caras, µm² | 694,1908 | 694,5861 | 694,1874 |
| RMS de distorsión ponderado por área | 253,84 % | 230,97 % | 252,96 % |
| Error de borde p95, vóxeles | 1,09597 | 1,09783 | 1,09647 |
| Error de borde medio absoluto, vóxeles | 1,01020 | 1,01026 | 1,01022 |
| Máximo cambio absoluto de nivel CT0 en centros de píxel | 0 | 0,01321 | 0,00355 |

La distorsión usa el mayor valor absoluto de la desviación respecto de uno de los dos valores singulares del jacobiano de la base tangente a UV. Las doce caras se seleccionan por incidencia con los dos vértices desplazados. El RMS es local y no describe la vuelta completa. El indicador de borde usa los doce centroides antes y después con una dirección local común dada por el gradiente del campo original y la detección de E25 en planos X impares. Todos los perfiles de esta comprobación local fueron clasificables. No hubo elección por su ajuste al CT ni un control físico independiente.

Solo tres caras alcanzan un centro de píxel del render a 8,64 µm en la fase de muestreo original. Los tres niveles redondeados a 8 bits son idénticos en los tres casos. Eso no demuestra precisión geométrica. La geometría se corrige por debajo del tamaño de un vóxel. No hay evidencia suficiente para generalizar esta corrección de un caso aislado a los demás bloques del rollo.

## Aplicar el derivado de sensibilidad

Elegir una sola de las dos alternativas para −90. El archivo `margin-0.002.npz` contiene dos índices globales base cero, 319507 y 319516, y sus coordenadas absolutas en vóxeles. El primer ensayo (`patch90.npz`) se conserva aparte. No hay parche para −91. Los índices son válidos únicamente para la concatenación de los ocho arreglos de vértices según el orden de stitch-AB90.json. Los hashes de los ocho OBJ y la huella del parche de costura forman parte de los controles previos.

```python
import numpy as np
# p tiene la concatenación XYZ en vóxeles tras aplicar stitch-AB90.npz.
q = p.copy()
with np.load("margin-0.002.npz") as patch:
    idx = patch["indices"]
    if not np.array_equal(p[idx], patch["original_vox"]):
        raise ValueError("La geometría de origen no coincide")
    q[idx] = patch["xyz_vox"]
```

## Reproducción privada

Usar el entorno Python 3.12 de E26, compilador C++20 local, directorio R de E26 R2, directorio S con los recibos y archivos stitch-AB90 y stitch-AB91 de E27 y directorio E27 con topology.py, render27.py y local27.py. Desde esta carpeta, exportar las tres rutas absolutas con los nombres R, S y E27, y ejecutar `sh repeat.sh /ruta/nueva`. El script crea un destino independiente. Requiere unos 75 MB de espacio temporal y los fragmentos locales de CT y del campo. No usa red. Los primeros intentos tropezaron con dos homónimos de módulos del entorno E26. Los nombres de los scripts y la lectura de bordes se aislaron antes de repetir. Ver registro de la repetición (`replica.log`).

Para cotejar una repetición terminada, ejecutar desde la entrega `python compare.py /ruta/nueva`. Se cotejan los parches completos por bytes, las métricas cuantitativas de los JSON excluyendo tiempos y las rutas relativas del informe. La comparación con la repetición local está en `comparacion.log`.
