# PHerc1447 — Resumen de toda la investigación

Desde E0 hasta E25 trabajamos sobre tres problemas fundamentales de la reconstrucción virtual de papiros.

1. **Precisión anatómica.** Encontrar la superficie exacta donde está depositada la tinta.
2. **Distorsión geométrica.** Aplanar el papiro sin deformar las letras.
3. **Continuidad física.** Evitar que la reconstrucción salte de una hoja a otra, especialmente en los pliegues.

Todo esto utilizando nuestro Winding Field, Sprezzatura y el CT original de **8,64 µm a 116 keV**.

---

## 1. E0–E8 — Encontrar la superficie exacta del papiro

Investigamos cómo identificar el recto del papiro utilizando información del CT.

Probamos:

- Transiciones entre fibras horizontales y verticales.
- Perfiles de densidad.
- Detección adaptativa de bordes.
- Simulación física de contactos entre hojas.
- Machine learning con ExtraTrees.
- Continuidad de fibras.
- Reconstrucción inversa.

### Mejor resultado — E6

Desarrollamos un método que corrige la posición de los vértices de la malla utilizando perfiles de intensidad del CT.

| Métrica | Antes | Después |
|---|---:|---:|
| Error medio w058 | 29,34 µm | **6,95 µm** |
| Error medio w060 | 29,06 µm | **7,20 µm** |
| Dentro de un vóxel w058 | 15,79 % | **75,33 %** |
| Dentro de un vóxel w060 | 15,73 % | **73,69 %** |

Procesamos ambas mallas con menos de 1 GB de RAM por ejecución.

**Conclusión:** conseguimos reducir aproximadamente un 75 % el error respecto del borde CT en las zonas medibles. Todavía falta demostrar que ese borde corresponde exactamente a la superficie de escritura.

---

## 2. E9–E15 — El problema matemático del aplanado

Nuestro objetivo original era conseguir una distorsión máxima inferior al **1 %** en toda la superficie.

Probamos diferentes estrategias de optimización:

- SLIM.
- Optimización conjunta XYZ y UV.
- Adam.
- Reextracción a diferentes resoluciones.
- Información de fibras.
- Lasagna.
- Modificación de la conectividad.

### Descubrimiento importante

Demostramos matemáticamente que, para determinadas configuraciones de nuestras mallas, es imposible alcanzar el 1 % manteniendo simultáneamente la geometría, la continuidad y la conectividad.

| Malla original | Límite inferior demostrado de distorsión máxima |
|---|---:|
| w058 | >76,46 % |
| w060 | >88,96 % |

Esto explica por qué aumentar las iteraciones del optimizador no solucionaba determinadas regiones.

Teníamos que modificar la geometría o introducir cortes.

### E15 — Primera solución

Conseguimos una distorsión máxima de **0,999996 %** utilizando 4.649 dominios independientes.

El inconveniente era la fragmentación excesiva del papiro.

---

## 3. E16–E21 — Reconstrucción y nuevo sistema de aplanado

Desarrollamos métodos para corregir la geometría sin perder superficie durante el proceso.

Introdujimos controles de:

- Intersecciones de rayos.
- Cobertura.
- Inversión de triángulos.
- Desplazamiento de vértices.
- Cambios de capa.
- Coherencia con el CT.

En E20 conseguimos conservar **11.069.260 intersecciones previamente únicas** durante la corrección.

### E21 — Uno de los principales avances

Desarrollamos dos representaciones complementarias.

**Modo continuo:** permite visualizar y leer la superficie completa.

**Modo atlas:** divide la superficie en tiras independientes para minimizar la distorsión local.

| Métrica continua | w058 | w060 |
|---|---:|---:|
| Triángulos | 3.623.502 | 3.761.628 |
| Distorsión mediana | 2,237 % | 2,238 % |
| Distorsión P95 | 9,223 % | 9,204 % |
| Distorsión P99 | 11,272 % | 11,312 % |
| Distorsión máxima | ~100 % | ~100 % |

En el modo atlas obtuvimos una distorsión local prácticamente nula, a precisión numérica.

| Malla | Tiras independientes |
|---|---:|
| w058 | 1.667 |
| w060 | 1.663 |

**La limitación** es que las distancias entre tiras independientes no están garantizadas.

Por eso necesitamos conservar ambas representaciones.

---

## 4. Pasamos a nuestras propias vueltas de Winding Field

Hasta ese momento utilizábamos principalmente w058 y w060 como controles geométricos.

Después comenzamos a trabajar directamente con nuestro campo de PHerc1447 y las vueltas **−90 y −91**.

Usamos:

- Winding Field WSM + fibras.
- Resolución del campo de 17,28 µm.
- CT original de 8,64 µm.
- Eje central suavizado de 44 puntos.
- Nuestro extractor turn-slim.

En una franja de 360° obtuvimos los siguientes resultados.

| Distorsión RMS | Antes | Después |
|---|---:|---:|
| −90 | 15,56 % | **3,01 %** |
| −91 | 15,67 % | **2,95 %** |

Una reducción cercana al 80 %, aunque también disminuyó el área triangulada. La prueba cubrió una franja de 0,36 mm de altura.

---

## 5. E22 — Corregir el pliegue inferior

Identificamos una región particularmente problemática en la parte inferior de ambas vueltas.

Las fibras aparecían torcidas y la superficie presentaba deformaciones importantes.

Desarrollamos un método que utiliza la orientación de la textura del CT para guiar el aplanado.

| Torsión aparente | Original | E22 |
|---|---:|---:|
| −90 | 16,31° | **12,95°** |
| −91 | 14,31° | **12,17°** |

Conservamos:

- 139.707.626 triángulos.
- Las intersecciones únicas existentes en 8.480.848 sondas.
- La cobertura de las celdas evaluadas.

Sin embargo, el núcleo del pliegue seguía presentando problemas graves.

Esto nos llevó a investigar la geometría 3D.

---

## 6. E23 — Descubrimos que las mallas se atravesaban

Encontramos **2.256 pares de triángulos cruzados** entre ambas vueltas.

Dividimos el problema en cinco regiones.

| Región | Cruces originales | Después de E23 |
|---|---:|---:|
| A | 136 | 0 |
| B | 704 | 0 |
| C | 336 | 0 |
| D | 868 | 868 |
| E | 212 | 212 |
| **Total** | **2.256** | **1.080** |

Eliminamos aproximadamente el 52 % de los cruces.

También desarrollamos trazadores sobre el CT tridimensional para investigar si las fibras continuaban sobre otra malla.

Encontramos evidencia de posibles saltos de capa, especialmente en B.

El problema más complejo quedó en D. Las tres correcciones que intentamos generaban nuevas autointersecciones.

---

## 7. E24 — Reconstrucción conjunta de las dos vueltas

Este fue uno de los cambios conceptuales más importantes.

En lugar de corregir cada malla independientemente, reconstruimos ambas como dos niveles diferentes de un mismo campo escalar continuo.

Esto permite imponer una separación geométrica coherente entre las vueltas.

### Resultado en la región D

| Métrica | E23 | E24 |
|---|---:|---:|
| Cruces entre vueltas | 868 | **0** |
| Autointersecciones | 1.171 | **0** |
| Área con CT ≥80 en −90 | 83,64 % | **92,21 %** |
| Área con CT ≥80 en −91 | 89,44 % | **94,39 %** |

Pero encontramos un problema nuevo.

De las 20.612 posiciones brillantes anteriores, 2.217 quedaron alejadas de ambas superficies reconstruidas.

Las clasificamos provisionalmente.

| Posible explicación | Puntos |
|---|---:|
| Salto de capa previo | 1.307 |
| Posible pérdida de cobertura | 395 |
| Indeterminados | 515 |
| **Total** | **2.217** |

Todavía necesitamos distinguir cuánto corresponde a errores anteriores corregidos y cuánto a material que estamos perdiendo.

---

## 8. E25 — Integración con la extracción nativa

Integramos la actualización del campo de E24 con el proceso de extracción nativa de turn-slim y el atlas de E21.

Probamos dos regiones reales.

Descubrimos algo importante: la extracción nativa de control ya tenía cero cruces en esas regiones.

Además, aunque E24 aumentó la intensidad del CT, empeoró algunos indicadores de precisión de borde y cobertura.

| Posiciones anteriores cubiertas | Cantidad |
|---|---:|
| Control nativo | 18.281 |
| E24 | 18.129 |

**Por eso todavía no adoptamos E24 como método predeterminado.**

Puede resultar útil en determinadas regiones patológicas, pero debemos comprobarlo experimentalmente.

---

## 9. Procesamiento por bloques

Preparamos el sistema para procesar las vueltas completas sin cargar todo el volumen en memoria.

Dividimos una región en ocho bloques y comparamos el resultado contra el procesamiento en una sola pieza.

| Validación | Resultado |
|---|---|
| 1.442.448 nodos del campo | Coincidencia exacta |
| Coordenadas XYZ | Coincidencia exacta |
| Máscaras | Coincidencia exacta |
| Valores CT entre métodos | Coincidencia exacta |
| Triángulos conservados | 531.658 |
| Píxeles CT verificados independientemente | 268.775 |
| Error máximo de interpolación | 0,00000763 / 255 |

Esto demuestra que podemos procesar esa región por bloques sin introducir diferencias en el resultado.

Falta verificarlo a escala completa.

---

## 10. Estado actual

| Componente | Estado |
|---|---|
| Winding Field propio | 🟢 Disponible |
| Extracción turn-slim | 🟢 Implementada |
| Corrección de profundidad E6 | 🟡 Validación parcial |
| Límites matemáticos de distorsión | 🟢 Demostrados en las mallas estudiadas |
| Atlas E21 | 🟢 Validado en controles |
| Corrección de torsión E22 | 🟡 Parcial |
| Diagnóstico de cruces E23 | 🟢 Implementado |
| Reconstrucción conjunta E24 | 🟡 Experimental |
| Integración nativa E25 | 🟡 Validación local |
| Procesamiento por bloques | 🟡 Validación local |
| Vueltas completas con el nuevo pipeline | 🔴 Pendiente |
| Mejora demostrada en detección de tinta | 🔴 Pendiente |

También recuperamos el código experimental de E22–E25, sus resultados, parches y documentación. Los cuatro commits originales siguen sin recuperarse.

---

## 11. E26 — Lo que vamos a hacer ahora

La próxima etapa consiste en procesar las dos vueltas completas utilizando cuatro configuraciones.

| Experimento | Configuración |
|---|---|
| A | turn-slim nativo |
| B | turn-slim + E21 |
| C | E24 + turn-slim |
| D | E24 + turn-slim + E21 |

Tenemos identificados:

- **8.494 bloques candidatos.**
- 169 bandas verticales.
- 14.932 chunks únicos del campo.
- 127,33 GB comprimidos del campo, más el CT necesario.

Queremos obtener las imágenes completas del papiro, medir su calidad geométrica y comparar visualmente los resultados.

---

## Mi conclusión científica

El descubrimiento más importante de toda esta investigación es que **la calidad del aplanado depende directamente de la calidad de la reconstrucción tridimensional**.

Podemos tener un optimizador excelente y seguir produciendo letras deformadas si la superficie original atraviesa otra hoja, sigue una capa incorrecta o contiene irregularidades geométricas incompatibles con el aplanado.

Ahora tenemos herramientas para atacar cada problema por separado y medir sus efectos.

La gran pregunta pendiente es si todas estas mejoras geométricas se traducen en **más letras visibles, mejor definición de los trazos y mayor legibilidad del texto**.

Ese debería ser nuestro criterio final de éxito después de E26.