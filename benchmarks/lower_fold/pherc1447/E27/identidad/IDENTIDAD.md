# PHerc1447 · E27 · Identidad de las vueltas en el pliegue D

**La discordancia de las 1.047 anclas ya estaba presente antes de coser los bloques.** Esas posiciones de E23 −90 quedaron cerca únicamente de la vuelta −91 del control A. El campo original las sitúa a todas en el entorno del nivel −91. En 974 de ellas, la propia malla −91 de E23 ya pasaba a dos vóxeles o menos. Esto respalda la hipótesis de que E23 mezcló capas en el pliegue. La identidad anatómica de las dos hojas sigue abierta.

Comparación de las etiquetas de E23, del campo continuo y de los contornos sobre el mismo corte de CT (`identidad.png`)

[Diseño](PROTOCOLO.md) · Anclas y distancias por punto (`anchors.npz`) · Tablas (`audit.json`) · Cruces de E23 (`witness.json`) · Aristas con cambio de nivel (`bridge.json`) · Anclas históricas pendientes (`legacy.json`) · Verificaciones (`controles.log`)

## Localización y evidencia

Se seleccionaron vértices de E23 con CT ≥ 80 y coordenadas XYZ globales en vóxeles, dentro de 2.891 < X < 3.019, 5.106 < Y < 5.186 y 21.634 < Z < 21.679. El límite bajo en Z reproduce el recorte histórico. El CT de las 15.163 posiciones se reprodujo exactamente por interpolación trilineal. Se midieron distancias euclidianas al triángulo más próximo, incluidos sus bordes. El radio de dos vóxeles equivale a 17,28 µm. El denominador es una población de vértices correlacionados. Los conteos no miden área.

| Anclas de E23 | Ensamblado | Solo −90 | Solo −91 | Ambas | Ninguna |
|---|---|---:|---:|---:|---:|
| −90 · 12.065 | A | 9.297 | 1.047 | 0 | 1.721 |
| −90 · 12.065 | C | 9.257 | 886 | 0 | 1.922 |
| −91 · 3.098 | A | 0 | 2.888 | 0 | 210 |
| −91 · 3.098 | C | 0 | 2.881 | 0 | 217 |

El resultado es el mismo punto por punto al sustituir el ensamblado de ocho bloques por los OBJ de (169,9,5) de R2, antes de las costuras, para A y C. La equivalencia se refiere a la clasificación a dos vóxeles. Las distancias continuas pueden variar. Se usó la versión ensamblada previa a la reparación auxiliar.

- El 8,68 % de las anclas de E23 −90 cae solo cerca de A −91. Las 1.047 discordancias ocupan X de 2.925,85 a 2.993,78, Y de 5.131,37 a 5.161,03 y Z de 21.634,01 a 21.650,20. Dos componentes conectados por las aristas de E23 reúnen 626 y 350 puntos, el 93,22 % del grupo.
- Hay 19 puntos a cuatro vóxeles o menos de las aristas emparejadas del ensamblado A y 72 cerca de los límites del recorte con el mismo margen. Al exigir distancia mayor de cuatro vóxeles tanto a las costuras como a los límites, persisten 975.
- La mediana de distancia a A −90 es 8,81 vóxeles y a A −91 es 0,97. La distancia mínima a A −90 es 5,56. Al reducir el radio de dos a un vóxel, 534 de las 1.047 permanecen solo cerca de A −91. A tres vóxeles permanecen las 1.047.
- El detector estricto recuperó los 868 pares de caras que se atraviesan entre las mallas E23 de D. Para 712 pares, el testigo guardado cae dentro de este recorte. De las 1.047 anclas, 442 pertenecen a una de esas caras y 912 están a cuatro vóxeles o menos de algún testigo. De las 9.297 cercanas solo a la vuelta esperada, ninguna lo está. El testigo es un punto por par de caras, no toda la línea de intersección. Se comprobó su pertenencia a ambos triángulos con coordenadas baricéntricas. Los pares no son eventos independientes.

El plano Z = 21.641 de la figura concentra el mayor número de discordancias al redondear Z. Se eligió tras localizar el problema. Las curvas amarillas y celestes son las secciones triangulares de las dos mallas a la misma altura. En E23 se ven pliegues y cruces locales donde las secciones de A quedan separadas.

## Contraste con el campo y las mallas parciales

Se evaluó W / 1,016 + θ, con θ en vueltas en 0,1), eje del piloto, h = −1 y fase cero, a partir del campo original sin corrección E24. El campo tiene paso 17,28 µm y el CT, 8,64 µm. En las 1.047 posiciones el nivel continuo va de −91,228 a −90,753, con mediana −91,017. El ángulo en toda la selección está entre 0,366 y 0,385 vueltas, lejos del salto de fase. Todas las 9.297 anclas de E23 −90 próximas solo a A −90 tienen −90 como nivel entero más cercano.

La comparación siguiente fija las mismas 1.047 posiciones. Cambian únicamente las mallas de destino.

| Superficies de destino | Solo −90 | Solo −91 | Ambas | Ninguna |
|---|---:|---:|---:|---:|
| E23 | 73 | 0 | 974 | 0 |
| raw | 0 | 941 | 0 | 106 |
| smooth | 0 | 1.022 | 0 | 25 |
| joint | 0 | 1.007 | 0 | 40 |
| A | 0 | 1.047 | 0 | 0 |
| C | 0 | 833 | 0 | 214 |

Hay 923 puntos del grupo próximos solo a −91 en las tres superficies parciales raw, smooth y joint. De ellos, 891 también pertenecen a la zona de proximidad simultánea de E23. Las reconstrucciones dependen del mismo campo. El acuerdo verifica coherencia interna y no permite elegir la etiqueta anatómica por mayoría.

La reducción de 1.047 a 886 casos al pasar de A a C no acredita una corrección de identidad. De las 1.047 discrepancias originales, 833 permanecen solo cerca de C −91 y 214 pasan a quedar fuera de ambas. Ninguna pasa a C −90. Los otros 53 casos de C −91 provienen del grupo que en A quedaba lejos de ambas.

## Control exploratorio de las conexiones de E23

Tras observar la concentración se examinaron las aristas de E23 −90 cuyos dos extremos cumplen el filtro de brillo y recorte. En [102 aristas (`bridge.npz`), un extremo está próximo solo a A −90 y el otro solo a A −91. Los dos vértices son vecinos en la grilla histórica de filas y columnas. Las longitudes 3D van de 6,26 a 16,61 vóxeles, con mediana 7,24. Entre las 2.600 aristas internas del grupo discordante, la mediana es 1,63 y el máximo 2,58. Solo cinco de las 102 conexiones dan intensidad inferior a 80 en alguna de las 63 muestras interiores equiespaciadas sobre cada arista. Un filtro de brillo puede conservar conexiones dudosas. Los datos no permiten demostrar por sí solos en qué etapa de E23 se originaron.

## Qué sigue sin explicación

Las 1.721 anclas de E23 −90 alejadas de ambas vueltas de A son un problema distinto. El nivel entero más cercano del campo es −91 para 1.043, −90 para 384 y −89 para 294. En C quedan lejos de ambas 1.645 de las 1.721. El archivo histórico de 2.217 anclas pendientes contiene 1.171 de estas posiciones con XYZ y etiqueta de vuelta exactamente iguales. En las 1.399 coincidencias históricas de toda la selección, el nivel original se reprodujo con diferencia máxima de 1,43 × 10⁻¹⁴ vueltas.

Conviene revisar en CT la continuidad tridimensional a través de las dos zonas de discrepancia y, por separado, las 384 anclas alejadas cuyo nivel estimado sigue siendo −90. El piloto no establece cuántas corresponden a pérdida real, a material desplazado o a una referencia defectuosa. No se cambiaron las etiquetas de E23 ni el campo.

## Reproducción local

Desde esta carpeta, con el Python 3.12 y el compilador C++20 de la sesión, definir R con la ruta absoluta de E26/ensayos/R2 y E27 con la del paquete E27. Se necesitan las mallas, la caché y los recibos privados de ambos ensayos.

```sh
export PYTHONPATH="$E27:$R/code"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export ID_OUT="$(mktemp -d)"
export MPLCONFIGDIR="$ID_OUT/mpl"
python extract.py && python audit.py && python witness.py && python legacy.py && python bridge.py && python figure.py
python -m pytest -q -p no:cacheprovider test_identity.py
```

Los arreglos de `anchors.npz` comparten su primer índice. origin indica 90 o 91 en valor absoluto. index, row y col corresponden a E23. Las columnas de distancias siguen el orden −90 y −91. A_before y C_before usan las mallas de bloque. En audit.json, at1, at2 y at3 se ordenan por vuelta propia, vuelta contraria, ambas y ninguna. `witness.npz` conserva el par de caras y su testigo en XYZ. Los índices de aristas y caras empiezan en cero. En bridge.json el código 0 indica vuelta propia, 1 la contraria y 3 ninguna. La réplica reprodujo los ocho archivos de resultados byte por byte. Pasaron seis pruebas, Ruff y la comprobación de formato.
