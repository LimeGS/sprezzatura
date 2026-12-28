# E26 R2 · Tablas de la repetición

8 bloques emparejados con límite común de 3.600 iteraciones. 14 pares bloque-vuelta con superficie propia. Las flechas muestran A → C. B y D heredan XYZ y las intersecciones de A y C respectivamente. Se detallan los cuatro brazos en el [CSV](merged/measurements.csv).

Con E24 aumentó el p95 del error de borde en 14 casos, la MAE en 8, el RMS de distorsión por área en 9 y el conteo de autointersecciones en 3. Los casos vecinos comparten anatomía y halo. Son comparaciones descriptivas.

| ZYX | Vuelta | RMS % | p95 borde CT (vóxeles) | Rayos válidos | Área de A a ≤2 vóxeles de C (%) | Pares dentro de la vuelta |
|---|---:|---:|---:|---:|---:|---:|
| 100, 5, 4 | −90 | 4,068 → 4,294 | 3,219 → 3,307 | 99562 | 99,478 | 0 → 0 |
| 100, 5, 4 | −91 | 3,890 → 4,061 | 3,229 → 3,398 | 106770 | 98,428 | 0 → 0 |
| 168, 8, 5 | −90 | 38,331 → 38,553 | 3,309 → 3,502 | 184205 | 99,689 | 0 → 0 |
| 168, 8, 5 | −91 | 8,111 → 7,637 | 3,290 → 3,484 | 235934 | 99,736 | 0 → 0 |
| 168, 8, 6 | −90 | 2,054 → 2,143 | 3,282 → 3,474 | 91877 | 99,824 | 0 → 0 |
| 168, 8, 6 | −91 | 2,085 → 2,221 | 3,285 → 3,430 | 67207 | 99,995 | 0 → 0 |
| 168, 9, 6 | −90 | 23,546 → 25,762 | 3,305 → 3,472 | 255828 | 99,647 | 7 → 166 |
| 168, 9, 6 | −91 | 28,637 → 25,923 | 3,280 → 3,447 | 310679 | 98,045 | 426 → 263 |
| 169, 8, 5 | −90 | 9,613 → 7,809 | 3,283 → 3,433 | 90601 | 98,615 | 0 → 0 |
| 169, 8, 5 | −91 | 10,928 → 7,372 | 3,279 → 3,434 | 73170 | 98,509 | 0 → 0 |
| 169, 9, 5 | −90 | 60,219 → 100,214 | 3,290 → 3,457 | 181305 | 86,817 | 2126 → 13516 |
| 169, 9, 5 | −91 | 45,185 → 44,195 | 3,284 → 3,526 | 130564 | 98,310 | 212 → 0 |
| 169, 9, 6 | −90 | 26,620 → 32,102 | 3,307 → 3,452 | 60181 | 98,480 | 0 → 82 |
| 169, 9, 6 | −91 | 13,275 → 13,903 | 2,894 → 2,948 | 923 | 100,000 | 0 → 0 |

## Pares de caras que cruzan la otra vuelta, por núcleo

| Núcleo | A/B | C/D |
|---|---:|---:|
| b_0100_0005_0004 | 0 | 0 |
| b_0168_0008_0005 | 0 | 0 |
| b_0168_0008_0006 | 0 | 0 |
| b_0168_0009_0006 | 231 | 5 |
| b_0169_0008_0005 | 0 | 0 |
| b_0169_0009_0005 | 0 | 804 |
| b_0169_0009_0006 | 0 | 0 |

## Fronteras originales

Los pares entre núcleos vecinos (`interfaces.csv`) se cuentan antes del prototipo de dominio común. Solo se listan parejas con superficie de igual nivel en ambos lados. La columna other_turn_pairs corresponde a la vuelta opuesta del vecino superior. No sumar con los cruces internos ni contar por duplicado B y D.

## Tiempos de CPU y memoria

Tiempo de pared de la invocación local y máximo RSS que informa /usr/bin/time -l en macOS. Los procesos corrieron en paralelo con caché caliente. El RSS indicado por el sistema para el trabajo no mide memoria simultánea total ni VRAM.

| Bloque | Tiempo (s) | RSS (MiB) |
|---|---:|---:|
| (100, 5, 4) | 145.12 | 702.3 |
| (168, 8, 5) | 307.35 | 739.9 |
| (168, 8, 6) | 104.99 | 853.2 |
| (168, 9, 5) | 1361.22 | 651.7 |
| (168, 9, 6) | 1650.23 | 1847.9 |
| (169, 8, 5) | 628.72 | 661.1 |
| (169, 8, 6) | 27.56 | 620.6 |
| (169, 9, 5) | 1161.64 | 1095.4 |
| (169, 9, 6) | 105.43 | 757.1 |
