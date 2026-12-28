# Sensibilidad del margen del plano separador

La reparación inicial respeta todos los índices y retira los cruces estrictos, pero gira una normal 45,52° y una cara crece 30,48 %. Se retiene la solución primaria y sus resultados sin cambios.

Repetir como diagnóstico a márgenes 0,01, 0,005, 0,002, 0,001 y 0,0005 vóxel. Comparar los primeros candidatos por norma que pasan los controles de la vecindad. Medir la respuesta a redondeo de coordenadas a float32 tanto en vóxeles absolutos como en micrómetros absolutos. Medir máximo ángulo y cambio de área local. El margen pequeño puede quedar por debajo de la precisión disponible para el eje Z. No elegir por ajuste al CT. Mantener los mismos criterios de orientación, costuras, topología y cruces. Si se detecta un candidato estable con menor cambio de normal, comprobarlo además sobre la malla completa y contra el CT.
