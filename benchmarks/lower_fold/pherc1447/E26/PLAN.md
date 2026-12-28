# E26 · Plan de campaña y condiciones de avance

**Estado**. Ejecución local de control y preparación remota. No se alquiló ninguna máquina. La campaña completa requiere una nueva decisión tras examinar el piloto y una cotización vigente.

## Diseño congelado

PHerc1447, CT original del escaneo 20250521151220, 116 keV, nivel cero de 8,64 µm. WSM con fibras r14 Huber, revisión c58fda022e2522da49bc8affa3eebdbbef437ad5, paso real de 17,28 µm. El raster nativo tiene 8,64 µm por píxel. Interpolar el campo no agrega resolución física. Transformar XYZ en µm y ZYX de almacenamiento con los orígenes de los metadatos. Para el campo, Y = 4.147,2 µm, equivalente a 480 vóxeles del CT.

Usar umbilicus suavizado de 44 muestras, h = −1, fase 0 y paso 1,016. Son los parámetros inferidos que usa E25. Antes de la campaña verificar contra los respaldos la identidad real de las vueltas y sus convenciones. Mantener halo de 12 nodos, sigma de guía 1, componente mínimo de 24 caras, recto protegido, umbral 80, stride 1, offset 0. Registrar cuántas caras elimina el umbral con un control adicional de mínimo cero.

| Brazo | XYZ | Mapa | Contraste principal |
|---|---|---|---|
| A | Campo original | turn-slim | Control |
| B | Idéntica a A | Tiras E21 | B−A mide parametrización y fragmentación |
| C | Actualización escalar conjunta E24 | turn-slim | C−A mide el efecto geométrico de la actualización completa |
| D | Idéntica a C | Tiras E21 | D−C mide parametrización y D−B compara atlas |

E24 se evalúa como actualización conjunta seguida del mismo extractor. El método tetraédrico de la región D constituye otra referencia. Si aparece una mejora, aislar después el efecto del suavizado con el control smooth-only. Conservar los dos mapas y sus correspondencias XYZ por cara. Las tiras independientes no admiten una escala global entre ellas.

## Universo y piloto

El plan calculado (`offline/candidates.json`) coincide por coordenada con el selector histórico en 51.680 posiciones. 8.494 candidatas de −90 y 8.320 de −91 en 169 bandas. Hay 174 bloques que solo necesitan −90. La unión de lectura estimada es 14.932 chunks y 127,33 GB comprimidos del campo, más CT, repeticiones de caché y salidas. El tamaño de la unión no predice la memoria máxima.

1. Confirmar los dos niveles en ZYX (100,5,4). Verificar GPU real mediante stop_reason, convergencia, píxeles contrastados, aplicación de E24 y auditoría E21. El control local con CPU es independiente.
2. Comparar las ocho combinaciones de Z 168/169, Y 8/9 y X 5/6 que rodean D. Son bloques del plan nativo. La partición histórica del recorte D tiene otros límites. Para validar la equivalencia entre particiones se necesita también el cálculo monolítico del mismo dominio. Mantener salidas originales y normales del piloto.
3. Medir lectura fría y caliente por separado, tiempo por etapa, uso de disco, RAM, VRAM, tráfico y tasa efectiva de bloques completados. Muestrear bloques con una vuelta, vacíos, densos y con corte angular antes de extrapolar. Verificar reanudación tras detener un rango y revalidar los hashes.
4. Revisar diferencias con los OBJ/TIFXYZ previos donde estén disponibles. El paquete contiene referencias parciales raw, E23, smooth y joint del pliegue. Registrar cada referencia en su propio nivel. Las mallas archivadas pueden incluir saltos y errores.

## Qué se mide y qué falta certificar

- **Cobertura**. Referencia fija por nivel. Reportar área en mm² o µm², triángulos y fracción dentro de dos vóxeles en ambos sentidos. Estimar pérdida por centroide y área de cada triángulo, con 100 % si desaparece el brazo. Mantener por separado las anclas brillantes del mismo nivel. Distinguir proximidad entre mallas de cobertura anatómica.
- **Distorsión**. SVD directa XYZ→UV sobre las mismas caras, mediana, p95, p99, máximo, RMS, ponderación por área y número por encima de 1 %. Corroborar el RMS nativo con una segunda implementación. Contar cortes, longitud, cartas, inversiones y solapamientos.
- **Torsión y continuidad**. Medir diedros y orientación aparente módulo 90° en ventanas completas de 64 píxeles con coherencia mínima 0,15. Es un diagnóstico exploratorio sobre grilla. La réplica espectral de E22, la torsión física y la continuidad entre cartas requieren evaluación adicional. Revisar distancias bidireccionales en bandas de 1,5 vóxeles en fronteras, pares cruzados y autointersecciones, incluidos vecinos de cara. Faltan esquinas, contacto tangencial y empalme global certificado con IDs de caras únicos.
- **CT**. Verificar trilinealmente hasta 4.096 muestras por extracción, tope de error absoluto 0,001 sobre 255. Medir aparte el borde en planos X impares, con rayos orientados por el gradiente del campo original, subconjunto R2 de E25 y todos los motivos de exclusión. El CT comparte información con el ajuste. Mantener control de posibles fugas y evaluación externa de tinta.
- **Visualización**. Los PNG AB/CD de cada bloque reproducen CT0 con halo. Las vistas B/D muestran hasta 24 tiras largas separadas con transparencia, intensidad de vértices interpolada y paso 8,64 µm. El NPZ conserva todas las tiras. Para publicación hacen falta el remuestreo directo del CT en cada XYZ, la unión continua validada y comparativas con encuadre físico, contraste y profundidad idénticos.
- **Legibilidad**. Preseleccionar regiones antes de ver la salida, incluyendo letras y negativos. Aleatorizar etiquetas y orden, pedir evaluación ciega de trazos, separación, letras identificables y acuerdos entre lectores. No usar intensidad media como sustituto de tinta.
- **Decisión**. E24 permanece experimental. Como criterio propuesto, exigir que la cobertura y las anclas de la misma vuelta no empeoren en ninguna vuelta ni en D, sin cruces nuevos, saltos, costuras abiertas ni deterioro del p95 de borde. Exigir mejora geométrica sobre soporte común. Reportar incertidumbre con remuestreo de bandas Z emparejadas y distinguir las zonas sin evidencia suficiente. Si falla una condición, conservar A/B y analizar la región antes de considerar C/D.

## Vast y SSH

Para el piloto, Linux x86-64, CUDA devel 12.8 o 12.9, driver compatible, cuDSS, GPU RTX 4090 de 24 GB, 16 vCPU, 96–128 GB de RAM, 1 TB NVMe inicialmente, red rápida, Python 3.12 con venv, g++, tmux, rsync y flock. Usar una instancia estable con volumen persistente. Empezar con dos procesos y cuatro lectores por proceso, un hilo BLAS cada uno. No aumentar el paralelismo si sube el tiempo por bloque o falta memoria. Dimensionar el almacenamiento final después de medir bytes por bloque. La CPU y las lecturas pueden dominar incluso con GPU.

El paquete se valida con SHA-256 al subirlo y en cada inicio. Usar un alias SSH con usuario, puerto, clave local y huella de host confirmada. No enviar claves ni credenciales en el paquete. El siguiente procedimiento se reserva para después de la autorización y el alquiler. Ejecutarlo desde esta carpeta con la revisión v2. La primera versión se conserva como registro de la prueba local.

```sh
cd v2
bash ssh.sh vast-e26 upload
bash ssh.sh vast-e26 pilot
bash ssh.sh vast-e26 status
bash ssh.sh vast-e26 copy
```

La ejecución se desacopla mediante tmux. El resultado queda en /workspace/pherc1447-e26/results. Cada tarea escribe en un directorio temporal y publica al completarse. Los registros de recursos se toman cada 15 s. Para reanudar en el mismo volumen, repetir pilot con el mismo código y parámetros. Una huella que cambió bloquea la reutilización. Mantener los parciales para diagnóstico. El comando copy crea una copia nueva sin la caché. Al cambiar de host, recuperar el volumen o la copia completa y comprobar binarios, librerías y hashes. Un checkpoint local al proveedor no protege de la destrucción del disco.

El modo full requiere explícitamente E26_FULL=approved y E26_REVIEWED_SHA256 asociado a las métricas y recibos verificados. El lanzador SSH solo expone el piloto. La extracción masiva produce bloques locales y atlas. No aprobar su lanzamiento hasta validar el ensamblado y presupuestar la segunda pasada de métricas globales, renders y respaldo.

## Presupuesto de decisión

Como referencia de cálculo se usan 0,44 USD/h para una 4090 según [Vast](https://vast.ai/pricing). El mercado cambia por proveedor. Verificar precio real de GPU, almacenamiento, tráfico entrante/saliente y permanencia del volumen antes de contratar.

- Piloto de nueve bloques con los dos métodos y auditorías, reserva inicial de 1 a 3 h, 0,44 a 1,32 USD de cómputo al precio de referencia. Propuesta de control de gasto a las tres horas. Sin apagado automático del proveedor configurado.
- Campaña completa de 16.988 tareas bloque/geometría. Con dos procesos y 10, 30 o 90 segundos de media efectiva por tarea y proceso, serían 23,6 / 70,8 / 212,4 horas de instancia y 10,38 / 31,15 / 93,43 USD de cómputo. Escenarios de sensibilidad, sin medición GPU. Cada tarea puede incluir dos niveles, detección de vacío y E21.
- Agregar transferencia, almacenamiento, respaldo, preparación, validación global y repeticiones. Sustituir las hipótesis por el rendimiento de la muestra estratificada antes de autorizar el total. No multiplicar el tiempo de un único bloque denso por todos los candidatos.

## Reintentos y trazabilidad

La revisión v2 espera el resultado de todas las tareas encoladas incluso si alguna falla. Conserva issues.json, el estado de cada rango y los parciales. Si un resultado llega a max_iterations, conservarlo sin admitirlo como par final. El auxiliar retry.py replica el runner en otra carpeta, sube el límite de fibre_align de 300 a 1.200 y repite ambas geometrías del bloque sin cambiar rtol. Cada variante tiene su propia huella. La mezcla de topes queda limitada a diagnósticos y no habilita full. Para una campaña homogénea hay que fijar y validar el mismo criterio en todos los bloques. Si un caso sigue sin converger, permanece pendiente aunque el atlas local cumpla su límite.

En la Mac, el código ejecutado originalmente se conserva en code. La versión v2 permite reconstruir la comparación con collect_pilot.py cuando todos los bloques hayan generado un par válido. La herramienta complementaria identity.py se ejecuta localmente contra los NPZ privados archivados y distingue referencias del nivel correcto, solo del otro, de ambos o de ninguno. Los archivos de métricas usan unidades en sus nombres de columna. Las vistas registradas A/C exigen dos rayos válidos por celda de A y promedian los dos centroides tras el muestreo trilineal del CT completo. No son una lectura de los planos impares usados para el control de borde.
