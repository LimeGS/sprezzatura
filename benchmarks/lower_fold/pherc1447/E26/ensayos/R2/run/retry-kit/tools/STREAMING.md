# Datos nativos y caché compartida

Usá Python 3.12 y un directorio de caché dedicado en Linux con bloqueo POSIX y reemplazo atómico. Los procesos que trabajan en el mismo host pueden apuntar a la misma ruta de --cache. Usá la misma versión y el mismo límite en todos los procesos. La caché de este experimento sólo sirve para orígenes inmutables. Un cambio de versión o metadatos crea un directorio diferente.

## Lectura

El lector acepta el Zarr local y direcciones HTTPS públicas. Abre conexiones persistentes y respeta HTTPS_PROXY y NO_PROXY. Verifica TLS y los códigos de respuesta. Rechaza rangos no solicitados y descargas parciales. Para los orígenes de PHerc1447 verifica los metadatos fijados. El lector valida CRC32C del índice del field, el ETag MD5 típico de un objeto simple cuando está disponible en S3, y la forma decodificada de los bloques.

- --jobs limita los hilos que emplea una lectura en cada proceso.
- SPZ_HTTP_JOBS limita las peticiones HTTPS simultáneas por proceso, con valor inicial de 16. El total de una máquina puede alcanzar la suma de los límites de sus procesos.
- SPZ_FIELD_FOOTERS puede apuntar a los índices ya descargados del mismo field fijado, con archivos Z_Y_X. Cada índice se verifica antes de usarlo. Si falta, se descarga automáticamente.
- --cache-gib limita la caché compartida de bloques .bin de ambos orígenes al finalizar cada bloque de trabajo. El directorio puede superar el objetivo durante el procesamiento y con escritores concurrentes. El límite excluye índices, archivos temporales, trabajo y resultados. Un valor de cero conserva los bloques sin aplicar limpieza.
- Los procesos coordinan los accesos mediante flock. Cada escritura publica el contenido validado junto a su SHA-256 en una sola operación de reemplazo. Una lectura dañada se vuelve a descargar. No borrar .locks durante la ejecución.

## Verificación

Ejecutá python test_stream.py, python test_budget.py y python test_runner.py --cli RUTA_CLI. El último caso usa datos sintéticos con la convención angular y el origen de PHerc1447. Para medir la red, ejecutá python perf.py desde un directorio vacío. La prueba carga 14 bloques del CT y 4 del field. La primera pasada usa conexiones HTTPS y la segunda vuelve a leer la caché.

En la máquina de prueba, los 29.360.128 bytes del CT ocuparon 5,53 s con siete hilos. Los 35.071.332 bytes comprimidos del field ocuparon 7,35 s con dos hilos y un índice ya disponible. La segunda pasada ocupó 0,031 s y 0,150 s respectivamente. La obtención de ambos metadatos se midió aparte, en 5,13 s. Estos tiempos no predicen el rendimiento en una instancia externa. La prueba no incluye la extracción ni el aplanado.
