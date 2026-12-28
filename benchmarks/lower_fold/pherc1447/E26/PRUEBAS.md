# Validación local de la recuperación

## Alcance de las verificaciones

El identificador de referencia es 8fec944. La primera copia de ensayo se creó sobre 7edeb12 con el delta consolidado antes del commit. Los registros que indican 7edeb12 y dirty corresponden a esa copia. Para Linux se extrajo el árbol 8fec944 sin los cambios pendientes. Las correcciones de portabilidad de las copias de macOS se documentan en [mac.patch](logs/mac.patch) y [extra-mac.patch](logs/extra-mac.patch). No se aplicaron al repositorio recuperado. Los registros de [logs](logs/) conservan los fallos de diagnóstico y las repeticiones.

| Comprobación | Resultado y evidencia |
|---|---|
| Sumas del archivo | 1.878 / 1.878 verificadas con shasum -a 256 -c SHA256SUMS. Árboles, delta y pendientes coincidentes. |
| Python 3.12.16 | Entorno local aislado .venv, [versiones instaladas](mac.lock), pip check sin incompatibilidades. Dependencias científicas, numcodecs, google-crc32c, HTTP, compilación y Ruff. |
| Pruebas científicas | turn_slim 87, lower_fold 35, connectivity 20, extra 4, trace 4 y reconstruction 10. Las 160 pasaron en la réplica de ensayo. |
| native_pair | sh checks.sh, pruebas de atlas, transporte, presupuesto y barrido. test_runner.py --cli con campo y CT sintéticos, corrupción CRC32C, tiles y reanudación. Pasaron. |
| Archivo H/V | 16 de 18 pasaron en la copia con crops.json. Dos fallaron por falta del comando histórico correct-mesh. El caso negativo que espera rechazo no demuestra que el comando esté implementado. Los resultados históricos E6 no sustituyen esa reproducción. |
| macOS arm64 | Clang y libc++ necesitan incluir unistd.h para mkdtemp y referencias const para iteradores de rutas. Primera corrida CTest 97/103. Con Python 3.12, GNU sed, TMPDIR físico y flock quedaron 3 fallos de 103 en la réplica, chunk_ledger, surface_charts y sdk-python por SIGPIPE. |
| Linux arm64, fuente exacta | CMake Release con WF_CT=ON y BUILD_TESTING=ON. La imagen local spz-papyrus-optics:check-76cfe01 carecía de LAPACK. Fallaron 7 de 105. Instalé liblapack3 en un contenedor descartable y repetí la suite. Pasaron 105 de 105 (`logs/linuxfinal.log`). No se usó GPU. |
| SDK, Studio y documentación | En una copia limpia del commit, Linux pasó make docs-audit-test, 37 pruebas standalone de Studio y 48 del SDK. Registro (`logs/linuxdocs.log`). |
| make check-fast y make verify-pilot | Ambos se ejecutaron y quedaron rojos en macOS. La secuencia se detuvo al exigir insumos de distribución limpios en la réplica con arreglos de portabilidad. Se siguió por separado con el mapa de comandos. cpu-package e image pasaron sobre copia limpia con GNU find. El control paths rechaza Python versionado fuera del SDK y Studio. Había 52 archivos .py en benchmarks en la base y 153 en 8fec944. No se modificó la regla ni se ocultó la regresión. |
| Componentes del piloto | Pasaron la prueba nativa preparada, los oráculos racional y Schwarz, certificado con Lean 4.19, integridad de fuentes, unidades de distribución, rutas nativas, perfiles, notebooks, entorno y lanzador GPU simulados, matriz, calificación simulada, historial, replay y OpenCode. ci-runner necesitó Bash moderno en el doble de prueba. Su caso de cargador Linux x86-64 no se validó en arm64. |
| make test-packages OUT=… | Pasó tras instalar GNU tar. Las distribuciones se hicieron en la copia de pruebas. |
| make test-profiles OUT=… | Pasó con 56 pruebas en la réplica de macOS al usar TMPDIR físico y /usr/bin/true en lugar de la ruta Linux. |
| make qualify PLAN=1 | Plan inspeccionado, estado NOT_RUN, sin calificación de entrega. No se ejecutaron GPU, multi-GPU, campaña completa de contenedores, navegador ni despliegue. |
| E26 | Seis pruebas (`logs/test-final.log`) de selector completo, reanudación, métricas, atlas, rayos y extracción sintética AB/CD. Ruff, sintaxis Bash y verificación de la copia descomprimida. Los JSON distinguen el control inicial de los análisis ampliados. |

## Reproducción

Las herramientas Homebrew utilizadas incluyen OpenSSL 3, pkgconf, Boost, nlohmann-json, libomp, coreutils, Bash, GNU tar, sed, findutils, flock y elan-init. El toolchain de Lean se instaló en el área temporal de pruebas. Las compilaciones locales emplearon el SDK de Command Line Tools y un adaptador para los argumentos OpenMP de Apple Clang. La copia de referencia de Linux usó Ubuntu arm64 con liblapack3, CMake y Ninja. La imagen CUDA de Vast requiere su propia validación.

```sh
cmake -G Ninja -B /tmp/out -DWF_CT=ON -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build /tmp/out -j9
ctest --test-dir /tmp/out -j4 --output-on-failure
```

Para repetir solo las pruebas de E26, desde esta carpeta en la Mac, usar las bibliotecas locales compiladas. El archivo de transferencia excluye las bibliotecas macOS y las recompila en Linux.

```sh
source .venv/bin/activate
export SPZ_CLI="$PWD/bin/sprezzatura" PYTHONDONTWRITEBYTECODE=1
cd code
python -m unittest -v test_campaign
python campaign.py plan "$(mktemp -d)"
```

El paquete privado para Vast lleva fuentes y ejecutables de Linux del kit, 344 índices auxiliares, el eje, el índice de campo y referencias locales de malla. No lleva la conversación, credenciales, caché del CT ni resultados de la Mac. Para regenerarlo en una carpeta nueva con una copia de code, ejecutar python package.py. El archivo se crea en modo exclusivo.
