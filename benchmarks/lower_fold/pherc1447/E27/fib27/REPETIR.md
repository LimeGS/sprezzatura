# Repetir la comparación local

El ensayo es independiente de Git. Todos los resultados y datos pertenecen al directorio privado. Usa la copia de E26 R2, su entorno Python 3.12 y su ejecutable nativo para macOS. Requiere compilador C++20 local. El proceso no usa SSH ni descargas. Reservar 1,5 GB libres para las salidas y archivos temporales.

Desde esta carpeta, apuntar E26 a la recuperación local y ejecutar en una carpeta nueva. Se necesita que la caché de E26 R2 conserve todos los fragmentos del caso.

```sh
set -e
export E26=/Users/user/Documents/ChatGPT/PHerc1447-90-91/E26
export PATH="$E26/.venv/bin:/opt/homebrew/bin:$PATH"
export R="$E26/ensayos/R2" SPZ_CLI="$E26/bin/sprezzatura"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
output=$(mktemp -d "${TMPDIR:-/private/tmp}/e27-fibres.XXXXXXXX")
cp ./*.py "$output/"
cd "$output"
export MPLCONFIGDIR="$output/mpl"
python prepare.py
python run.py
python run.py --replica
python compare.py
python verify_ct.py
python support.py
python figure.py
python -m unittest -v test_fibre
python check_inputs.py
printf '%s\n' "$output"
```

- `prepare.py` lee el archivo de detecciones guardado, verifica los insumos y reconstruye la trayectoria 3D y los volúmenes temporales. La inferencia de la red se documentó en E26 R2.
- `run.py` registra salida nativa y recursos para cada ejecución. Con `--replica` escribe en otra carpeta y exige igualdad por SHA-256 de OBJ, XYZ, normales, máscara e informe nativo dentro de la misma repetición. Entre ubicaciones cambian las rutas absolutas de los JSON de configuración y en consecuencia la huella de estos y de los informes. Comparar geometría por hash de OBJ.
- `compare.py` verifica intervenciones y hashes, analiza coordenadas XYZ y UV y comprueba que los centroides del tramo reservado quedan fuera del radio de observación. `support.py` compila y usa los detectores de intersección y perfiles de E26 R2 en una carpeta temporal. `figure.py` genera el gráfico de la traza y su continuación.
- `check_inputs.py` reconstruye las entradas desde cero en un directorio temporal. Contrasta las huellas de la trayectoria, volúmenes e informe de procedencia y las configuraciones tras normalizar sus rutas.
- Para ver los resultados ya medidos alcanza con los JSON, la figura y el informe. La entrega compacta omite `inputs`, los mosaicos TIFXYZ y los directorios `replica/*/sheet`. Se regeneran ejecutando el procedimiento completo. Las rutas de la ejecución inicial se preservan como registro histórico.
