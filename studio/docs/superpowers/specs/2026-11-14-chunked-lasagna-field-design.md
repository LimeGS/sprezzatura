# Lasagna local snapshot and chunked field preparation

## Objetivo aprobado

Llegar al field volumétrico de la región completa lo antes posible, implementando en este orden:

1. Eliminar validación duplicada y cerrar el snapshot local.
2. Validar y medir calibración por chunks, resolviendo la inestabilidad actual.
3. Generar mapas y restricciones por lotes, reutilizando etapas terminadas.
4. Medir caché/prefetch del solver existente.
5. Optimizar después el cuello de botella que quede.

Este documento fija el diseño para el plan de implementación solicitado; no autoriza por sí mismo un despliegue durante la elaboración del plan.

## Contrato que se conserva

- ROI ZYX intercalada `[4249,8498,0,9363,0,9363]`, CT vinculado, los 64 crops originales, AFV y predicciones originales. El snapshot derivado tiene identidad propia y conserva su procedencia.
- Espaciado solicitado `172.8 µm`; grilla endpoint-preserving `[214,470,470]`. La tolerancia del centro usa el espaciado efectivo mínimo, no el solicitado.
- Solver `float64`, `rtol=1e-6`, `maxiter=2000`, `sweeps=4`, `field_chunk=64`, halo `2`, política de no convergencia `fail`, objetivo `until=field`. Mantener orden de bloques y valores exteriores actuales.
- Checkpoints float64 sin pérdida, salidas, receipts y configuración de runtime conservados. No tocar trabajo de CT-texture de otro responsable.
- Igualdad exacta del soporte; mismo modo de orientación; diferencia del eje firmado ≤1° cuando se consume; centro ≤0.5 celda efectiva; densidad relativa ≤1%; field relativo L2 alineado por gauge ≤1%, informando también error máximo y residuo global ≤1e-6.
- Una comparación pequeña sólo valida ese caso. No declarar validación del field completo sin una referencia completa; exactitud por construcción, pruebas regionales y verificación global son evidencias diferentes.
- Frontend íntegramente en inglés. Conservar dos barras por canal (`grad_mag`, `nx`, `ny`, `cos`), contadores acumulados y distinción entre validación, trabajo heredado, trabajo nuevo, convergencia y publicación.
- Runs y acciones científicas de producción mediante Studio MCP/API; respetar revisiones e idempotencia. No reiniciar servicios mientras haya cálculos activos.

## Evidencia y límites actuales

El run `fd70d956-3e1b-4fc4-b718-475070991922` agotó la calibración muestreada: 598016 muestras, desplazamiento entre centros de 211.182875 µm frente a 86.156620 µm permitido. No publicó mapas coarse, fibras preparadas ni field. Resume sin cambiar el algoritmo vuelve a agotar el mismo presupuesto.

La copia local contiene 237457 archivos y 47713754013 bytes. La recuperación verificó 72407 chunks usados presentes y conservó 20143 entradas ausentes para revalidación remota. Esos ledgers de uso no son un inventario completo de la fuente. Las URLs HF actuales son mutables.

Hay un parche local de validación duplicada, todavía no instalado, en `workflow.py`/`bounded_pipeline.py`. También existe otra apertura de Lasagna en `bounded_pipeline.fibres`; debe entrar en el análisis de la época de validación. La implementación completa entra en `implementation_sha256`, por lo que se usará un output nuevo sin falsificar el hash anterior.

Hardware observado: 8 CPUs lógicas, aproximadamente 23.4 GiB RAM y dos GTX 1660 de 6 GiB. El run asigna GPU `GPU-838d3361-1ab1-68b0-7043-6fb0ef3afb7b`; la segunda GPU no se incorpora sin admisión de Studio. Los tiempos publicados por Villa con 32 workers/32 GiB GPU no constituyen una estimación de este trabajo.

## Diseño elegido

### Snapshot local verificable

Inventario finito por canal, con estado explícito `present`/`missing`, hashes, metadatos y procedencia. Enumerar la unión de chunks necesarios para todos los crops declarados a sus escalas; no solamente los chunks visitados por el muestreo fallido. Las ausencias requieren evidencia autoritativa, nunca inferencia por falta de archivo.

Primero comprobar si los receipts de transferencia contienen un inventario completo y una generación fijada. Si no la contienen, completar una captura local nueva y verificable: revalidar ausencias con el transporte autorizado, verificar cada objeto presente y rechazar discrepancias con cualquier evidencia retenida del input original. Registrar ventana de captura y `origin_revision=null` si el proveedor no permite fijar una revisión; nunca anunciar que una URL mutable quedó congelada retroactivamente. La autoridad offline será el nuevo contenido sellado, no futuras respuestas del origen. Una contradicción o una clave sin clasificar impide el sello.

Publicación atómica de un descriptor cuyo hash vincula inventario, metadatos y contenido semántico del manifiesto derivado excluyendo su propio campo `snapshot` (evitar hashes circulares). Studio vincula además el hash del manifiesto final completo. El reader verifica hashes al consumir datos, detecta archivos nuevos en claves selladas como ausentes y falla si falta un chunk sellado como presente. Un archivo local corrupto no se repara silenciosamente desde la red. Sin snapshot, se conserva la política actual.

### Calibración exacta por reducción de celdas

Reemplazar en esta ruta el muestreo Cartesianamente correlacionado por momentos exhaustivos calculados sobre celdas constantes de Lasagna. Para cada región donde normales, densidad y soporte son constantes: sumar número de voxels, suma analítica de sus coordenadas, producto exterior de la normal y densidad ponderada. No expandir el volumen nativo.

Las particiones deben respetar todas las discontinuidades de valor/soporte: resoluciones por canal, crops, límites ROI, máscaras opcionales y chunks ausentes de `cos`. Los crops superpuestos se cuentan una sola vez. `cos` no aporta valores a los momentos, pero su cobertura/presencia sí condiciona soporte. CT flotante o con sentinel mantiene la validación voxel a voxel en bloques acotados; no se aplica una elisión incorrecta.

Mantener `calibration_mode=exhaustive` como default y habilitar el fast path sólo cuando la capacidad exacta está disponible. `sampled` continúa siendo experimental; no ampliar su presupuesto ni aflojar sus umbrales como solución. Un resultado exacto no recibe automáticamente el atributo de validación física/referencia completa.

### Preparación y reutilización

Reutilizar `Volume.decoded_chunk`, `Tiles`, `PairCatalog`, `reuse_stages` y los sellos existentes. Agregar agrupación/localidad a sus callers, no otra infraestructura de almacenamiento. Mantener orientación antes de interpolación y soporte de todos los corners contribuyentes. Procesar pares de fibras en arrays e inserciones por lote sin cambiar su orden ni geometría.

La primera versión reutiliza etapas completas con el mecanismo existente y checkpoints del mismo algoritmo. No migra acumuladores sampled a exactos, ni transforma el run fallido en un donante completo. No elimina receipts/checkpoints para ahorrar I/O.

### Solver y optimización posterior

Medir por separado caché de tiles del campo, lectores concurrentes del `BlockStore`, caché `PreparedField` y prefetch de observaciones. El `cache_bytes=64<<20` actual llega a `BlockStore`, no constituye una caché de observaciones. `PairCatalog.prepared_key` identifica estructura estática; targets y valores exteriores se refrescan en cada visita. Cualquier lector concurrente abre su propia conexión SQLite. Los presupuestos incluyen workspace/transitorios, no sólo caché retenida.

Promover únicamente variantes que mejoren el tiempo total con las mismas entradas y precisión. Preparación C++ adicional, otro solver, grafo como inicialización y multi-GPU quedan fuera de la primera implementación: requieren evidencia de necesidad o cambian el problema.

## Entregables y decisión de promoción

Snapshot sellado e importable; calibración exacta reanudable; mapas/pares en lotes; progreso correcto; benchmark pareado con precisión, I/O, CPU/GPU/RAM y tiempos por etapa; defaults elegidos por medición; despliegue con hashes/rollback; run nuevo de región completa mediante Studio.

Separar coste único de sellado, preparación fría, repetición con caché y reutilización de etapas. Eliminar trabajo duplicado se demuestra por contadores, no sólo por menor tiempo. Si el fast path exacto no es viable o no acelera, registrar el cuello de botella medido antes de diseñar una alternativa estadística.

## Referencias

- `docs/superpowers/plans/2026-11-13-accelerated-lasagna-calibration.md`.
- `.superpowers/sdd/2026-11-13-accelerated-lasagna-calibration/progress.md` (entradas más recientes primero; contiene también resultados históricos superados).
- Villa fijado en `2d3fb38d33a18b257230c0bd23986436c3d4722e`: `FiberConstraintChunks.cpp`, `ChannelSampler.cpp`, `fiber_wgraph_geometry.py`, `fiber_linear_irls.py`.
- Inspección de código local y del core desplegado durante esta conversación. Hindsight no estaba disponible al redactar este diseño.
