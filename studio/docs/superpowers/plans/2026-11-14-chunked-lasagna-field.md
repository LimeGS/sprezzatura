# Local Lasagna Snapshot and Chunked Field Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for native execution, or superpowers:subagent-driven-development if the user chooses delegation. Implement task-by-task; steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Completar el field volumétrico de región completa mediante datos locales sellados, calibración exacta por chunks y preparación reutilizable, promoviendo sólo aceleraciones medidas con la precisión acordada.

**Architecture:** Una época de validación por ejecución y un snapshot local con inventario explícito eliminan consultas repetidas al origen. La calibración reduce celdas constantes de Lasagna sin expandir voxels nativos; mapas y pares se producen en lotes sobre los readers/stores existentes. El solver mantiene su formulación y se ajustan sus capacidades de caché/prefetch únicamente después del benchmark.

**Tech Stack:** Python 3.11–3.12, NumPy, SQLite, PyTorch/CUDA, readers existentes, FastAPI/React/Playwright y Studio MCP/API. Sin dependencias nuevas.

**Spec:** `docs/superpowers/specs/2026-11-14-chunked-lasagna-field-design.md`.

## Global Constraints

- Preservar ROI `[4249,8498,0,9363,0,9363]`, CT, AFV, predicciones, los 64 crops, geometría, receipts y checkpoints. Snapshot derivado con identidad propia; conservar originales.
- Espaciado solicitado `172.8 µm`, grilla `[214,470,470]`; centro comparado contra `0.5 * min(effective_spacing_xyz)`.
- `float64`, `rtol=1e-6`, `maxiter=2000`, `sweeps=4`, `field_chunk=64`, halo `2`, no convergencia `fail`, `until=field`; mismo orden de bloques y valores exteriores actuales.
- Soporte exactamente igual, mismo modo, eje firmado ≤1° cuando se consume, centro ≤0.5 celda, densidad relativa ≤1%, field relativo L2 gauge-aligned ≤1%; informar máximo absoluto y exigir residuo global ≤1e-6.
- No llamar validación del field completo a una comparación regional. No confundir estabilidad, convergencia local, convergencia global y publicación.
- Frontend en inglés; dos barras por `grad_mag`, `nx`, `ny`, `cos`, acumulados persistentes y trabajo heredado separado del nuevo.
- Producción mediante Studio MCP/API con revisión/idempotencia; no reiniciar servicios con trabajo activo. Preservar `runtime.env` y trabajo CT-texture de otro responsable.
- Conservar `implementation_sha256`: output nuevo para el algoritmo nuevo, sin reescribir la identidad del run fallido ni reutilizar su acumulador sampled.
- No commits amplios del worktree sucio. Preparar diffs por tarea sobre el baseline desplegado verificado; cualquier commit posterior sólo incluye archivos propios y aprobados.

## Review Focus

- Ausencia local confundida con ausencia autoritativa, inventario incompleto o mutación después del sello: fallar cerrado sin convertir datos desconocidos en soporte vacío (T2).
- Crops superpuestos, ROI desalineada, escalas 4/2, máscara/sentinel y soporte fino de `cos`: mismas contribuciones exhaustivas, sin duplicación ni corrimiento de centro (T3).
- Crash entre acumulación y checkpoint/transacción: reanudar sin contar dos veces ni publicar etapa parcial como completa (T3/T5).
- Caché de restricciones con vecinos cambiantes o conexiones SQLite compartidas entre threads: refrescar RHS/exteriores y mantener propiedad del reader (T6).
- Reutilización/progreso con productor diferente o intento nuevo: conservar hashes y objetivo field; mostrar sólo trabajo confirmado y no fabricar avance (T4/T5/T7).

---

## Mapa de fuentes y entorno

Los nombres `CLI/` y `CORE/` siguientes son raíces de trabajo, no paquetes dentro de Studio. En T0 se crean copias aisladas del código **realmente desplegado**:

- `W=.superpowers/sdd/2026-11-14-chunked-lasagna-field`.
- `CLI=$W/cli`, package `CLI/src/winding_field`, tests `CLI/tests`.
- `CORE=$W/core`, módulos `CORE/src/{block_solver,field_solver,field_prefetch,field_store}.py` y tests correspondientes obtenidos del checkout del core.
- Baseline remoto: `/mnt/bulk/vesuvius/winding-field-studio-20261109/src/{cli,core}`.
- Candidato previo, sólo para portar diffs comprobados: `.superpowers/sdd/2026-11-13-accelerated-lasagna-calibration/cli`.
- Herramientas nuevas versionables en Studio: `tools/field_acceleration/{snapshot_local,benchmark,compare}.py` y `tests/unit/test_field_acceleration.py`.
- Evidencia nueva: `$W/evidence/`; remoto `validation/chunked-lasagna-20261114/` bajo la base de Studio.

Responsabilidades: `lasagna_snapshot.py` contiene inventario/lectura del sello; `lasagna_input.py` conserva decodificación y soporte; `chunked_calibration.py` contiene reducción/checkpoint; `bounded_coarse.py` integra calibración y mapas; `bounded_constraints.py` conserva catálogo/índice de pares; `field.py` conecta opciones existentes del core. `workflow.py` y `reuse.py` conservan orquestación/identidad. Monitoring y `LasagnaProgress.tsx` adaptan las ocho barras al algoritmo nuevo.

Verificación: comandos `python -m pytest` se ejecutan con cwd `CLI`, `CORE` o raíz Studio según los paths. `python` debe ser el entorno aislado compatible del proyecto; las pruebas Linux/CUDA usan el runtime de gpu-1 con fuentes candidatas aisladas. No instalar dependencias ni editar `runtime.env` de producción. No repetir el broad suite conocido rojo en macOS como si fuera un gate significativo.

## T0 — Baseline y medición reproducible

**Files:** crear `tools/field_acceleration/benchmark.py`, `tools/field_acceleration/compare.py`, `tests/unit/test_field_acceleration.py`; leer los scripts previos `benchmark_field.py`, `compare.py`, `subset_afv.py` sin sobrescribir evidencia. Instrumentación mínima en `CLI/src/winding_field/{io,lasagna_input,workflow}.py` sólo para métricas no disponibles en `stats()`/receipts; los contadores no alteran decisiones numéricas.

**Interfaces:** `compare_outputs(reference: Path, candidate: Path) -> dict` verifica identidades, soporte, calibración, campo y receipts; devuelve `passed`, `relative_l2`, `max_absolute`, `support_equal`, `mode_equal`, `axis_degrees`, `centre_um`, `relative_density`, `reference_residual`, `candidate_residual`. Artefactos ausentes/inválidos levantan `ValueError`; gates numéricos fallidos producen `passed=False`. `write_measurement(path: Path, record: dict) -> None` guarda un registro JSON atómico. Campos: `variant`, `source_digest`, `implementation_sha256`, `roi`, `stage`, `cache_state`, `seconds`, `peak_rss_bytes`, `peak_cuda_bytes`, `requests`, `encoded_bytes`, `decodes`, `validation_scans`, `checkpointed_units`, `reused_units`, `accuracy`. Valores no instrumentados se registran como `null`, nunca cero.

- [ ] Registrar hashes del baseline desplegado, runtime, contrato, inputs y estado Studio; crear copias aisladas CLI/core. Portar sólo diffs requeridos del candidato previo después de compararlos con producción.
- [ ] Añadir `test_gauge_shift_and_precision_gate`: para campo `x+100`, `assert result['relative_l2'] == 0`; para `x*1.02`, `assert result['relative_l2'] == pytest.approx(.02)` y `assert not result['passed']`. Añadir `test_comparison_requires_complete_converged_field`: soporte distinto implica `passed=False`, ausencia de `FIELD.json` levanta `ValueError`, norma gauge-aligned ≤1e-12 produce `relative_l2=None, passed=False`, residuo >1e-6 falla aunque exit code sea cero.
- [ ] RED: `python -m pytest tests/unit/test_field_acceleration.py -q` en Studio; confirmar que falla por interfaces aún ausentes.
- [ ] Implementar comparador/registro reutilizando los checks anteriores, con lecturas por tiles para que la comparación tampoco expanda el field completo. Separar alineación por gauge del cálculo del residuo del solver.
- [ ] Fijar equivalencia de inputs por bytes/inventario, CT y semántica del manifest (crops, escalas, encoding), no por igualdad de paths de transporte. Para benchmarks regionales, reutilizar el AFV derivado previamente verificado o generar una sola vez el superset conservador con `subset_afv.py`; mismas fibras completas y mismas coordenadas en ambas variantes, parent SHA comprobado. El run completo conserva el AFV original.
- [ ] GREEN: mismo comando. Registrar baseline frío y repetición con caché de las ROI `[4249,4309,5632,5888,4096,4352]` y `[4249,4377,5632,6016,4096,4480]`; conservar field/reference anteriores como evidencia, no mezclar tiempos de distintas versiones. Usar un runtime de validación aislado registrado/admitido en Studio, con las mismas dependencias y fuentes candidatas fijadas; nunca editar el runtime activo para alternar variantes. Los experimentos científicos de producción se crean/controlan por Studio; el helper compara artefactos y registra resultados.
- [ ] Guardar diff y recibo de T0. Seleccionar adicionalmente una ROI real de seam/hueco con búsqueda determinista del inventario (T2) y registrar coordenadas antes de comparar.

**Salida:** baseline y herramientas que impiden confundir velocidad con resultados incompletos.

## T1 — Una época de validación por ejecución

**Files:** `CLI/src/winding_field/{workflow,bounded_pipeline,lasagna_input,lasagna}.py`; `CLI/tests/{test_bounded_validation_epoch,test_bounded_imported_assets,test_resume_goal}.py`.

**Interfaces:** conservar el keyword privado `inputs_validated: bool = False` de `surface_maps(...)`/`prepare(...)`; extender `bounded_pipeline.fibres(volume, run, config, stop=None, *, inputs_validated=False)`. `workflow.run` lo establece sólo después de validación exitosa en esa invocación, o después de una etapa que verificó los inputs consumidos. No es opción CLI ni atributo persistente de confianza.

- [ ] Añadir `test_resume_validates_once_through_fibre_import`: después de resume+prepare+fibres, `assert scans_per_channel == dict.fromkeys(('grad_mag','nx','ny','cos'), 1)`. Cubrir fresh/reuse/nueva invocación y callers directos con default; estos últimos siguen validando. `test_failed_or_mutated_validation_never_produces_stage` exige error y ausencia de nuevo receipt completo tras fallo o mutación entre etapas.
- [ ] RED: `python -m pytest tests/test_bounded_validation_epoch.py tests/test_bounded_imported_assets.py tests/test_resume_goal.py -q` en CLI. La prueba actual de `surface_maps` aislada no alcanza.
- [ ] Portar el parche ya preparado y completar sus callers de fibras/reuse. Mantener metadata binding, hashes de datos consumidos, sellado al cerrar y errores originales. Inspeccionar todos los callers antes de editar.
- [ ] GREEN: mismo comando y `python -m pytest tests/test_lasagna_input.py tests/test_local_lasagna_sparse.py tests/test_stage_reuse.py -q`. Verificar el contador de scans con la nueva instrumentación.
- [ ] Guardar diff/recibo T1; mantener el candidato aislado hasta T7.

## T2 — Inventario completo y snapshot local sellado

**Files:** crear `CLI/src/winding_field/lasagna_snapshot.py`, `CLI/tests/test_lasagna_snapshot.py`, `tools/field_acceleration/snapshot_local.py`; modificar `CLI/src/winding_field/lasagna_input.py`; tests existentes `test_local_lasagna_sparse.py`, `test_lasagna_stream_security.py`. Reutilizar import/registro de recursos Studio; cambiar su inspector sólo si una prueba demuestra que rechaza el descriptor válido.

**Interfaces:** `seal_snapshot(manifest: Path, output: Path, *, stop=None) -> dict` en `lasagna_snapshot.py` retorna `status='COMPLETE'|'PAUSED'`; sólo COMPLETE publica descriptor `SNAPSHOT.json`, inventario `chunks.sqlite` y manifiesto Lasagna derivado. El helper `snapshot_local.py` es el entrypoint operativo. Manifest referencia `snapshot: {path, sha256}`; descriptor `schema='sealed-local-lasagna-v1'`, hashes de manifest original/metadatos/inventario y contenido del manifest derivado excluyendo `snapshot`, procedencia, ventana de captura y revisión remota nullable. Filas `(channel, key, state, sha256, size, evidence)` con PK `(channel,key)`. `SnapshotIndex(descriptor: Path, expected_sha: str)` valida sello y ofrece `lookup(channel: str, key: str) -> dict`; clave no inventariada es error. Extender constructor a `LocalSparseVolume(source, *, missing_source=None, snapshot=None, channel=None, **kwargs)`; exigir snapshot+channel válidos o missing_source autorizado, sin habilitar ausencia implícita en ningún caso.

- [ ] Añadir `test_sealed_snapshot_reads_offline`: `assert requests == []` y `np.testing.assert_array_equal(actual['support'], reference['support'])` junto con igualdad de arrays. Parametrizar `test_snapshot_rejects_unknown_missing_mutated_or_unsafe_input` con clave desconocida, falta de presente, aparición en ausencia sellada, cambio same-size/same-timestamp, hashes/metadatos distintos, traversal/symlink, 403/429/5xx e inventario parcial; exigir error. `test_cancelled_seal_is_not_published` exige `assert not (output/'SNAPSHOT.json').exists()`.
- [ ] RED: `python -m pytest tests/test_lasagna_snapshot.py tests/test_local_lasagna_sparse.py -q` en CLI.
- [ ] Implementar inventario SQLite ordenado sobre unión de todos los crops/escalas/canales; incluir máscara si existe. Reusar receipts de transferencia sólo si prueban completitud y autoridad. Completar claves desconocidas mediante transporte autorizado y verificación de bytes; actualizar inventario por lotes reanudables. Contradicción con hashes/ausencias retenidas bloquea el sello y genera evidencia.
- [ ] Publicar sello atómico después de `integrity_check`, inventario completo, hashes pre/post estables y cierre de journals. Si no hay revisión remota fijable, registrar una captura local nueva, no una supuesta revisión histórica inmutable. Mantener todos los documentos originales; no modificar la carpeta de datos en lugar de derivar el descriptor.
- [ ] Integrar `SnapshotIndex` en `LocalSparseVolume`: `missing` sellado devuelve el mismo sentinel de ausencia y soporte inválido; `present` exige archivo/hash; no consultar red una vez sellado. Validar integridad al abrir y bytes consumidos; un checksum del descriptor por sí solo no verifica sus chunks.
- [ ] GREEN: `python -m pytest tests/test_lasagna_snapshot.py tests/test_local_lasagna_sparse.py tests/test_lasagna_input.py tests/test_lasagna_stream_security.py -q`. Self-check del helper de sellado con fixture mínima. Importar la revisión derivada mediante Studio y registrar diferencias limitadas a transporte/snapshot/procedencia.
- [ ] Medir coste único de sellado y verificar en reproducción local offline `requests == 0` para todos los chunks usados. Guardar diff y receipts T2, incluyendo cobertura 64 crops y hashes parent/child.

**Gate:** sin inventario completo y ausencias justificadas no se habilita confianza offline. La operación puede necesitar red durante el sellado, nunca inventa ausencias para terminar rápido.

## T3 — Calibración exhaustiva exacta por chunks

**Files:** crear `CLI/src/winding_field/chunked_calibration.py`, `CLI/tests/test_chunked_calibration.py`; modificar `CLI/src/winding_field/{lasagna_input,bounded_coarse,bounded_pipeline}.py`; usar sin cambiar su fórmula `field.finish_calibration`.

**Interfaces:** `LasagnaInput.calibration_batches(geometry: dict, *, start: int = 0, stop=None)` itera lotes deterministas `{index, matrix, centre_sum_xyz, count, density_sum, counters}`; `count` cuenta voxels nativos exactos. `NativeMaps` incorpora callback opcional `calibration_batches(*, start=0, stop=None)` con geometry ya ligada, conservando callbacks actuales. `calibrate_chunked(batches, meta: dict, *, identity: dict, state=None, progress=None, stop=None) -> dict | None` recibe ese callback, lo abre con `start=state['next_batch']` (cero si no hay state), reduce y finaliza; `None` significa pausa. Estado `schema='chunked-calibration-v1'`, `algorithm='pooled-cell-moments-v1'`, identidad completa, `next_batch`, momentos float64 y contadores. Checkpoint atómico después de cada lote completo.

- [ ] Añadir `test_chunk_moments_match_native_exhaustive` parametrizado: normales planares/radiales, soporte fino/desconectado, slab omitible por sampler, crops solapados/desiguales, ROI origen impar/borde parcial, escalas grad/nx/ny=4 y cos=2, diferentes chunks por canal, máscara fina, CT float/sentinel y orientación cerca de 0.65. Assertions: `assert actual['count'] == reference['count']`; `np.testing.assert_allclose(actual[name], reference[name], rtol=1e-12, atol=1e-10)` para matrix/centre_sum_xyz/density_sum en fixtures pequeñas; soporte exacto y mismas decisiones finales de orientación. No cambiar umbrales para pasar casos degenerados.
- [ ] Tests de stop/resume y crash antes/después de commit: resultado igual a ejecución continua, sin duplicar count; rechazar checkpoint sampled, diferente snapshot/ROI/escala/orden/algoritmo. Test de trabajo acotado: nunca materializar la grilla nativa completa y decodificar cada chunk una vez por lote propietario; reutilizaciones contabilizadas.
- [ ] RED: `python -m pytest tests/test_chunked_calibration.py tests/test_bounded_coarse.py -q`.
- [ ] Implementar partición por discontinuidades: unir límites de valores de grad/nx/ny y límites de soporte de crops/máscaras/ausencias de todos los canales. Para celdas constantes, `count=N`, suma de posiciones mediante series enteras convertidas a coordenadas físicas, `matrix += N*n*n.T`, `density_sum += N*density`. Decodificar con `decode_observations` para preservar normalización/densidad float32 original y acumular en float64. No multiplicar siempre por 64: bordes/soporte parcial cambian N.
- [ ] Resolver soporte fino y CT sentinel por subbloques acotados cuando no sea constante. `cos` sólo puede evitar decodificación de valores para momentos si se sigue probando exactamente su cobertura/presencia. Mantener resultado `physical_acceptance=false`; registrar método exacto separado del estado de comparación con referencia.
- [ ] Integrar fast path en modo `exhaustive`; incluir algoritmo en `coarse/IDENTITY.json`. Antes de crear el run completo, preflight confirma que usará este camino, evitando caer silenciosamente en el recorrido nativo de varios días. Mantener `sampled` experimental sin cambios de presupuesto.
- [ ] GREEN: `python -m pytest tests/test_chunked_calibration.py tests/test_bounded_coarse.py tests/test_fast_imported_maps.py tests/test_sampled_calibration.py tests/test_lasagna_input.py -q`. Comparar ambas ROI reales T0 y la ROI de seam; registrar momentos, calidad, tiempo frío/caché, chunks/bytes y RSS.
- [ ] Guardar diff/recibo T3. Si falla equivalencia o no acelera, bloquear promoción y perfilar; no aflojar centro ni densidad ni aprobar por acuerdo de dos muestras.

## T4 — Mapas con localidad y progreso compatible

**Files:** `CLI/src/winding_field/{io,lasagna_input,bounded_coarse}.py`; `CLI/tests/{test_fast_imported_maps,test_io,test_bounded_coarse}.py`; Studio `services/api/studio_api/services/monitoring.py`, `apps/web/src/components/LasagnaProgress.tsx`, `apps/web/src/components/RunMonitor.tsx`; `tests/integration/test_monitoring.py`, `apps/web/e2e/run-detail-style.spec.ts`.

**Interfaces:** conservar `sample_oriented(...)` y `Volume.sample(indices_zyx)`. Reusar `decoded_chunk(key)` con caché acotada habilitada para esta ruta; `Volume.sample` debe aprovechar esa API sin perder validación ni cambiar otros readers. Checkpoint agrega `channel_work[channel]={completed,total}` y `active_batch={id,channel_work}`: una unidad es la tarea `(batch,channel,chunk_key)` procesada (incluye ausencia demostrada/cache hit, no equivale a lectura física). El acumulado incluye calibración+coarse, conserva lo confirmado al reanudar y omite total hasta conocer el plan de tareas completo. Monitoring aplana a `lasagna_{channel}_{stage|batch}_{completed|total}` dentro de `counters: Record<string, number>`; no agrega objetos a esa interfaz ni necesita cambiar el contrato CLI. `phase` distingue `validation`, `calibration`, `coarse` y `publication`.

- [ ] Tests: queries repetidas en el mismo chunk no descomprimen de nuevo con caché habilitada; cambio de bytes incluso con timestamps restaurados falla; presupuesto cero conserva comportamiento; tiles soportados/target/weights/phase coinciden con referencia, incluidos corners de peso cero y normales que cambian signo alrededor del centro.
- [ ] RED: `python -m pytest tests/test_fast_imported_maps.py tests/test_io.py tests/test_bounded_coarse.py -q` en CLI.
- [ ] Agrupar corners por chunks/lotes adyacentes con memoria acotada y conservar publicación/checkpoint por tile. Reusar decodificador/caché existentes; mantener orient-before-interpolate y todos los corners contribuyentes. El beneficio esperado es evitar re-decodes, no omitir la comprobación de integridad.
- [ ] Añadir tests de monitoring/browser para `pooled-cell-moments-v1`: ocho barras, etiquetas inglesas, acumulados persistentes al cambiar lote y al reanudar, validación sin muestras inventadas, marcador heredado y fin de calibración sin afirmar field publicado. Algoritmo sampled antiguo sigue siendo legible.
- [ ] Integrar counters nuevos en `preparation_cycles`/UI con ramas por método; no interpretar el nuevo `next_batch` como `axis_budget/repeat/next_z`. ETA sólo de trabajo homogéneo medido. Mantener acceso read-only a receipts.
- [ ] GREEN CLI con el comando anterior; Studio `python -m pytest tests/integration/test_monitoring.py -q`; cwd `apps/web`: `npm run build` y `npm run test:e2e -- e2e/run-detail-style.spec.ts`.
- [ ] Medir generación de mapas con la **misma calibración** de T3, para aislar esta mejora. Guardar diff/recibo T4.

## T5 — Restricciones por lotes y reutilización de etapas

**Files:** `CLI/src/winding_field/bounded_constraints.py`; tocar `reuse.py` sólo si falla compatibilidad del nuevo snapshot; `CLI/tests/{test_bounded_constraints,test_stage_reuse,test_bounded_imported_assets}.py`; Studio `tests/integration/test_prepared_asset_import.py`, `tests/contract/test_resume_goal.py`.

**Interfaces:** conservar `build(root, source, source_sha, grid, *, weight, quota_bytes, reserve_bytes=0, stop=None)` y `PairCatalog.__call__(lo, hi, read_nodes)`. Catálogo mantiene pares float64, mismo orden por curva/segmento, IDs deterministas e índice RTree. `reuse_stages(...)` y `PREPARED_ASSET.json` siguen siendo las interfaces de reutilización.

- [ ] Tests de catálogo secuencial frente a lote: mismos IDs/endpoints/pesos y filas RTree lógicas (no exigir igualdad binaria del SQLite); misma restricción y RHS para bloques cruzados; curva larga y cuota pequeña; crash revierte curva incompleta; resume no duplica pares. Donante incompleto/mutado se rechaza; donante completo se reutiliza con cero llamadas a productores y conserva SHA de productor distinto del consumidor.
- [ ] RED: `python -m pytest tests/test_bounded_constraints.py tests/test_stage_reuse.py tests/test_bounded_imported_assets.py -q`.
- [ ] Vectorizar endpoints/cajas, asignar IDs deterministas y hacer `executemany` por sublotes acotados dentro de la transacción de cada curva. Mantener `synchronous=FULL`, reservas/cuotas, marca `done` atómica y error handling; no requerir C++ ni commit de todo el dataset en una sola transacción.
- [ ] Confirmar inclusión de documentos/sello snapshot en inventario de etapas y preservación de referencia de fuente externa verificada. Reutilizar sólo prepare+fibres completos por mecanismo existente; el run fallido actual no cumple. Mantener reanudación de mapas/pares con sus propios cursores compatibles; no introducir un registro genérico de etapas.
- [ ] GREEN con mismo comando CLI; Studio `python -m pytest tests/integration/test_prepared_asset_import.py tests/contract/test_resume_goal.py -q`. Medir build de pares y retry/reuse por separado de field; comprobar cantidad real en `pairs.sqlite`, no el contador legacy `fibre_constraint_rows`.
- [ ] Guardar diff/recibo T5. Sólo considerar nativo/paralelo adicional en T8 si esta etapa domina después del batching.

## T6 — Benchmark de caché y prefetch del solver

**Files:** `tools/field_acceleration/benchmark.py`; `CLI/src/winding_field/{field,bounded_constraints}.py`; crear `CLI/tests/test_field_acceleration_options.py`; `CORE/tests/test_block_solver.py` y tests existentes de `field_prefetch`/`PreparedField` del baseline. Cambios en `CORE/src` sólo si un test demuestra un defecto o una conexión faltante, no reimplementar el solver.

**Interfaces:** `PairCatalog.prepared_key(lo, hi) -> str | None` vincula SHA catálogo, grilla, peso, algoritmo de restricción y bloque. Sólo identifica estructura estática; `__call__` sigue leyendo exteriores vivos. `solve_blocks` ya acepta `cache_bytes`/`read_workers` para `BlockStore`, `prepared_cache_bytes`, `prefetch`, `admit`. Para CPU prefetch usar `ObservationPrefetch(loader, shape, max_bytes=64<<20, gpu=None)` (una sola respuesta pendiente). El closure `field.solve.load` no es serializable: agregar función de módulo `coarse_observations(maps_path: str, expected_sha: str, lo, hi) -> tuple` que abre/cierra su propio `Tiles`, verifica identidad y devuelve `(target,weights,support,{'maps':expected_sha})`; pasar un `functools.partial` serializable. En benchmark se inyectan opciones por wrapper aislado; no agregar flags públicos antes de elegir defaults medidos.

- [ ] Añadir `test_prepared_cache_refreshes_live_exterior`: `np.testing.assert_array_equal(first.matrix.toarray(), second.matrix.toarray())` y `assert not np.array_equal(first.targets, second.targets)` tras cambiar vecinos. `test_cache_and_prefetch_match_cold_solve` exige mismos campos/residuos dentro de tolerancias y `assert receipt['prepared_cache_stats']['hits'] > 0` en segunda pasada. Cubrir cambio de catálogo/key, presupuesto, cancelación/OOM con checkpoint válido y conexiones SQLite propias. Si no puede asegurarse propiedad del reader, workers permanece 1 hasta corregirla.
- [ ] RED: `python -m pytest tests/test_field_acceleration_options.py tests/test_bounded_constraints.py -q` en CLI y suite focused de `test_block_solver.py` en CORE.
- [ ] Conectar identidad estable y refresh de targets a capacidades existentes. Medir memoria peak y retención por separado. Mantener Jacobi, precisión, orden de bloques, tolerancia y settings científicos.
- [ ] Medir baseline (tiles de campo 64 MiB, preparados 0, worker 1), luego factores separados: tiles de campo 256/512 MiB; preparados 128/256 MiB; workers `BlockStore` 2/4; prefetch CPU de un bloque con proceso/reader propio y admisión que incluye memoria del hijo. No simular prefetch cambiando orden de solve ni ocupar segunda GPU sin asignación.
- [ ] Combinar únicamente factores que mejoraron; baseline y final tienen tres repeticiones comparables y mismo prepared asset. Registrar medianas/rango, hits/builds/denials, transferencia, tiempo total y picos. No llamar cache-cold a una ejecución que sólo limpió caché de aplicación; no vaciar cachés del sistema compartido.
- [ ] Elegir la variante con menor mediana total que pasa calidad/memoria y repetir si la dispersión impide concluir. Promover defaults internos mínimos en `field.py`; no aumentar automáticamente consumo por tener RAM libre. Si no hay mejora fiable, conservar baseline y dejar resultado medido.
- [ ] GREEN con suites anteriores y comparación pareada de field. Guardar diff/recibo T6, incluidos budgets usados y rechazo de variantes sin beneficio.

## T7 — Integración, despliegue y run completo

**Files:** manifiesto de despliegue/evidencia en `$W/evidence/`; `services/api/studio_api/services/{monitoring,runs,worker_service}.py` sólo para portar diffs necesarios sobre baseline real; no modificar rutas Resume ya corregidas salvo regresión reproducida. Tests `tests/contract/test_resume_goal.py` y suites T1–T6.

**Interfaces:** conservar contrato CLI público y receta existente; nuevo manifest/snapshot se importa como revisión explícita. Studio crea nuevo plan/run con configuración científica original, `calibration_mode=exhaustive` y objetivo `until=field`. Campos de receipt nuevos son aditivos y versionados por método.

- [ ] Verificar fuentes integradas con todas las suites focused de T1–T6 en Linux; Studio contrato/lifecycle afectados, build/UI. Registrar estado de suites conocidas rojas por separado, con reproducción baseline si intersectan archivos tocados.
- [ ] Completar comparación pareada de ambas ROI reales y seam ROI: mismos inputs, soporte y orientación, límites de precisión, residuo ≤1e-6 y `FIELD_READY`. Verificar cierre real de archivos/publicación, no sólo exit code o RUNNING.
- [ ] Crear manifiesto SHA before/after y rollback. Confirmar por Studio ausencia de trabajo activo antes de recargar cualquier servicio; aplicar sólo archivos probados sobre baseline esperado. Hash de `runtime.env` debe ser idéntico. Web se publica estáticamente; si no hay ventana para reload backend, mantener candidato sin alterar procesos activos.
- [ ] Importar snapshot, crear plan READY y run nuevo por Studio con revision/idempotency. Assert inputs/ROI/grilla/settings/goal del plan congelado antes de lanzar; comprobar fast path exacto. Conservar output/checkpoint del run fallido sin cambiar su hash ni copiar acumuladores.
- [ ] Verificar avance de checkpoints y hashes, cero requests Lasagna post-sello, scans únicos, mapas/fibras/pares completos, field final y residuo global. Verificar receipts antes de declarar éxito. Una referencia regional no se convierte en comparación full-region en el informe.
- [ ] Guardar IDs, versiones, timings por etapa y límites de evidencia. Un fallo produce estado/error/evidencia conservados; rollback sólo después de detener mediante Studio y verificar proceso terminado.

## T8 — Optimizar únicamente el cuello de botella restante

**Files:** `tools/field_acceleration/benchmark.py`, evidencia T0–T7; código adicional determinado por el perfil observado, no una reescritura presupuestada de antemano.

**Interfaces:** registro de medición T0 + perfil por etapa con tiempo CPU, espera I/O, GPU, hashes, descompresión, commits y publicación.

- [ ] Ordenar etapas por tiempo total medido, separando coste único, validación, cálculo y reutilización. Tomar perfil acotado de la mayor consumidora sin detener producción para inspeccionarla.
- [ ] Si domina descompresión: ajustar localidad/caché con el test T4. Si domina pares: evaluar worker nativo/bulk con test T5. Si domina solve: medir operaciones/transferencias del solver conservando el problema y gates T6. Si domina hashing: optimizar lote/lectura conservando pruebas de mutación; nunca deshabilitar checks para mejorar números.
- [ ] Documentar una sola hipótesis, prueba de corrección y benchmark antes/después; promover sólo si acelera total sin comprometer precisión/memoria. Si implica cambiar objetivo matemático, fuente o precisión, actualizar diseño y pedir decisión de alcance antes de implementar.

## Orden, gates y revisión del plan

Secuencia principal: **T0 → T1 → T2 → T3 → T4/T5 → T6 → T7 → T8**. T4 y T5 pueden revisarse por separado pero comparten baseline/receipts; ejecución nativa secuencial recomendada para la primera pasada.

| Gate | Condición para avanzar |
|---|---|
| Datos | Inventario completo, hashes válidos, ausencia autoritativa y reproducción offline sin HTTP |
| Calibración | Equivalencia exhaustiva de momentos/soporte, resume correcto y aceleración medida |
| Preparación | Mismos mapas/pares lógicos, checkpoints seguros y reuse completo verificado |
| Solver | Mismo problema, calidad ≤1%, residuo global ≤1e-6 y memoria admitida |
| Producción | Candidato exacto probado, rollback, configuración/objetivo congelados y Studio READY |

No prometer factor de speedup ni duración total antes de T3/T6. El sellado es coste único separado; no atribuir toda la mejora de una repetición a la calibración.

### Revisión de planificación

- [x] Inspeccionar callers, fixtures, identidad, reuse y capacidades reales del core.
- [x] Definir diseño y restricciones con valores exactos.
- [x] Dividir en tareas comprobables con archivos, interfaces y pruebas.
- [x] Autorrevisar cobertura de spec, interfaces, cinco riesgos y proporción; corregidos ámbito de cache_bytes, contrato numérico de counters, serialización del loader y hashes circulares del snapshot.
- [x] Revisar links/paths de referencias existentes; implementación futura claramente marcada. Plan listo para revisión y elección de ejecución.
