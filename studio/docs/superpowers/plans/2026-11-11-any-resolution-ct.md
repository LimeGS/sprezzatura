# CT de cualquier resolución con inputs externos por etapa — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mostrar todas las resoluciones del catálogo CT, incluido Paris4, y exigir AFV y/o Lasagna externos únicamente para las etapas cuya inferencia no sea compatible, sin declarar compatibilidad de ejecución que no se haya verificado.

**Architecture:** Ampliar el snapshot compartido del catálogo y resolver cada selección a un volumen inequívoco en el servidor. Una política Python de observaciones, basada en el CLI realmente configurado, alimentará la consulta de requisitos de la UI y la validación de planes/runs/dispatch; reutilizar cobertura, integridad, recipes y streaming existentes. No modificar solver ni remuestrear datos.

**Tech Stack:** Python 3.11–3.12, FastAPI/Pydantic, SQLAlchemy, React/TypeScript, TanStack Query, pytest, Playwright y el CLI configurado en self-hosted Linux runner. Sin dependencias nuevas.

**Spec:** Sección [Especificación propuesta](#especificación-propuesta) de este documento, basada en la petición del usuario y pendiente de revisión antes de implementar.

## Global Constraints

- «Que permita cualquier resolucion» significa no filtrar por resolución; no significa admitir cualquier formato, metadato inválido o modelo sin calificar.
- Si falla la compatibilidad de fibras, exigir `input_revisions.fibres`; si falla Lasagna, exigir `input_revisions.lasagna_input`; si fallan ambas, exigir ambas.
- Un input externo sustituye solamente su etapa; no elimina requisitos de la otra.
- No cambiar automáticamente `prediction`, `level`, `stride`, `field_spacing_um`, solver, ROI ni método de flattening para hacer pasar una solicitud.
- CT L0 y geometría física declarada son la referencia actual de cobertura custom; no confundir resolución de CT, pitch de observaciones, scaledown de canales y spacing del campo.
- Mantener identidad CT exacta, calibración, cobertura ZYX half-open, huecos, hashes de inputs y comprobaciones de transporte/SSRF. No inferir cobertura desde extremos de fibras.
- Conservar runs/planes históricos, fuentes originales, autenticación y configuración científica; no migrar ni reescribir artefactos.
- `bounded_preparation` sigue rechazando AFV externo mientras el CLI no lo soporte. Un recorte ROI pequeño no equivale a activar ese modo.
- No entrenar modelos, descargar CT completos, lanzar runs grandes, actualizar CLI/contrato ni desplegar durante la preparación de este plan.
- La implementación y el despliegue requieren aprobación posterior. No hacer commits de los cambios preexistentes del workspace.

## Review Focus

1. Dos representaciones con el mismo `scroll + scan`: nunca seleccionar la primera silenciosamente; cubrir en tarea 2.
2. AFV externo con Lasagna todavía inferida, o viceversa: no saltar validaciones de la etapa pendiente; cubrir en tareas 1 y 3.
3. Metadata desconocida, dtype distinto o geometría anisótropa: no convertir incertidumbre en soporte ni fijar un voxel isotrópico inventado; cubrir en tareas 1 y 3.
4. Cambio de CT mientras llega una respuesta antigua: nunca recuperar Start run ni requisitos del scan previo; cubrir en tarea 4.
5. Plan READY o run en cola con identidad/runtime/input cambiado: bloquear antes de crear un intento; cubrir en tarea 3.

---

## Especificación propuesta

### Comportamiento esperado

| Inferencia de fibras | Inferencia de Lasagna | Requisito para ejecutar |
|---|---|---|
| Compatible | Compatible | Ningún custom obligatorio; los existentes siguen siendo opcionales |
| No compatible | Compatible | AFV externo verificado |
| Compatible | No compatible | Lasagna externa verificada |
| No compatible | No compatible | AFV + Lasagna externos verificados |
| Soporte desconocido | Cualquier estado | No inferir esa etapa; permitir su sustitución externa solo si lector/geometría están soportados |
| Cualquier estado | CT ilegible o geometría inválida | Bloquear aun con ambos inputs |

La disponibilidad del runtime es independiente de la resolución: una inferencia compatible puede seguir bloqueada por runtime/checkpoint ausente. Mostrar el motivo real; un input externo válido puede sustituir esa inferencia, pero no dar por disponible un runtime faltante.

Todos los volúmenes públicos publicados en formatos CT que el producto pueda identificar deben ser visibles sin filtro de resolución. Los formatos no ejecutables se identifican como no soportados; no se anuncian como listos. Inputs CT registrados mantienen su ruta existente y también reciben validación por etapa. Demo y Existing field siguen independientes del selector de CT.

### Estado comprobado al preparar el plan

> 🧠 **From Hindsight memory (External Lasagna inputs for winding-field-cli; Custom-input coverage limits for Studio ROI)** — Los inputs externos sustituyen inferencia, no la obligación de validar identidad, calibración y cobertura CT. Se contrastaron estos requisitos con el código actual; los hallazgos históricos no se toman como estado actual de fixes.

- `public_scans.json` contiene 32 entradas, seleccionadas por spacing nativo 8.64–9.6 µm y representación masked; Paris4 no figura.
- `Simple.tsx` elige recipes por modo custom y manda `scroll`, `scan`, `voxel_um`; el valor de selección es `p:<scroll>:<scan>`.
- `coverage._public_source()` y `lasagna_stream.materialize_stream()` resuelven por ese par y usan el primer match. Al ampliar representaciones, esto necesita una identidad más precisa.
- `_ct_metadata_issues()` en `studio_adapters/recipes.py` aplica restricciones de Qual dtype/shape incluso cuando hay AFV; su condición de spacing sí distingue AFV. Hay que alinear todas las restricciones con la etapa realmente ejecutada.
- `plans._input_metadata()` recoge geometría de revisiones registradas, no del CT público seleccionado. Por tanto, ampliar únicamente el selector dejaría huecos de validación del servidor.
- En el CLI de self-hosted Linux runner, `config.validate_observations()` exige uint8, isotropía y pitch efectivo `volume.spacing_xyz * stride` entre 8.64 y 9.6 µm para Qual V2 cuando no hay AFV. Lasagna importada por sí sola no elimina esa exigencia.
- En ese CLI, AFV sin `lasagna_input` todavía requiere Lasagna inferida. La comprobación observada de dtype de Lasagna solo aplica si no se importa Lasagna. No se encontró en esa función un rango de resolución equivalente para Lasagna: no copiarle el rango de Qual por analogía.
- `coverage.py` ya compara identidad CT completa para Lasagna, rechaza grupos mask/validity no soportados y exige geometría/cobertura AFV; conservar estas comprobaciones. Algunos registros de memoria describen versiones anteriores: el código actual prevalece.
- `deploy/Dockerfile.web` ya copia el JSON compartido; no rehacer ese arreglo. Vite dev, en cambio, necesita acceso explícito a ese archivo fuera de `apps/web` para pruebas reproducibles.
- Baseline de la sesión anterior: 300 tests backend pasan; 77/78 browser pasan. El fallo existente es `e2e/expert-restyle.spec.ts:62` por el header Admin «Action»; volver a comprobarlo, no ocultarlo con skip/xfail.

### No objetivos

Un catálogo dinámico consultado por cada petición, motor genérico de plugins/modelos, soporte nuevo de formatos, inferencia reentrenada, conversión automática de datos, optimización del importador AFV, calificación científica global o reparación del Admin existente.

## Ruta crítica y ejecución rápida

```text
T1: comprobar contrato real y matriz por etapa ──→ T3: enforcement servidor ─┐
                                                                          ├→ T5: integración/QA → T6: rollout
T2: catálogo + identidad exacta ────────────────→ T3                        │
                          └────────────────────→ T4: UI ───────────────────┘
```

- T1 y la preparación offline de T2 son independientes. Pueden avanzar en paralelo si se elige explícitamente trabajo con agentes; no necesitan tocar archivos compartidos.
- Tras fijar las interfaces de T1/T2, T3 y T4 pueden avanzar en paralelo con fixtures contractuales. La integración espera a ambas, no a una implementación visual completa antes del backend.
- Si implementa una sola persona/agente, orden recomendado: T1 → T2 → T3 → T4 → T5 → T6. Es la opción de menor coordinación para este repo.
- Ejecutar tests focalizados en cada ciclo RED/GREEN; una suite backend completa y una suite browser completa al integrar, no repetir suites completas por cada cambio de texto.
- Preparar snapshot, fixtures y candidato de release mientras corre QA; no publicar antes de revisar sus resultados.
- Presupuesto orientativo de trabajo, no promesa: T1 30–60 min; T2 45–90 min; T3 60–120 min; T4 45–90 min; T5 30–60 min; T6 15–30 min. Aproximadamente 4–7.5 h en serie; 3–5.5 h con dos líneas de trabajo y contratos estables. Si T1 revela falta de soporte CLI, separar y estimar ese bloqueo antes de continuar; no esconderlo en el plazo.

## Mapa de archivos e interfaces

| Archivo | Responsabilidad/cambio |
|---|---|
| `tools/update_public_scans.py` (nuevo) | Refrescar snapshot desde metadata pública una vez, de forma determinista y con metadatos de procedencia |
| `services/api/studio_api/public_scans.json` | Volúmenes de todas las resoluciones e ID exacto por representación |
| `services/api/studio_api/services/public_scans.py` (nuevo) | Único resolver Python del snapshot, resolución legacy inequívoca y URL autorizada |
| `packages/adapters/studio_adapters/observations.py` (nuevo) | Política pura de requisitos por etapa; sin HTTP, DB ni subprocess |
| `packages/adapters/studio_adapters/recipes.py` | Usar política de observaciones en vez de condiciones contradictorias |
| `services/api/studio_api/services/ct_requirements.py` (nuevo) | Obtener geometría autoritativa y combinar requisitos; respuesta sanitizada |
| `services/api/studio_api/services/coverage.py` | Reutilizar resolver, exponer metadata necesaria, conservar cobertura/identidad |
| `services/api/studio_api/services/lasagna_stream.py` | Resolver import/binding con el ID exacto, sin segundo lookup por scan |
| `services/api/studio_api/schemas.py`, `routers/execution.py` | Campo opcional de selección pública y consulta de requisitos |
| `services/api/studio_api/services/plans.py`, `runs.py`, `worker_service.py` | Normalización y validación en planificación, creación y dispatch |
| `apps/web/src/publicScans.ts`, `screens/Simple.tsx`, `screens/Resources.tsx`, `screens/Plan.tsx`, `screens/RoiPicker.tsx` | Identidad exacta, requisitos por etapa, URL de preview y mensajes de bloqueo |
| `apps/web/src/api/schema.ts`, `types.ts` | Cliente generado y tipos de respuesta, respectivamente |
| `apps/web/vite.config.ts` | Permitir únicamente el JSON compartido además del root web |
| `README.md` | Documentar alcance y distinguir resolución de inferencia/campo |

**Contratos fijados para evitar coordinación innecesaria:**

1. Cada entrada incorpora `id: str`, igual a `<scroll>/<volume>`, y `source: str` con la URL canónica publicada; conservar `scroll`, `scan`, `volume`, `voxel_um` cuando sea conocido. La URL procede del catálogo, no del navegador; no asumir que todos los orígenes tienen el mismo layout. No inventar energía/distancia ni spacing ausentes; el nombre completo sigue siendo la etiqueta.
2. `resolve_public_scan(public_scan_id: str | None, parameters: dict) -> dict` en `services/public_scans.py`. Prioriza ID exacto; si además vienen scroll/scan/source contradictorios, rechazar la petición, no mezclar representaciones. Legacy `scroll + scan` solo se admite si existe exactamente una representación. Ambigüedad produce `ApiError(422, "PUBLIC_SCAN_AMBIGUOUS", ...)`; ID desconocido, `PUBLIC_SCAN_NOT_FOUND`. Resolver fuente dentro de la allowlist existente, no aceptar URLs arbitrarias. Entradas antiguas sin `source` conservan la construcción de URL actual para compatibilidad del snapshot.
3. `public_scan_id: str | None = None` es campo Studio de `PlanCreate`, `RunCreate`, `CoverageRequest`, `CTRequirementsRequest` (nuevo) y `ImportCreate`. Nunca es flag CLI. Para imports con `stream_ct_revision_id`, rechazar selección pública simultánea. Para revisiones CT registradas, rechazar selección pública simultánea igualmente.
4. `observation_requirements(parameters: dict, ct_metadata: dict) -> dict` en `studio_adapters/observations.py`. Resultado: `required_inputs: list[str]`, `stages: {"fibres": {"mode": str, "reason": str}, "lasagna": {...}}`, `errors: list[Issue]`. Modes: `inference`, `external`, `required`, `unsupported`, `unknown`. La matriz se fija con evidencia de T1; no asumir límites del modelo no encontrados.
5. `ct_requirements(session: Session, project_id: str, parameters: dict, input_revisions: dict[str, str], *, public_scan_id: str | None = None) -> dict` en `services/ct_requirements.py`. Respuesta JSON: `ct` (ID público si existe, dtype, shape, spacing/origin/level), `required_inputs`, `stages`, `errors`. Convertir `Issue` a `as_dict()` en esta frontera. No devolver paths de revisiones ni credenciales. Usa metadata autoritativa, no overrides del navegador.
6. `POST /v1/projects/{project_id}/ct-requirements`, acceso `ViewerProject`, request con `parameters`, `input_revisions`, `public_scan_id`; respuesta anterior. Planificación y dispatch llaman al servicio compartido, no al endpoint HTTP ni a su propia implementación de la matriz.
7. Extender `build_plan(..., public_scan_id: str | None = None)` y `request_digest(..., public_scan_id: str | None = None)`. Incluir ID solo cuando no es `None`, preservando digests legacy. Congelar resolución y metadata en `plan.payload["public_scan"]`; CLI recibe `source` exacto y geometría válida, no el ID Studio. No re-resolver a otra variante al iniciar/reanudar.

## Tareas implementables

### T1 — Cerrar la matriz real de compatibilidad y su primer test

**Archivos:** crear `packages/adapters/studio_adapters/observations.py`, `tests/unit/test_observation_requirements.py`; modificar `packages/adapters/studio_adapters/recipes.py`; guardar evidencia en `.superpowers/sdd/2026-11-11-any-resolution-ct/`.

**Consume:** contrato y código del CLI configurado, inspección de `config.validate_observations`, `workflow.plan`, inferencia fibras/Lasagna y lectores externos. **Produce:** interfaz 4 y matriz demostrada, requisito previo de T3/T4.

- [ ] Registrar rutas, commit/diff y hashes del CLI, contrato y runtime sin modificarlos; confirmar también el checkout CLI que se usaría para pruebas aisladas.
- [ ] Probar directamente el validador del CLI con volúmenes sintéticos mínimos a 8.64, 9.362, 3.2 y 19.2 µm, pitch efectivo por stride, uint8/uint16/float32 y geometría anisótropa. Sin inferencia, descargas ni solver. Guardar diferencias frente al adaptador actual.
- [ ] Revisar límites documentados y comprobaciones reales de Lasagna por separado; si el dominio de un modelo no se puede justificar, reportar `unknown` para esa inferencia, no inventar soporte ni copiar 8.64–9.6.
- [ ] Escribir tests parametrizados RED de `observation_requirements`: Qual fuera de rango sin AFV exige `fibres`; Lasagna importada sola no resuelve ese requisito; AFV + Lasagna válidos eliminan requisitos de inferencia pero no errores del lector CT; AFV no dispara restricciones exclusivas de Qual; AFV sin Lasagna conserva sus requisitos de Lasagna.

  Aserciones mínimas de `test_qual_requires_afv_without_changing_other_stage` (fixture de metadata uint8 válida):

  ```python
  result = observation_requirements(
      {"prediction": "qual-v2", "stride": 1, "lasagna_input": "/fixture/input.lasagna.json"},
      {"dtype": "uint8", "spacing_xyz_um": [19.2, 19.2, 19.2], "shape_zyx": [16, 16, 16]},
  )
  assert result["required_inputs"] == ["fibres"]
  assert result["stages"]["lasagna"]["mode"] == "external"
  ```

  Mantener en tests separados la validez real del archivo y del frame; el test puro no debe fingir que los verifica.
- [ ] Ejecutar `.venv/bin/python -m pytest tests/unit/test_observation_requirements.py tests/contract/test_adapters.py -q`; confirmar el fallo por comportamiento ausente antes de implementar.
- [ ] Implementar la política mínima y delegar `_ct_metadata_issues()` en ella. Separar formato legible CT de dtype exigido por cada inferencia. No declarar éxito global al devolver lista de inputs vacía.
- [ ] Repetir comando hasta GREEN y guardar comparación con CLI. Si CLI y política discrepan en una ruta necesaria, bloquear esa ruta con motivo preciso y abrir una tarea CLI separada; no editar el CLI activo.
- [ ] Checkpoint/commit únicamente de esta tarea y sus tests, tras revisar cambios preexistentes por hunks.

### T2 — Catálogo completo por resolución e identidad de volumen exacta

**Archivos:** crear `tools/update_public_scans.py`, `services/api/studio_api/services/public_scans.py`, `tests/unit/test_public_scans.py`, fixture reducida `tests/fixtures/public_catalog.json`; modificar `public_scans.json`, `schemas.py`, `coverage.py`, `lasagna_stream.py`, `apps/web/src/publicScans.ts`.

**Consume:** esquema del metadata público y representación exacta de origen. **Produce:** interfaces 1–3 y resolución reutilizable; no depende de T1.

- [ ] Descargar una sola vez el metadata público con timeout y límite de tamaño, conservar SHA256/fecha/origen de esa entrada en evidencia. Ninguna petición ROI/preflight debe descargar el catálogo global.
- [ ] Escribir RED `test_catalog_keeps_all_resolutions_and_variants`: fixture incluye Paris4, dos volúmenes con igual `scroll/scan`, masked/unmasked y un formato no ejecutable. Afirmar que no desaparecen por pitch ni por el nombre del scroll; formatos no ejecutables se identifican sin habilitar ejecución.
- [ ] Escribir RED `test_legacy_scan_requires_unambiguous_volume`, `test_public_scan_rejects_untrusted_origin` y `test_stream_import_binds_exact_volume`: ID exacto selecciona la variante esperada; par ambiguo retorna 422; no hay first-match; fuente maliciosa no amplía SSRF.

  Con fixture de dos variantes del mismo par, fijar `resolve_public_scan(id_a, {})["source"] == source_a`, `resolve_public_scan(id_b, {})["source"] == source_b` y `caught.value.code == "PUBLIC_SCAN_AMBIGUOUS"` para el lookup legacy. Cubrir además `test_exact_id_rejects_conflicting_source_override`.
- [ ] Ejecutar `.venv/bin/python -m pytest tests/unit/test_public_scans.py tests/integration/test_coverage.py tests/integration/test_lasagna_stream.py -q` y confirmar RED de las novedades.
- [ ] Implementar refresh determinista y atómico con stdlib/HTTP ya disponible. Usar el esquema real `samples/volumes/data/origins/access_roots`, ordenar por scroll/scan/volume e identificar URL canónica; no deduplicar por scroll o timestamp. Si dos fuentes distintas chocan en `<scroll>/<volume>`, el refresh debe fallar explícitamente, no sobrescribirlas.
- [ ] Añadir campos opcionales de interfaz 3; sustituir ambos lookups first-match por el resolver compartido. Preservar binding completo e integridad de Lasagna/AFV. Metadata ausente queda desconocida, no `voxel_um=1` ni valor extraído del campo solver.
- [ ] Ejecutar tests hasta GREEN; comprobar IDs únicos, Paris4 presente y mismo número de representaciones admitidas que la extracción del snapshot de origen. Verificar que el wheel y Docker web incluyen el JSON; no duplicarlo en otro directorio.
- [ ] Checkpoint/commit selectivo de T2. Actualizar tests que usan el ID viejo en el mismo checkpoint, no dejar fixtures rotas a T4.

### T3 — Enforcement único del servidor, sin bypass por API ni planes guardados

**Archivos:** crear `services/api/studio_api/services/ct_requirements.py`, `tests/integration/test_ct_requirements.py`; modificar `schemas.py`, `routers/execution.py`, `plans.py`, `runs.py`, `worker_service.py`, `coverage.py` y tests runtime/coverage existentes.

**Consume:** interfaces 2–4. **Produce:** interfaces 5–7 y errores útiles para la UI; punto crítico de seguridad/corrección.

- [ ] Escribir RED para los cuatro casos de la tabla, metadata desconocida, geometría inválida y CT registrado. Comprobar `required_inputs` y errores por etapa, no solo que exista una respuesta HTTP.
- [ ] Escribir RED de bypass: POST de plan/direct run sin custom requerido nunca queda READY/QUEUED; falsificar `voxel_um` o `inputs` no habilita una ruta; no se confía en payloads de `/recipes/validate` para la ejecución real.

  En `test_out_of_range_direct_run_without_afv_is_rejected`, fijar `response.status_code == 422`, `response.json()["error"]["code"] == "PREFLIGHT_FAILED"` y total de runs igual a cero. En `test_changed_requirements_block_claim_without_attempt`, fijar `claim(client, worker) is None`, estado `BLOCKED` y `attempt_count == 0`, reutilizando los helpers del ciclo de runs.
- [ ] Escribir RED de identidad: crear plan con ID A y pedir run con ID B devuelve `PLAN_MISMATCH`; omitted/None conserva digest legacy; metadata CT/runtime cambiado invalida READY y cola antes de crear un attempt.
- [ ] Ejecutar `.venv/bin/python -m pytest tests/integration/test_ct_requirements.py tests/integration/test_runtime_preflight.py tests/integration/test_coverage.py -q`; confirmar RED.
- [ ] Implementar consulta y servicio compartidos. Leer solo metadata CT acotada, reutilizando caché actual; completar dtype/geometría para públicos y registrados. Separar consulta informativa Viewer de capacidad de lanzar runs Operator.
- [ ] Normalizar selección antes de validar/compilar; congelar `source` exacto e identidad en payload. Consultar requirements en build, READY recheck y claim; no añadir flags fuera del contrato ni modificar requests históricos. Preservar el flujo de errores y `attempt_count == 0` para bloqueos previos.
- [ ] Mantener cobertura como condición adicional: input de otro CT, AFV sin cobertura, Lasagna ROI-local, huecos o máscara no soportada siguen bloqueados. Mantener probes solo de runtimes que realmente se usarán; ambos inputs externos no deben solicitar modelos innecesarios.
- [ ] Repetir tests hasta GREEN; revisar que preview/argv contienen `--source` de la variante elegida y no contienen `public_scan_id`; `bounded + AFV` sigue bloqueado sin cambiar a otro modo.
- [ ] Checkpoint/commit selectivo de T3.

### T4 — UI guiada por los requisitos del servidor

**Archivos:** modificar `apps/web/src/publicScans.ts`, `screens/Simple.tsx`, `screens/Resources.tsx`, `screens/Plan.tsx`, `screens/RoiPicker.tsx`, `api/types.ts`, `api/schema.ts`, `vite.config.ts`; crear `apps/web/e2e/ct-requirements.spec.ts`; actualizar `scan-labels.spec.ts`, fixtures y los tests que seleccionan `p:PHerc...`.

**Consume:** interfaces 1, 3, 5–7; se puede desarrollar con fixtures antes de completar T3. **Produce:** selector y acciones coherentes con preflight real, sin matriz duplicada en JS.

- [ ] Antes de editar, localizar todos los consumidores con `rg 'publicScanKey|PUBLIC_SCANS|p:PHerc|stream_scroll|stream_scan' apps/web tests`; incluir Simple, Lasagna import, Expert y tests de ROI/coverage/defaults.
- [ ] Escribir RED browser: Paris4 visible; dos representaciones de una adquisición distinguibles por nombre completo; caso fibras-required, Lasagna-required y both-required muestran exactamente los controles necesarios; se conserva selección custom opcional en scans compatibles.

  `test("Lasagna alone cannot enable a scan requiring AFV", ...)` debe seleccionar un CT fuera de rango, aportar solo Lasagna y afirmar que el mensaje pide AFV y `getByRole("button", { name: "Run preflight", exact: true })` está disabled. Al añadir AFV, solo habilitarlo cuando también llega cobertura válida; no basar el test únicamente en flags del mock de requirements.
- [ ] Añadir RED de respuestas fuera de orden A→B→A, errores de red y cambio tras preflight: no habilitar ejecución con requirements/plan viejos. Demo y Existing field no consultan requirements CT ni heredan bloqueos de Paris4.
- [ ] Ejecutar `npx playwright test e2e/ct-requirements.spec.ts e2e/scan-labels.spec.ts e2e/http-idempotency.spec.ts --reporter=line --timeout=30000` desde `apps/web`, confirmar RED de novedades.
- [ ] Generar cliente con `.venv/bin/python tools/generate_client.py`; añadir tipos de respuesta explícitos. Permitir en Vite el root web actual y exclusivamente la ruta del JSON compartido, no todo el filesystem.
- [ ] Consultar requirements con TanStack Query usando ID CT, proyecto, predictor, level/stride e inputs como key, pasando AbortSignal. Cargando/desconocido/error nunca equivale a listo. Mostrar qué etapa requiere qué input y el motivo; expandir Custom inputs cuando sea obligatorio sin cambiar predictor ni archivos elegidos silenciosamente.
- [ ] Mantener botón preflight bloqueado hasta completar inputs obligatorios; Start run solo con plan READY correspondiente a toda la solicitud actual. Usar respuesta servidor también en Expert; ningún selector ni modo custom evita las validaciones de T3.
- [ ] Pasar `public_scan_id` explícito en plan/run/coverage/import; no reconstruir identidad dividiendo timestamp. Nombre completo del scan sigue visible en ambos selectores. Mantener labels accesibles, reflow móvil e idempotencia HTTP.
- [ ] Actualizar `publicScanUrl(scan: PublicScan): string` para usar `scan.source` del snapshot, con fallback legacy únicamente para entradas antiguas; preview y ejecución deben apuntar al mismo volumen. Tipar `voxel_um` desconocido como nullable/optional y no montar previews que requieran unidades antes de disponer de metadata válida; probar que un scan sin pitch declarado no recibe un valor inventado.
- [ ] Repetir tests focalizados hasta GREEN y `npm run build`. Checkpoint/commit selectivo de T4.

### T5 — Integración y evidencia de compatibilidad, sin cálculo grande

**Archivos:** extender tests anteriores y `tests/integration/test_run_lifecycle.py`; evidencia en `.superpowers/sdd/2026-11-11-any-resolution-ct/`; actualizar `README.md`.

**Consume:** T1–T4 completos. **Produce:** candidato aceptable o lista concreta de bloqueos, no una afirmación universal de compatibilidad.

- [ ] Escribir/ejecutar RED→GREEN de ciclo plan→run→claim con CT sintético 19.2 µm + ambos custom válidos; argv/source/spacing/identidad deben coincidir con la selección. No usar el stub científico como prueba de compatibilidad del CLI real.
- [ ] Validar el CLI real en sandbox con fixtures pequeños de AFV/Lasagna y CT de distintas resoluciones: plan y preparación/acceso de observaciones importadas, verificando unidades/densidad/coverage sin inferencia. Prohibir llamadas a productores de modelos en el caso ambos externos. Guardar hashes, comandos, exit codes y límites de cobertura de la prueba.
- [ ] Para Paris4 real, leer únicamente metadata CT y de inputs disponibles y emitir plan acotado de prueba; no fabricar frame/cobertura del AFV existente. Si falta un input válido o el CLI no permite acotar la prueba, reportar el bloqueo; no convertirlo en ejecución aceptada.
- [ ] En tests sintéticos, verificar además conservación de geometría hasta un producto de campo pequeño donde sea viable; esto no califica científicamente todo Paris4 ni obliga a correr meshing/flattening/render en datos reales.
- [ ] Ejecutar una vez `.venv/bin/python -m pytest -q`, `npm run build`, `git diff --check` y la suite Playwright completa contra stack QA aislado. Repetir solamente lo afectado por fixes posteriores; si cambia la integración base, repetir el gate completo.
- [ ] Conservar el baseline Admin «Action» por nombre si reaparece; cualquier fallo nuevo bloquea release. No normalizar ni ignorar tests rojos para ganar tiempo.
- [ ] Probar bundle compilado en origen HTTP no seguro y viewport 390px, sin mocks de crypto: selección exacta, mensajes, reflow y ambos flujos de import. Documentar API fixture versus navegación autenticada live.
- [ ] Documentar en README la tabla por etapa, formatos admitidos y las tres escalas distintas CT/observaciones/campo. Revisar el diff completo y confirmar que no cambia solver, modelos, runtime ni assets históricos. Checkpoint/commit selectivo de T5.

### T6 — Rollout coherente y reversible en self-hosted Linux runner, solo tras aprobación

**Archivos:** scripts/evidencia operativa en `.superpowers/sdd/2026-11-11-any-resolution-ct/`; instalación versionada bajo `self-hosted Linux runner:<studio-data-dir>/releases/`.

**Consume:** T5 aceptado y autorización de despliegue. **Produce:** API, frontend y catálogo consistentes o rollback verificado.

- [ ] Capturar IDs/start tokens de API/worker/scheduler/preview/Caddy, estado de runs, hashes de configuración/contrato/CLI, index/assets y snapshot de DB consistente. No sobrescribir el checkout remoto sucio.
- [ ] Construir una release separada de Studio y frontend con el mismo SHA del catálogo. Shadow-test sobre copia DB; comprobar rutas legacy y nuevas. No actualizar dependencias CLI ni contrato para tapar incompatibilidades.
- [ ] Mantener backend aditivo: desplegar API compatible con requests viejos antes del frontend nuevo. Este cambio **no es frontend-only**; no prometer cero reinicios. No reiniciar worker/scheduler con trabajos activos. Si el proceso requiere cambios en claim, esperar una ventana segura, no matar jobs.
- [ ] Publicar assets conservando antiguos, cambiar index al final y verificar Paris4/identidad/requirements, API readiness y HTTP 401 sin credenciales. Confirmar hashes científicos/datos y Caddy sin cambios; verificar frontend/backend/catalog SHA coherentes.
- [ ] Guardar rollback de API y index antes de publicar. Revertir juntos frontend/API si falla una comprobación, sin restaurar DB antigua ni perder runs creados; si hay un job nuevo activo, preservar worker/CLI y realizar rollback del control-plane en ventana segura.
- [ ] Confirmar navegación autenticada live si hay credenciales autorizadas; en caso contrario dejar explícita esa limitación. Detener solo QA local propio tras comprobar que no queden runs sintéticos activos.

## Criterios de aceptación y salida

- [ ] Paris4 y demás resoluciones figuran; no se pierde ninguna variante por compartir scroll/scan.
- [ ] Los cuatro casos de la matriz se comportan igual en UI, plan API, creación directa y dispatch.
- [ ] AFV externo no exige Qual V2; Lasagna externa sola no evita el requisito de fibras compatible.
- [ ] Geometría/dtype/coverage desconocidos o inválidos y runtime ausente producen motivos precisos, nunca aceptación optimista.
- [ ] No se cambian automáticamente resolución, stride, nivel, campo ni métodos científicos.
- [ ] Requests/planes legacy inequívocos conservan su digest y comportamiento; ambiguous nuevos requieren ID exacto.
- [ ] Se conserva integridad, seguridad y reanudación ligada a la identidad congelada; no hay attempts para bloqueos previos.
- [ ] Tests nuevos, build y tests existentes afectados pasan; fallos baseline se informan por nombre.
- [ ] Toda afirmación de soporte distingue: selección, preflight, acceso/preparación, ejecución sintética y validación científica real.

## Checklist del plan y handoff

- [x] Identificar restricciones e interfaces actuales en código local y CLI de self-hosted Linux runner mediante lectura, sin cambios remotos.
- [x] Separar catálogo/identidad, matriz por etapa, enforcement, UI, integración y rollout.
- [x] Fijar dependencias, casos de fallo, contratos y comandos de verificación por tarea.
- [x] Revisar cobertura de la especificación, consistencia de tipos/IDs y los cinco Review Focus.
- [ ] Usuario revisa alcance y elige ejecución nativa o con agentes.
- [ ] Al aprobar implementación, registrar iniciativa en Hindsight antes del primer cambio de producto; actualizarla si T1 fuerza ampliar alcance al CLI.
- [ ] Implementar en un entorno que preserve los cambios actuales; no asumir que un worktree desde HEAD contiene el trabajo sin commit de esta sesión.

**Recomendación de ejecución:** nativa, porque las tareas comparten normalización de solicitud y validación del servidor, y el diff esperado es acotado. Si se eligen agentes para minimizar tiempo de pared, usar solo dos frentes: T1/T3 (política/backend) y T2/T4 (catálogo/UI), fijar interfaces antes de editar archivos compartidos y reservar un único integrador para schemas/planes.
