# React + shadcn/ui Reference Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` for implementation inline after design/plan approval; `subagent-driven-development` is available if the user explicitly chooses it. Steps use checkboxes for tracking. This document is a plan, not implementation authorization.

**Goal:** Adaptar Winding Field Studio al estilo de las cinco referencias, usando shadcn/ui sobre el frontend React existente sin perder funcionalidades.

**Architecture:** Mantener React 19, TypeScript, Vite, Tailwind 4, router propio y TanStack Query. Añadir componentes shadcn locales y tokens semánticos, adaptar las exportaciones de `ui.tsx` y reconstruir únicamente la presentación de Start/ROI, Runs y Assets. Shell y primitivas aplican coherencia al resto de pantallas sin reescribir lógica de negocio.

**Tech Stack:** React 19, Tailwind CSS 4, shadcn/ui con primitivas Radix donde hagan falta, Native Select, Lucide, Playwright existente.

**Spec:** `docs/superpowers/specs/2026-11-09-shadcn-reference-design.md`; referencias y hashes en `docs/superpowers/specs/assets/2026-11-09-shadcn-reference/`.

## Global Constraints

- «No cambiar API, base de datos, CLI, autenticación, lógica científica, algoritmo de renderizado ni contratos de ejecución.»
- «Una sola vista activa: 3D por defecto, XY, XZ o YZ. Cambiar la vista no borra el ROI.»
- «No borrar ni revertir los cambios sin commit existentes de ROI, Assets y streaming.»
- «No desplegar durante este encargo de planificación.»
- Mantener `studio.project`, `studio.view`, rutas y permisos existentes; no habilitar autenticación dev por copiar la referencia.
- No Next.js, React Router, Three.js, React Hook Form, Zod o TanStack Table nuevos; no reescribir formularios ni transporte.
- Referencia 2 fija escala desktop; valores iniciales del spec son propuestas ajustables contra imágenes, no medidas CSS recuperadas del original.
- Fuentes locales, sin dependencia de CDN; interfaz oscura; fuentes/vectores originales no fueron entregados.
- Mobile <1024 px mediante drawer; ROI en dos columnas desde 1280 px. Semántica de presets y cobertura permanece intacta.
- Cambios visibles de labels de presets: Top/Bottom/Central 33%; actualizar tests consumidores sin cambiar sus cálculos.
- La promoción a producción, commits y push requieren autorización separada; este plan no la infiere.

## Review Focus

- Reemplazar select/label rompe `onChange`, optgroups, nombres accesibles o formularios: contrato nativo preservado y prueba de teclado (tareas 1–2).
- Reorganizar Collapsible/ROI remonta canvas o borra CT/ROI; loader desaparece antes del primer dibujo: pruebas existentes de coverage y primer dibujo más nuevas transiciones (tarea 3).
- Un tema compartido cambia silenciosamente el significado de estados o permisos: asserts separados de Execution/Numerical/Publication y rol viewer (tareas 4–6).
- Assets pierde paginación, filtros de proyecto o confirmación CT al cambiar controles: regresiones de página 51, cambio de proyecto e import URL (tarea 5).
- Snapshots aprobados contra sí mismos, datos hardcoded, fuente no cargada o referencias mal escaladas: gate humano contra originales, fixtures aislados y overlays (tarea 7).

## Mapa de archivos

Todos los paths siguientes son relativos a `apps/web/`, salvo indicación contraria.

| Archivo | Cambio y responsabilidad |
| --- | --- |
| `package.json`, `package-lock.json` | Solo dependencias de componentes elegidos y scripts de tests visuales |
| `components.json` | Configuración shadcn Tailwind 4, CSS variables y alias `@/` |
| `tsconfig.json`, `vite.config.ts` | Mismo alias `@/* → src/*`, sin cambiar proxy ni build |
| `index.html` | Clase `dark` en la raíz; conservar título, entrypoint y metadatos |
| `src/index.css` | Tokens del spec, fuentes locales, superficies y estilos globales |
| `src/lib/utils.ts` | `cn(...inputs: ClassValue[]): string`, helper estándar shadcn |
| `src/components/ui/` | Código shadcn: button/input/textarea/label/native-select/card/badge/separator/table/collapsible/radio-group/toggle-group/sidebar y dependencias necesarias de sidebar |
| `src/hooks/use-mobile.ts` | Solo si lo requiere el sidebar instalado; no otro sistema responsive |
| `public/fonts/inter-latin-variable.woff2`, `public/fonts/OFL.txt` | Fuente local y licencia; versión/fuente registradas al implementarla |
| `public/brand/winding-field-mark.svg` | Espiral de marca reproducida desde referencia, sin imagen generada |
| `src/ui.tsx` | Adaptación de primitivas, Shell, navegación y header; conservar providers y utilidades |
| `src/screens/Simple.tsx` | Presentación de workflows y Custom inputs; mantener selección, parámetros y mutaciones |
| `src/screens/RoiPicker.tsx` | Solo JSX/layout, controles y copy; preservar funciones geométricas, canvas y carga |
| `src/screens/Runs.tsx` | Layout, métricas, filtros y badges por columna |
| `src/screens/Resources.tsx` | Layout de componentes, tabla, detalles y plegables |
| `src/screens/{Catalog,Plan,Run,Viewer,Explorer,Experiments,Admin}.tsx` | Ajustes mínimos de composición/clases para nueva base, no reescrituras |
| `e2e/fixtures/reference-ui.ts` | Datos y routing Playwright deterministas; nunca importados por `src/` |
| `e2e/reference-ui.spec.ts`, `e2e/reference-accessibility.spec.ts` | Cinco estados de referencia, controles, teclado, responsive y permisos |
| `playwright.visual.config.ts` | Config visual separada; locale, timezone, viewport y snapshots reproducibles |
| `e2e/reference-ui.spec.ts-snapshots/` | Baselines nuevos, revisados contra originales; nunca sustituyen las referencias |
| `e2e/{studio,coverage,defaults,lasagna-stream}.spec.ts` | Actualizar selectores por semántica/copy intencional y conservar assertions de negocio |

## Task 1: Referencias, tokens y componentes base

**Files:** configuración, CSS, `src/components/ui/`, `src/lib/utils.ts`, fuentes y marca del mapa; crear fixtures y spec visual.

**Interfaces:** consumir props actuales de `Button`, `Input`, `Select`, `Textarea`, `Field`, `Panel`, `Badge`, `PageHeader`, `Stat`, `Loading`, `ErrorNotice` en `src/ui.tsx`. Producir esas mismas exportaciones sobre shadcn; Button conserva `primary/subtle/ghost/danger`, tamaños `sm/md` y añade `asChild` solo para composición correcta de enlaces. Select conserva `SelectHTMLAttributes<HTMLSelectElement>`, `value`, `onChange`, `option` y `optgroup` mediante Native Select. Fixtures exportan `installReferenceApi(page: Page, scenario: 'full' | 'section' | 'custom' | 'runs' | 'assets'): Promise<void>` y `installPreviewFixture(page: Page): Promise<void>` para las tareas siguientes: interceptan API/preview solo en tests y nunca descargan un volumen real.

- [ ] Crear fixtures solo E2E y test RED de CTA blanco, controles oscuros, fuente local cargada y selección CT con optgroups/teclado; aserciones sobre elementos reales, no presencia de librerías.
- [ ] Ejecutar `cd apps/web && npx playwright test e2e/reference-ui.spec.ts --grep 'foundation'`; esperar fallos visuales/estilos por tema actual, no fallos de fixture.
- [ ] Configurar shadcn con Tailwind 4 y Radix donde corresponda, registrando en el ledger la versión exacta del generador invocado; el lockfile fija dependencias instaladas, sin añadir el CLI como dependencia de producción. Añadir solo primitivas usadas y sus dependencias; configurar alias en TS y Vite.
- [ ] Aplicar tokens del spec, clase `dark` en `index.html` y adaptar primitivas de `ui.tsx`. Mantener sus contratos públicos para no forzar refactors de estado; tipografía Inter local con licencia. El logo se compara visualmente antes de aceptarlo.
- [ ] Ejecutar `npm run typecheck`, `npm run build` y test foundation; revisar todo el diff del generador para impedir sobrescrituras de configuración propia.

## Task 2: Shell, marca, breadcrumb y Simple/Expert

**Files:** `src/ui.tsx` (Shell), `src/App.tsx` solo si la composición de providers lo exige; tests de shell/accesibilidad.

**Interfaces:** consumir `useProject()`, `useStudioView()`, `setStudioView`, `useLocation()` y `navigate()` existentes. Producir Shell con la misma firma `Shell({ children }: { children: ReactNode })`, sin crear otro estado de proyecto o modo.

- [ ] Añadir test RED que exija header desktop con `Studio / Start`, navegación Simple en orden, toggle blanco, proyecto/rol al pie y botón de sidebar funcional.
- [ ] Ejecutar `npx playwright test e2e/reference-accessibility.spec.ts --grep 'shell'`; esperar fallos por header desktop/drawer ausentes.
- [ ] Sustituir JSX de Shell por Sidebar + header persistente, iconos Lucide, breadcrumb y Toggle Group de selección única; conservar todas las rutas Expert. Evitar un estado vacío del toggle y enlaces con botones anidados.
- [ ] Comprobar drawer en 390×844: abrir por teclado, Escape, foco restaurado, cambio de proyecto y persistencia tras reload. Confirmar desktop 1586×992 sin scroll horizontal y zoom 200 % sin controles perdidos.
- [ ] Ejecutar tests shell y las regresiones Simple/Expert/proyecto de `e2e/studio.spec.ts` y `e2e/defaults.spec.ts`.

## Task 3: Start, Custom inputs y composición del ROI

**Files:** `src/screens/Simple.tsx`, presentación de `RoiPicker.tsx`; tests `reference-ui`, `coverage`, `defaults`, `studio` y `lasagna-stream`.

**Interfaces:** conservar firma pública `RoiPicker` y props `scan`, `roi`, `onChange`, `limits`; `boundedRoi`, `emptyRoi` y funciones internas científicas no cambian. Task sigue `full | section | demo`; custom kind sigue `none | afv | lasagna | both | field` y payloads de preflight/run no cambian.

- [ ] Añadir tests RED para los tres estados Start de las referencias, la matriz Z/Y/X y footer dentro de Card. Workflow selector se prueba como radio group; actualizar los callers E2E que buscan botones para seleccionar workflow.
- [ ] Ejecutar `npx playwright test e2e/reference-ui.spec.ts --grep 'start'`; fallos esperados de composición, no de acceso a CT remoto.
- [ ] Usar Radio Group + cards para workflows y Collapsible controlado para Custom inputs. Full scroll conserva densidad amplia; section usa cards compactas. CT y Custom inputs cerrado comparten fila solo en section desktop; expandido ocupa ancho completo como imagen 3.
- [ ] Reorganizar preview/ROI y presets como spec. Usar Toggle Group single sin permitir valor vacío; mantener una vista montada. Conservar estados/canvas/observers, datos de preview y cálculos. Añadir aviso amarillo AFV + enlace a importación existente, no un upload nuevo.
- [ ] Actualizar labels de presets y `Run preflight`, no lógica de validación. Añadir assertions de payload idéntico, ida/vuelta de modo, apertura/cierre sin pérdida de ROI, Demo sin CT filtrado y Existing field sin ROI CT.
- [ ] Ejecutar `npx playwright test e2e/coverage.spec.ts e2e/defaults.spec.ts e2e/lasagna-stream.spec.ts e2e/studio.spec.ts` y pruebas Start de referencia. Revisar explícitamente clipping, gaps, switching cached CT y loader hasta primer dibujo.

## Task 4: Runs

**Files:** `src/screens/Runs.tsx`, primitivas ya creadas y tests de referencia.

**Interfaces:** consumir `Run`, consulta React Query y refresco 4 s existentes. Mantener filtros `state`, `q`, navegación de detalle y códigos de estados; solo presentación humana distinta por columna.

- [ ] Crear test RED de cuatro runs/0 in flight/0 attention, tres cards, iconos, filtro, cabeceras y publicación con punto. Incluir un caso separado EXITED + UNMEASURED + PUBLISHED que no se pinte como ejecución medida/completa.
- [ ] Ejecutar `npx playwright test e2e/reference-ui.spec.ts --grep 'runs'` y observar fallos de diseño actual.
- [ ] Reconstruir composición con Card, Table, Badge, Native Select y Lucide; aplicar colores específicos por dimensión y conservar estados crudos para acciones/queries. No derivar métricas globales falsas de filas parciales.
- [ ] Verificar búsqueda, filtro, Refresh, auto-refresh, enlace de fila y estados loading/error/empty con datos controlados; no usar números de ejemplo fuera de E2E.
- [ ] Ejecutar prueba Runs y las regresiones de lista/detalle de `e2e/studio.spec.ts`; comparar overlay contra imagen 4 normalizada.

## Task 5: Assets

**Files:** `src/screens/Resources.tsx`; consumir `src/api/resources.ts` y `Resource.component_kind` sin modificarlos; tests de referencia y regresiones Assets/import.

**Interfaces:** mantener modo `lasagna_stream`, payload de confirmación CT, funciones rename/archive/verify y detalle por resource ID. Mantener `ResourcesScreen` montado con `key={project.id}`.

- [ ] Crear test RED de composición de imagen 5: seis componentes registrados, contador, tabla con iconos/estados, filtros y dos plegables cerrados. Comprobar que recibo ordinario sigue Other y un manifiesto reconocido sigue Lasagna.
- [ ] Ejecutar `npx playwright test e2e/reference-ui.spec.ts --grep 'assets'` antes de cambiar el layout.
- [ ] Aplicar Card/Table/Collapsible/Native Select a lista, detalles, importación e historial; preservar las seis categorías más CT/Other y todos los modos de ingestión. No etiquetar bundles como outputs individuales.
- [ ] Añadir prueba viewer: puede consultar/buscar/abrir detalle pero no importar, verificar, renombrar o archivar; no cambiar API ni permisos para habilitar botones de la captura.
- [ ] Ejecutar `npx playwright test e2e/defaults.spec.ts e2e/lasagna-stream.spec.ts` y regresiones Assets de `e2e/studio.spec.ts`, incluyendo recurso 51 y cambio de proyecto. Comparar overlay contra imagen 5 normalizada.

## Task 6: Coherencia de Viewer y pantallas Expert

**Files:** pantallas consumidoras del mapa de archivos; solo layout/clases/composición necesarios para shadcn.

**Interfaces:** sin cambios de props, rutas, selección de artefactos, consultas, mutaciones, parsing OBJ ni canvas. Reutilizar exportaciones de `ui.tsx` y componentes shadcn establecidos.

- [ ] Añadir pruebas de navegación/teclado en Viewer y Expert que detecten controles desbordados, sin nombre accesible o variantes incorrectas después de la migración global.
- [ ] Verificar capturas representativas y auditar imports de `../ui`; corregir solo presentación/composición. Sin referencias entregadas, aplicar el sistema visual sin inventar layouts nuevos.
- [ ] Ejecutar `npm run typecheck`, `npm run build` y `npx playwright test e2e/studio.spec.ts`; observar carga de imagen y canvas de mesh, Explorer, Experiments y Admin.
- [ ] Confirmar que los cambios de frontend no modificaron cliente generado, snapshots CLI, recetas ni backend; si hay drift, investigarlo, no re-freezarlo para hacer pasar el check.

## Task 7: Gate visual, regresiones y entrega

**Files:** `playwright.visual.config.ts`, specs/fixtures/snapshots visuales; informe de comparación bajo `test-results/` ignorado por git.

**Interfaces:** originales del usuario inmutables; capturas de aplicación y baselines nuevos son artefactos diferentes. Datos y Canvas deterministas se definen en fixtures, no en código de producto.

- [ ] Configurar proyectos visuales desktop 1586×992 y 1424×1105, locale `en-US`, UTC y espera `document.fonts.ready`; capturas responsive 390×844 y 1024×768. No incluir suites reales de ejecución en configuraciones visuales paralelas.
- [ ] Registrar crop/DPR/normalización de imágenes 4/5 y producir comparación lado a lado + overlay para cada uno de los cinco estados. No convertir fotos originales en baselines automáticamente ni modificar sus hashes.
- [ ] Revisar geometría de layout con tolerancia inicial ≤4 CSS px en referencias normalizadas; ajustar valores solo con evidencia. Revisar fuente, logo, colores, columnas, densidad, estados y copy. Diferencias por noise/fuente desconocida se documentan; no se proclama exactitud imposible desde raster.
- [ ] Tras aprobación visual contra originales, fijar baselines deterministas de aplicación: `toHaveScreenshot` con `animations: 'disabled'`, `threshold: 0.2`, `maxDiffPixelRatio: 0.005`. No aumentar umbrales para ocultar cambios; ruido Canvas se trata según spec y se prueba aparte.
- [ ] Ejecutar `make verify` desde Studio, y desde `apps/web`, `npx playwright test` más `npx playwright test --config=playwright.visual.config.ts`. La implementación debe registrar resultados frescos; no reutilizar los conteos anteriores como prueba.
- [ ] Hacer una revisión independiente del cambio completo, corregir blockers con regresión RED→GREEN y repetir verificación; documentar límites visuales y accesibilidad manual.
- [ ] Entregar diff y cinco comparativas para aprobación. Solo después de autorización de despliegue: backup del bundle actual, publicar el nuevo web build en la ruta privada, smoke autenticado y rollback si falla. No reiniciar backend, worker ni GPU por una migración visual.

## Ledger de planificación

- Solo se investigó el frontend y se escribieron documentos/referencias. No se instalaron paquetes ni se modificó código de producto.
- El repo ya está en `feat/studio-defaults-assets`, con cambios sin commit de trabajos anteriores. La ejecución debe preservarlos y acordar aislamiento/commits antes de empezar; el plan no autoriza commit conjunto de trabajo ajeno.
- Recomendación: implementación inline por las dependencias del sistema visual compartido, con una revisión independiente al final. La alternativa por subagentes queda a elección del usuario.
- No se ejecutaron tests de implementación en esta fase: los comandos anteriores son el procedimiento propuesto, no resultados.
- Builder check independiente: «nothing important left». No ejecutó tests ni comparaciones renderizadas; no es una validación visual de producto implementado.
- Self-review completado: siete tareas cubren shell, cinco estados de referencia, primitivas, ROI, Runs, Assets, otras rutas y verificación. Referencias verificadas por dimensiones y SHA-256; `git diff --check` limpio. Se explicitó `index.html` como dueño de la clase dark para evitar un tema claro accidental.

## Entrega de implementación — 2026-11-09

El usuario autorizó después: «Implementalo ahora, todas las fases end to end».

| Fase | Resultado |
| --- | --- |
| 1. Base shadcn | Componentes locales generados con CLI 4.23.0, tokens neutros, CTA blanco, Inter variable local con licencia OFL, iconos y SVG de marca |
| 2. Shell | Header desktop, breadcrumb, modo Simple/Expert, sidebar semántica y drawer shadcn Sheet accesible |
| 3. Start/ROI | Tres workflows mediante Radio Group, Custom inputs plegable, preview/ROI en columnas, matriz Z/Y/X y footer; algoritmos/contratos conservados |
| 4. Runs | Métricas, filtros, Table y estados independientes Execution/Numerical/Publication |
| 5. Assets | Componentes científicos, Table con iconos, importación/historial plegables; permisos, paginación y mutaciones preservados |
| 6. Otras pantallas | Primitivas compartidas y enlaces semánticos en Expert; Viewer/Explorer y geometría sin reescritura |
| 7. Verificación | Suites y revisión independiente completas; comparativas entregadas, aceptación visual humana pendiente |

### Evidencia final posterior a revisión

- `make verify`: correcto; lint, contrato congelado, cliente generado, typecheck, 213 pruebas backend y build.
- `npx playwright test --timeout 180000`: **40/40 correctas, 58,8 s**, incluyendo demo real, ROI/primer dibujo, cobertura, Existing field, Assets/import, Viewer, Explorer, Experiments y Admin.
- `npx playwright test --config=playwright.visual.config.ts`: **20/20 correctas, 12,5 s**, sin actualizar snapshots. Cinco estados × cuatro viewports. Son candidatos provisionales, no aprobación humana de fidelidad.
- `git diff --check`: correcto. Referencias originales verificadas por SHA-256 sin cambios.
- Revisión independiente: ningún Critical; tres Important reproducidos con pruebas RED y resueltos GREEN: archivo retenido al plegar importación, modal móvil invisible al pasar a desktop y falta de scroll en drawer Expert corto.
- Comparativas lado a lado, overlays 50 %, capturas y crops/escalas registrados: [`../../../tmp/shadcn-redesign-20261109/index.html`](../../../tmp/shadcn-redesign-20261109/index.html) y `normalization.json`. Los crops de 4/5 excluyen bordes ajenos; no se aplicó corrección de perspectiva/color ni máscaras.
- Aplicación local: `http://127.0.0.1:5173/simple`. Sin commit, merge, push ni despliegue; Docker/driver continúa pausado.

### Decisiones y límites de entrega

- Se trabajó sobre el checkout feature existente, preservando un patch/índice alternativo del estado inicial para aislar el diff; un worktree limpio habría omitido los cambios previos sin commit. Riesgo: el checkout conserva varios trabajos sin integrar.
- Sidebar semántica pequeña + Sheet, sin el subsistema completo Sidebar: evita estado/breakpoints duplicados. Si se necesitan comportamientos adicionales, requerirá ampliación.
- Publicación sigue siendo una autorización separada del plan; esta entrega no reinicia ni modifica servicios remotos.
- Aceptación humana contra las referencias y lector de pantalla manual no se declaran realizados; no se certifica tolerancia ≤4 px ni igualdad exacta de fuente/logo/data/ángulo 3D. La prueba de reflow equivale a la mitad del viewport, no a una comprobación manual de zoom nativo.
- El ejecutor verificó las suites completas, no utilizó el veredicto del revisor como evidencia de tests. Backend/ciencia previos conservados, no auditados como parte de este cambio.
- Minor diferido del revisor: la prueba Native Select comprueba selección programática y foco, no cambio de opción con teclado real.
- Vite avisa de un chunk de **572,67 KB** sin comprimir (**166,90 KB gzip**); build correcto, sin elevar el umbral para ocultarlo.

Logs/ledger técnico preservados en `.superpowers/sdd/2026-11-09-shadcn-reference-redesign/` porque no se crearon commits que los contengan.

### Follow-up: single workspace/user UI

User requested removing project and user management, then authorized implementation. Applied the stated UI-only scope: removed desktop/mobile project selection, Dev user editing and its unused setter, plus Admin membership queries/mutations/forms. The active stored workspace/identity and backend authentication/authorization/data remain unchanged; backend singleton enforcement and data migration were not authorized. Updated affected tests and provisional visual candidates. Fresh verification: make verify passed; 43/43 E2E and 20/20 visual comparisons passed. No deployment.

Read-only gpu-1 verification after this follow-up: zero running Docker containers; API/scheduler/worker execute from `/mnt/bulk/vesuvius/winding-field-studio-20261109/venv`. API listens on loopback 8801 and returns health `ok`, readiness `ready`; served frontend remains `index-v2Jor2J4.js` (pre-redesign). Local `127.0.0.1:5173` is the separate development frontend, not the gpu-1 deployment. No remote services/configuration modified.

### Authorized web deployment — 2026-11-09T22:55:34Z

User explicitly requested: «deploy the new version to gpu-1». Deployed only the built web UI, including the single-workspace/user-management removal; backend, CLI, authentication, Docker and GPU runtime unchanged.

- Fresh `npm run build` passed; published `assets/index-ayB3iWVj.js` and `assets/index-4fhdtzmO.css`, local font/license and SVG mark.
- Verified SHA-256 of all six build files in staging and through the authenticated private HTTP route. New index SHA-256: `b1f0550d3614558638bcc13e1a837b1720242ff3939d0faac68168a57de1b9e7`.
- Backup: `/mnt/bulk/vesuvius/winding-field-studio-20261109/backups/web-ui-20261109T225534Z.tar.gz`; archived index verified against original before publishing. Old hashed assets retained. New assets installed first, then index published using atomic `os.replace`.
- Remote evidence: `/mnt/bulk/vesuvius/winding-field-studio-20261109/tmp/ui-deploy-20261109T225534Z/{DEPLOYMENT,SMOKE}.json`. Local evidence: `/private/var/folders/s_/nnzqmcgs1sdffgsfx68wj7wr0000gn/T/opencode/studio-web-deploy-m2u9rl0g/` (plus SERVICES.json and live-start.png).
- Live authenticated browser passed Start, Runs, Assets, Viewer, Admin, Lasagna URL/CT controls and mobile drawer checks, with zero page errors. No project selector, Dev user switcher or membership controls. Unauthenticated and dev-header-only API requests both remain 401; readiness is `ready`.
- All five backend/proxy processes retain their original PID/command. No restart or scientific computation was triggered.
- Open via existing loopback-only SSH tunnel: `http://127.0.0.1:18800/simple`. Port 5173 remains the independent local development server.
- CUDA remains unavailable: two GTX 1660 devices are detected, but active CLI runtime reports PyTorch `2.15.0+cpu`. This deployment does not enable GPU execution or migrate to Docker.
- Smoke-check correction: `capabilities.core.root` is frozen parser metadata and retains a Mac path; it is not proof of the live execution host. Live accelerator notes report x86_64/Linux and were cross-checked directly over SSH.
- Rollback if required: restore `web/index.html` from the verified archive via a temporary file + atomic replacement. Retained old hashed assets make the previous index usable without deleting new files.

### Follow-up: 3D preview in Full scroll

User requested showing the volume in 3D in Full scroll mode. Reuse the existing public-S3 preview, loading/progress/error handling and Scroll3D renderer via a preview-only RoiPicker mode: no ROI editor, no selection wireframe, no ROI initialization or slice fetch in that mode. Existing custom-input coverage editing remains unchanged when declared limits apply. No backend/new dependencies or imported-CT visualization endpoint added.

Regression was observed RED, then GREEN: full-scroll 3D loads without adding a cropping ROI to preflight, and switching Full/Specific section retains edited section bounds. Full suites and follow-up web publication are recorded below when verified.

- Fresh final checks: `make verify` passed, **44/44 E2E** passed, **20/20 visual comparisons** passed after intentional provisional snapshot updates. No backend changes or compute launched.
- Published follow-up web bundle `index-Dy7K35GF.js` at **2026-11-09T23:03:46Z**, with staged hash checks and atomic index replacement. Backup of prior served web: `/mnt/bulk/vesuvius/winding-field-studio-20261109/backups/web-full-preview-20261109T230346Z.tar.gz`; old hashed assets retained for rollback.
- Live authenticated browser on `http://127.0.0.1:18800/simple` selected real public PHerc0175A CT in Full scroll, drew **12,220 points**, verified interactive rotation, absence of cropping controls and preservation of section bounds across mode switches. Six served build files matched local SHA-256; readiness passed; unauthenticated and dev-header-only API access stayed 401; zero page errors and zero API mutations.
- All five backend/proxy service PID/commands unchanged. Evidence: remote `tmp/full-preview-20261109T230346Z/{DEPLOYMENT,SMOKE}.json` under the existing Studio deployment; local `/private/var/folders/s_/nnzqmcgs1sdffgsfx68wj7wr0000gn/T/opencode/studio-full-preview-kceoxq63/` includes live screenshot. Imported-CT previews and Docker/CUDA changes remain outside this follow-up.

### Completion follow-up: all remaining page interiors + failed-run diagnosis

User explicitly requested finishing every page to the established design and investigating run `320d2018-b362-4c16-921a-5668efa87952`. Continue the approved neutral shadcn language, not a new theme: readable normal-case table/form typography, semantic tables, Lucide section/action icons, consistent cards/spacing and mobile reflow. Preserve all operations, role gates, state dimensions and scientific defaults; no retry/resume/config changes to the reported run.

Execution checklist:
- [x] Catalog/Plan/Experiments/Admin internal styling; four focused tests RED→GREEN, no endpoint/payload/default changes.
- [x] Run detail/Viewer/Explorer and Assets history/detail styling; focused RED→GREEN tests. Failed runs default to stderr; receipt failure fallback is shown prominently; raw request is folded, not removed. Numeric/publication/execution remain independent.
- [x] Read-only diagnosis on gpu-1: Lasagna recipe at CT level0, stride1, ROI `4000 5000 0 9101 0 9101`; CLI disk admission rejected **9,794,393,816,000 bytes** of estimated products versus **29,359,046,656 available bytes** plus 1GiB reserve. Exact stderr/RUN.json: `insufficient disk space for products and reserve; choose explicit stride/ROI or another disk`. No stage completed, stdout empty, exit1. CUDA/Docker not the cause. Unchanged retry would fail again.
- [x] Fresh full suites, route-level desktop/mobile visual inspection, independent review, web-only deployment with backup and live smoke.

The matching backend observation stores `receipts` as a dictionary; corrected the frontend view type (previously incorrectly an array) and read the `receipts.run.error` fallback with runtime checks. No API schema or backend data changed. The reported run remains untouched.

Final verification follow-up:
- Full-suite failure was an obsolete `COMPLETED` text locator in the retained-input demo test; its captured page showed a genuinely completed run. Updated only that display selector to `Completed`, preserving uppercase API-state assertions.
- Expert Resources overflow reproduced at 390px. Shared Panel `min-w-0` keeps wide tables inside their own horizontal scrollers. Corrected the regression fixture navigation (mode toggle intentionally navigates to Catalog); observed the actual width assertion fail without the fix and pass with it. Real local Resources measured `scrollWidth === innerWidth === 390`; screenshot `assets-mobile-final.png` in session temporary evidence.
- Fresh `make verify` passed; fresh visual comparison 20/20 passed. Full functional suite rerunning with source frozen.
- Independent read-only review found no Critical/Important issues. Deferred two minors: sticky table headers can follow the nested horizontal scroller, and the new failure tests do not exercise RUNNING→FAILED or repeated same-state polling/manual stream selection. No actions, scientific defaults, runtime or auth changes are warranted for these observations.

First all-pages publication (2026-11-10T01:09:38Z):
- Fresh functional suite **54/54 passed**, visual comparisons **20/20 passed**, `make verify` passed. Real demo execution, output Viewer and managed Zarr Explorer passed.
- Deployed only immutable web files and atomically replaced index. Backup `backups/web-all-pages-20261110T010938Z.tar.gz` verified against previous index; older assets retained. Five backend/proxy PIDs unchanged. Bundle `index-Dnj0hw4j.js` / `index-DV27LJiu.css`.
- Live smoke inspected nine routes at desktop/mobile (18 checks), no page overflow, no JS errors or mutation requests. All deployed asset hashes matched; health/readiness OK; unauthenticated access remained 401. Reported failed run showed the receipt error, stderr, events and folded raw configuration; no retry/resume/clone.
- Evidence `/private/var/folders/s_/nnzqmcgs1sdffgsfx68wj7wr0000gn/T/opencode/studio-all-pages-p6r3c6up/{DEPLOYMENT,SMOKE}.json`, screenshots and archive; remote stage `tmp/all-pages-20261110T010938Z`.
- Additional settled-state capture found a preexisting empty Viewer query displaying `Loading sheet…` forever because disabled React Query queries remain `isPending`. Added missing assertions to the existing Viewer regression, observed RED, and changed only sheet/mesh indicators to `isLoading` (actual first fetch). Final fresh suites and a second web-only publication pending; no renderer, fetch, geometry or endpoint changes.

Final publication (2026-11-10T01:16:33Z):
- Empty Viewer fix verified GREEN in fresh full **54/54 E2E**, **20/20 visual comparisons**, and successful `make verify`; scoped `git diff --check` clean. Build retains the existing >500kB chunk advisory, not an error.
- Live bundle **`index-ByNgxlWr.js` / `index-DV27LJiu.css`**. Verified backup **`backups/web-all-pages-final-20261110T011633Z.tar.gz`**, staged hashes, immutable assets first, atomic index replacement, previous assets retained. All five service PID/commands unchanged.
- Fresh live smoke again passed **18 desktop/mobile route checks** with no page overflow, JS exceptions or API mutation requests. Every deployed asset matched its SHA-256; `/healthz` and `/readyz` OK; anonymous access 401. Admin audit and Resources tables were awaited before reflow checks; settled Viewer has no false Loading sheet/mesh. Reported run error, stderr and finished event visible; run remains **FAILED, revision1, attempt1**.
- Final evidence directory `/private/var/folders/s_/nnzqmcgs1sdffgsfx68wj7wr0000gn/T/opencode/studio-all-pages-final-plg8zmk7/`: manifest, archive, DEPLOYMENT/SMOKE JSON and live screenshots. Remote stage `tmp/all-pages-final-20261110T011633Z`. Plan pointer `all-pages-deployment-path.txt` tracks it.
- No backend/science/auth/driver/runtime changes or commits. No failed-run retry/resume/clone. Human reference-fidelity approval and screen-reader testing remain unverified; minor sticky-header behavior and advanced failure-polling test gaps remain documented above.

### Small follow-up: expose field pitch in Simple (November 10)

User requested editable `field_spacing_um` in the frontend, including Simple. Added a visible optional **Field spacing (µm)** control for CT-based Full scroll/Specific section, including custom AFV/Lasagna. Positive finite values are sent unchanged as numbers to both preflight and create-run; empty preserves the CLI default. Changing the value clears the plan and participates in existing stale-response protection. Demo and existing-field extraction do not inherit it; imported-field XYZ geometry stays separate. No implicit stride, level or bounded-preparation changes; help explicitly explains this does not solve dense preparation costs.

Scope: `Simple.tsx`, new `e2e/field-spacing.spec.ts`, intentional Start visual-baseline updates. Existing Expert Plan already exposes the CLI parameter; verified its editable control, without changing the schema/backend. RED→GREEN focused checks cover both workflows' plan/run payloads, plan invalidation, blank/default behavior, zero/negative/non-finite rejection and demo/imported-field isolation. Native number inputs sanitize invalid exponents to empty; Simple uses a decimal-keyboard text control so invalid raw input is retained and rejected rather than treated as the optional default. Four focused tests passed. Fresh `make verify` and 20/20 visual comparisons passed; full suite and web-only publication pending.

Clarification checked against CLI source: Qual V2 is the multi-head fibre prediction model (segmentation/presence, direction, centre/affinity), while tracing/spline generation is a separate `fibres` stage. CT sampling and field spacing are independent; Qual V2's native observation-pitch constraint is unchanged.

Published and verified at **2026-11-10T01:33:50Z**: fresh **58/58 E2E**, **20/20 visual comparisons**, successful `make verify`, clean scoped whitespace check. Only web assets deployed, backup `backups/web-field-spacing-20261110T013350Z.tar.gz` verified, immutable assets first and atomic index replacement, old files retained. Bundle `index-DyeuoCyw.js` / `index-7E4PGnNc.css`; five service processes unchanged. Live read-only smoke verified desktop/mobile Full scroll and Specific section control, validation, demo isolation, editable Expert parameter, every asset SHA-256, health/readiness and anonymous401; zero API mutations/JS exceptions. No scientific execution or change to the failed run. Evidence `/private/var/folders/s_/nnzqmcgs1sdffgsfx68wj7wr0000gn/T/opencode/studio-field-spacing-2d_jwmgg/{DEPLOYMENT,SMOKE}.json` and screenshots; remote stage `tmp/field-spacing-20261110T013350Z`; pointer `field-spacing-deployment-path.txt`. No commits; no guarantee of production-size feasibility or quality from changing pitch alone.

### Bugfix follow-up: missing Lasagna runtime and exits without receipts

User approved fixing **Studio only** and receiving a separate CLI handoff prompt. Run `a7a99c9c-9752-4e0f-bd85-8bb4b2023ea3` passed field pitch302.4µm correctly, but omitted imported Lasagna. The CLI exited1 because its default isolated Lasagna Python was missing, before RUN.json creation; stdout empty, stderr held the diagnostic. No run mutation/retry or runtime installation is authorized by this fix.

- [x] Add bounded, read-only runtime readiness checking in the configured CLI Python for inference-only requests; no cached positive results, model downloads or scientific work.
- [x] Reject missing runtime at plan creation, recheck saved READY plans before run creation and queued runs before dispatch; preserve imported Lasagna, demo/classical and existing-field paths.
- [x] Make Run detail show an honest no-receipt alert, exit code and stderr without rewriting raw execution/publication/numerical states; manual stream selection must survive ordinary polling.
- [x] Regression tests RED→GREEN, full verification and safe API/web deployment with backup; preserve all existing uncommitted work. Do not change CLI source or the paused Docker/driver migration.
- [x] Prepare the final self-contained CLI prompt covering durable early-error receipts and side-effect-free dependency preflight, with new/resume/output-safety tests.

Implementation: only API `services/{capabilities,plans,worker_service}.py` and Run detail behavior, plus focused regression tests. Runtime identity is checked in the configured CLI Python via a 20s-bounded subprocess; POSIX timeout kills its process group. Match the CLI's new-run inference condition, skip imported Lasagna and non-inference operations, and do not cache readiness. `LASAGNA_RUNTIME_UNAVAILABLE` blocks new plans; stale READY plans produce `PLAN_RUNTIME_CHANGED`; queued runs become BLOCKED before an attempt exists. No mutation of existing failed-run states or invented receipts. Missing model weights and full-volume capacity are not qualified by this identity probe.

Verification: observed 11 missing-behavior Python failures / one demo pass before implementation, then **12/12 new Python tests**, **72/72 focused integration/unit tests**, **5/5 focused browser tests** including exit0/1 without receipts and manual stream selection across state polling. Fresh full **61/61 E2E**, **20/20 visual comparisons**, successful **make verify** (full backend suite, contracts/client checks, lint, typecheck/build), scoped whitespace clean. Independent review: no Critical/Important findings; deferred one minor test gap (timeout test sleeps only in the parent, not an additional child; implementation does group-kill). Runtime-host parity and model/production-scale qualification remain outside this patch.

Published **2026-11-10T01:58:50Z**: verified backup `backups/studio-runtime-fix-20261110T015850Z.tar.gz` of the three API files and prior web; confirmed remote source matched the exact local baseline before replacing only those files. No active/queued runs or active attempts before rollout. API alone gracefully restarted **2909493 → 2949091**, preserving original environment/cwd/argv; worker, scheduler, preview and Caddy processes unchanged. Web immutable assets retained, atomic index update; bundle `index-BQsSf8I3.js` / `index-7E4PGnNc.css`. Rollback path restores API files/index and original launch settings if health fails. No database migration, runtime installation, CLI edits or driver changes.

Live smoke: missing-inference plan INVALID with the actual missing-runtime diagnostic; offline demo READY; imported streaming Lasagna READY. The imported-Lasagna smoke initially omitted required `voxel_um` and correctly failed closed with COVERAGE_UNKNOWN; repeating with explicit8.64µm passed—no coverage guard bypass. Desktop/mobile showed missing-receipt alert, exit1 and stderr for the user's existing run, and a new Simple preflight displayed the runtime error without a Start button. Existing run state/revision/attempt count and total run count unchanged; zero scientific-run POSTs or JS exceptions. Web asset hashes verified, health/readiness OK, anonymous401. Smoke creates only short-lived diagnostic plans, no runs. Evidence `/private/var/folders/s_/nnzqmcgs1sdffgsfx68wj7wr0000gn/T/opencode/studio-runtime-fix-gh0nsty4/` contains baseline diffs, expected source hashes, archive/manifest, DEPLOYMENT/SMOKE JSON and screenshots; remote stage `tmp/runtime-fix-20261110T015850Z`; pointer `runtime-fix-deployment-path.txt`.
