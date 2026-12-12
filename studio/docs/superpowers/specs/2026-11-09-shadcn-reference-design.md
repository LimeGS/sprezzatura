# Winding Field Studio — diseño React + shadcn/ui

**Estado:** implementación local autorizada posteriormente por el usuario y verificada automáticamente; aceptación visual humana y despliegue pendientes. El diseño original no autorizaba publicación.
**Solicitud:** adaptar el sitio al estilo exacto de las cinco imágenes aportadas por el usuario.
**Repositorio:** `release/winding-field-studio`; frontend en `apps/web`.

## 1. Intención y alcance

Reproducir el lenguaje visual de las referencias, no aplicar un tema shadcn genérico. El sitio ya usa React 19, TypeScript, Vite 6, Tailwind 4 y TanStack Query 5. Se conserva esa base y se sustituyen las primitivas visuales hechas a mano por código de componentes shadcn/ui mantenido dentro del repositorio.

No cambiar API, base de datos, CLI, autenticación, lógica científica, algoritmo de renderizado ni contratos de ejecución. Docker, actualización NVIDIA y reinicio del servidor son otra iniciativa y quedan pausados durante este trabajo de planificación.

## 2. Referencias conservadas

Los originales, sin modificar, están en `assets/2026-11-09-shadcn-reference/` junto con `manifest.json` y SHA-256:

| Imagen | Archivo | Dimensiones del archivo | Estado que define |
| --- | --- | --- | --- |
| 1 | `01-start-full-scroll.png` | 1586 × 992 | Start / Full scroll, CT seleccionado, Custom inputs cerrado |
| 2 | `02-start-specific-section.png` | 1586 × 992 | Specific section, preview 3D a la izquierda y ROI a la derecha |
| 3 | `03-start-custom-inputs.png` | 1424 × 1105 | AFV + Lasagna expandido y aviso de AFV ausente |
| 4 | `04-runs.png` | 3132 × 1956 | Runs: métricas, filtros y tabla de estados independientes |
| 5 | `05-assets.png` | 3070 × 1946 | Assets: componentes, tabla, importación e historial plegados |

Las imágenes tienen distinta escala y densidad; 4 y 5 contienen bordes de otra aplicación. No equiparar sus píxeles físicos a píxeles CSS ni reproducir ruido, moiré, perspectiva o interfaz ajena. La imagen 2 es la referencia canónica para la escala desktop; las otras fijan composición, estados y estilo. Mantener una sola geometría de sidebar/header al navegar, sin saltos artificiales entre pantallas.

**Qué significa fidelidad:** misma composición, jerarquía, superficies, contraste, iconografía, tipografía, densidad, alineaciones y estados interactivos. No significa convertir las pantallas en imágenes estáticas ni fijar datos de ejemplo en producción. La fuente y el logo originales no se entregaron como vectores: Inter local y una reproducción SVG de la espiral son propuestas del implementador, sujetas a comparación visual.

## 3. Sistema visual

Valores iniciales propuestos, que se ajustarán mediante superposición visual contra las referencias normalizadas, no mediante preferencias nuevas:

| Token | Propuesta inicial |
| --- | --- |
| Fondo | `#090a0a`, prácticamente negro y sin gradientes ambientales de color |
| Sidebar / panel | `#101212` / `#121414` |
| Superficie seleccionada | `#242626` |
| Borde | `#343636`; divisores más discretos |
| Texto principal / secundario | `#f5f5f5` / `#a3a3a3` |
| CTA principal | Fondo `#fafafa`, texto `#111111` |
| Advertencia / ROI | Amarillo `#facc15`, sin extenderlo a todos los botones |
| Éxito / publicación | Verde azulado `#5eead4`, con texto e icono además del color |
| Fuente | Inter variable local; monospace solo para IDs y códigos técnicos |
| Base / título / sección | 14–16 px / 32–36 px / 20–24 px |
| Sidebar / header | 240 px / 56 px en desktop |
| Padding principal / panel | 40 px / 24 px en desktop |
| Radios / altura de controles | 8–12 px / 40 px, ajustables por densidad de tabla |
| Ritmo | Escala de espacios 4, 8, 12, 16, 24, 32, 40 px |

Eliminar letras seccionales `§`, etiquetas globalmente en mayúsculas y fondos navy/gradientes ámbar-teal actuales. Mantener mayúsculas o monospace donde la referencia los usa para identificadores de recetas.

Componentes shadcn previstos: Button, Input, Textarea, Label, Native Select, Card, Badge, Separator, Table, Collapsible, Radio Group, Toggle Group, Sidebar y sus dependencias necesarias para navegación móvil. No añadir bibliotecas de formularios o tablas: los estados y filtros existentes bastan. Usar Lucide para iconos; no emoji ni glifos decorativos inconsistentes.

Activar la clase `dark` en el elemento raíz de `index.html`, con los tokens oscuros ajustados a las referencias; no dejar los defaults claros de shadcn ni añadir un selector de tema. Foco visible, labels y estados disabled/error siguen siendo obligatorios.

## 4. Shell compartido

- Sidebar fija en desktop: espiral dorada en recuadro, marca en dos líneas, Workspace y navegación Start → Runs → Viewer → Assets en Simple.
- Selección activa con fondo gris; iconos lineales blancos y grises.
- Proyecto y rol al pie, conservando `studio.project`, permisos y selección por ID.
- Mantener el control Dev user con el comportamiento actual; copiar su apariencia nunca habilita autenticación dev ni permisos de administrador en producción.
- Header visible también en desktop: botón de sidebar, breadcrumb `Studio / <pantalla>` y selector Simple/Expert a la derecha; seleccionado blanco.
- Conservar `studio.view`, navegación actual y todas las rutas Expert. La migración visual no elimina Catalog, Resources, Plan, Run detail, Explorer, Experiments ni Admin.
- En menos de 1024 px, sidebar mediante Sheet/drawer accesible; cerrar con Escape, devolver foco al disparador y conservar proyecto/modo. A partir de 1024 px, sidebar desktop.
- No introducir React Router, Next.js ni un segundo proveedor de estado.

## 5. Start

### Full scroll — imagen 1

Título `Start a new run`, subtítulo y tres tarjetas de workflow. Full scroll seleccionado, borde claro y radio visible; conservar Offline demo y su badge `No files needed`.

Panel con título, descripción, badge técnico de receta, CT source de ancho completo y Custom inputs debajo. Footer dentro del panel con icono de escudo, explicación y botón blanco `Run preflight` con flecha; no un footer fijo que tape contenido.

### Specific section — imagen 2

Mismas tarjetas, con presentación compacta. Mientras Custom inputs está cerrado, CT source y su disparador comparten fila en desktop. Al expandirlo, ambos ocupan el ancho, como en imagen 3.

Debajo, preview y ROI en dos columnas desde 1280 px, aproximadamente 62 % / 38 %, con divisor vertical. En anchos menores se apilan sin scroll horizontal de página.

### Custom inputs — imagen 3

Conservar None, AFV, Lasagna, AFV + Lasagna y Existing field. Collapsible expandido muestra Reuse mode, explicación y, en AFV + Lasagna, dos selectores en paralelo en desktop. El aviso de AFV ausente es amarillo con icono, mensaje e Import AFV que lleva al flujo de importación existente.

Existing field mantiene spacing, origin y niveles, aunque ese estado no tiene captura. Se aplica el mismo sistema de componentes; no se inventa alineación CT ni selección automática de todos los niveles.

### Preview y ROI reales

- Conservar Canvas, lectura de previews y cálculos de `RoiPicker.tsx` / `scanPreview.ts`; no sustituir la nube de puntos por una imagen ni añadir Three.js.
- Una sola vista activa: 3D por defecto, XY, XZ o YZ. Cambiar la vista no borra el ROI.
- Reorganizar campos en matriz Axis / Start / End, con labels accesibles existentes `Z start`, `Z end`, etc.
- Presets visibles según referencias: `48³ centre`, `Full XY · 48 Z`, `Whole level`, `Top 33%`, `Bottom 33%`, `Central 33%`. Cambian las etiquetas actuales, no la semántica: Top sigue siendo Z alto y las terceras partes cubren XY completo.
- Mantener límites de cobertura, recorte, regiones disjuntas, mensajes de incompatibilidad, valores enteros y extremos exclusivos. No sustituir una unión de regiones por su caja envolvente.
- Mostrar dimensiones en voxels y tamaño físico de datos reales. Distinguir escala del preview, nivel del CT y scaledown de Lasagna; no copiar números de las imágenes si sus unidades no corresponden.
- Mantener loader visible hasta primer dibujo, reducción de movimiento, errores de red y fallback numérico para CT importado.
- La selección debe mostrar realmente el contorno amarillo del ROI; no pintar un contorno decorativo desligado de los campos.

## 6. Runs — imagen 4

- Título `Runs`, dos líneas de explicación, New plan blanco arriba a la derecha.
- Tres tarjetas: Total runs, In flight, Needs attention, con iconos y jerarquía de la referencia.
- Fila de filtros: estado, búsqueda con icono, Refresh y `Auto-refresh · 4s`.
- Tabla con Run, State, Execution, Numerical, Publication, Attempts, Updated; nombre destacado y código pequeño debajo.
- State usa badge legible; Execution y Numerical conservan su significado independiente; Unmeasured es amarillo. Published se representa con punto y texto teal.
- Nunca convertir EXITED en COMPLETE, UNMEASURED en MEASURED ni ausencia de recibo en éxito para que se parezca a la captura.
- Conservar consulta, permisos, filtros, refresh y enlaces al detalle; pie con cantidad de filas. Las métricas conservan su alcance real y no fingen totales globales si la API no los proporciona.

## 7. Assets — imagen 5

- Título y explicación de biblioteca de componentes reutilizables, tanto entradas como resultados.
- Una Card de Registered assets con contador, Refresh, Asset kind y Search assets.
- Columnas Name, Component, Status, Revision; icono de componente, nombre e ID pequeño.
- Usar `component_kind`: AFV files, Lasagna, Winding Fields, Meshes, Flattened sheets, Renders; conservar CT y Other. No etiquetar cualquier receipt como Lasagna ni run bundles como mallas individuales.
- Import assets e Import history plegados debajo, con iconos, bordes y alturas de la referencia.
- Preservar todos los modos de importación, incluyendo URL Lasagna, selección/confirmación CT, progreso, errores, verificación, rename, archive y restricciones de rol.
- Mantener paginación de recursos ya cubierta por pruebas y limpieza de filtros al cambiar de proyecto. Abrir detalles mediante teclado debe seguir funcionando.
- No añadir descubrimiento de archivos del servidor ni indexación de outputs como parte del rediseño.

## 8. Viewer y resto de Expert

Sin captura específica: conservar composición y funcionalidades actuales, aplicando solo el shell y las primitivas compartidas. Esta extrapolación es decisión del implementador; no se afirmará fidelidad pixel a pixel de pantallas que no fueron entregadas.

No tocar parsing de meshes, geometría, descargas, canvas, endpoints de artefactos ni datos de ejecución. Revisar cada pantalla consumidora de `ui.tsx` por cambios en composición, overflow, labels y variantes de botones.

## 9. Verificación y aceptación

1. Guardar capturas de antes y después; los originales del usuario nunca se sobrescriben con baselines nuevos.
2. Reproducir los cinco estados con fixtures deterministas exclusivamente en Playwright: fechas, IDs, cuatro runs, seis assets, metadatos CT y datos de preview. Ningún fixture se introduce en producción.
3. Calibrar crop, DPR y escala de las referencias 4/5 antes de compararlas; emitir comparación lado a lado y overlay. No llamar «pixel-perfect» a una comparación entre escalas diferentes.
4. Comparar shell, cards, controles, tabla, estados, tipografía y distribución. Capturas de la aplicación deterministas a 1586×992, 1424×1105 y adicionalmente 390×844 / 1024×768 para adaptación y accesibilidad.
5. Usar `document.fonts.ready`, locale `en-US`, timezone UTC y animaciones desactivadas para snapshots. Conservar pruebas separadas del loader/animaciones; no ocultar errores con máscaras.
6. Preview estabilizado mediante fixtures de datos; si queda ruido de Canvas, enmascarar solo el bitmap en el snapshot de layout y comprobar aparte dibujo, wireframe y sincronización ROI. No enmascarar todo el panel.
7. Conservar y ejecutar toda la suite E2E de negocio, `make verify`, teclado, foco, labels, zoom 200 %, permisos viewer/operator y ausencia de errores de consola.
8. Los snapshots contra la nueva implementación se aceptan solo después de comparar y aprobar visualmente las cinco referencias del usuario; una regeneración automática no demuestra fidelidad.
9. No desplegar durante este encargo de planificación. En implementación, publicar únicamente el bundle web verificado, con backup y rollback, cuando el usuario lo autorice; no reiniciar API/worker por un cambio visual.

## 10. Fuera de alcance y decisiones

- Sin reescritura de React, nuevas rutas, API, ORM, schemas, dispositivos, defaults científicos, autenticación ni contratos CLI.
- Sin modo claro, animaciones decorativas, dashboards alternativos, tablas complejas, generador de formularios o sistema de diseño paralelo.
- No borrar ni revertir los cambios sin commit existentes de ROI, Assets y streaming.
- No subir commits, hacer push, instalar dependencias ni modificar producto al preparar este diseño.
- Recomendación de ejecución posterior: inline, por fases, con una revisión independiente al final; el sistema visual compartido obliga a revisar conjuntamente todas sus pantallas consumidoras.
