# PHerc1447 turns −90 and −91

These files preserve the E26 and E27 research code, tests, protocols, reports
and compact measurements. The reports describe their original runs before
this Git import. They retain their original language. Source files under
executed preserve earlier attempts and are not entry points.

- [E26 audit](E26/AUDITORIA.md), [pilot](E26/HALLAZGOS.md) and [repeat](E26/ensayos/R2/RESULTADOS.md)
- [E27 protocol](E27/PROTOCOLO.md), [findings](E27/RESULTADOS.md), [validation](E27/VALIDACION.md) and [replay](E27/REPETIR.md)
- [Four arms](E27/ABCD.csv), [native runs](E27/replay.csv), [CT comparison](E27/CT.csv) and [atlas metrics](E27/atlas.csv)
- [Remote plan](E27/VAST.md). No deployment or paid run was performed.

## Private inputs and replay

The private study folder contains E26 and E27 next to the recovered checkout.
References to images, logs, meshes, manifests, binaries, caches, weights and
generated viewers in the reports resolve in that folder. The tables here
use LF line endings. The E27 manifest records the original byte layout
of the **private** folder, including CSV line endings. Verify it there before
copying sources into a fresh scratch directory. Keep the archive read-only.
The committed sources alone cannot recreate the CT or run the pilot.

Use the E26 R2 code and the separate run/retry-kit/tools revision for E27.
Earlier E26 bundles require their respective private kit, references and
compiled libraries. Rebuild libraries for the target platform. The macOS
patches document local build changes and do not modify the engine here.
No command in this directory is part of the standalone engine build.

The 36 native receipts matched R2. The special margin of 14 was selected
using prior results. The pilot did not establish a continuous reading plane,
whole-turn coverage, anatomical identity or release qualification.
Keep turn-slim as the control. E24 and fibre guidance remain experimental.
