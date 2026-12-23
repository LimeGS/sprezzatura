# Paris4 34.56 um experimental solver sources and evidence

This directory versions the C++20 sources, common headers, protocol notes,
run logs and SHA-256 records from the Paris4 `34.56 um` winding-field
campaign. Subdirectories correspond to the original local
`build/evidence/` bundles:

- `fine34.qSNFZ33t`: 5x5x0.28 mm crop, order-1 vs order-2 ablation.
- `fine34w.XmuFIzJW`: 10x10x0.14 mm crop, CHOLMOD order-2.
- `ring153.Fc1vdhhv`: 153.6 um 360-degree negative control.
- `ring34.LvJwCWtK`: 34.56 um 360-degree 3-plane ring.
- `ring34hv.pUeyx9RV`: Ribbon-Schwarz memory optimization and uniform HV prior negative.
- `ring34z17.mkZYvlzW`: 17-plane (0.55 mm) 360-degree 3D solve.
- `ring34z33.Ym2tf6G7`: 33-plane (1.11 mm) 360-degree 3D solve.
- `ring34rob.R8dzJCN1`: Huber delta=0.1 and trilinear 2x2x2 follow-ups (negatives).
- `FOLLOWUP_INDEX.md`: copy of the private chronological experiment index.

Compiled binaries are deliberately not committed; they remain in the
private experiment workspace with the input archives `train.bin`,
`held.bin` and `umbilicus.json` (all outside Git). The archived manifests
(`SHA256-FINAL`, `binary.sha256`) record the original digests including
the locally built binaries. Logs and sources are sufficient to inspect,
diff and rebuild the experiments on a host with Eigen, SuiteSparse CHOLMOD,
OpenSSL and the built `libwf_workflow.a` / `libwf_cpu.a` libraries. For
example:

```sh
c++ -std=c++20 -O2 -ffp-contract=off -fopenmp -Wall -Wextra -Werror \
  -Iengine/include -isystem /usr/include/eigen3 -isystem /usr/include/suitesparse \
  ring34z33.Ym2tf6G7/ring34z33.cpp \
  build/parity-cpu/engine/src/workflow/libwf_workflow.a \
  build/parity-cpu/libwf_cpu.a \
  -lcholmod -lcrypto -pthread -lz -ldl -o ring34z33
```

See `docs/migration/PARIS4_REPORT.md` for the full scientific summary,
numbers, limitations and evidence manifests.
