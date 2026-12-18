# Ramp process pilot

The Linux adapter measures a fresh process for a 12-node FP64 CPU problem.
It compares eager Jacobi PCG from the original API with the native prepared-row
pilot. The paths differ in resource policy, data conversion and publication.
This dispatch and verification exercise supports no performance promotion.

## Recover the historical comparison

This opt-in experiment measures Python startup and the original eager API.
Keep it outside normal builds and installations. Use an existing local clone
of the original Core repository. A source export lacks the Git identity that
the adapter checks. Recover a separate checkout at the pinned revision:

```sh
git clone --local --no-checkout "$CORE_REPOSITORY" "$CORE"
git -C "$CORE" checkout --detach 3107852b06012b55603d8ffd274ead4bee573999
test "$(git -C "$CORE" rev-parse 'HEAD^{tree}')" = cf323dfb88c853c37ab8455d35453526a6cca561
test -z "$(git -C "$CORE" status --porcelain)"
```

1. Protect that checkout from writes. Select the historical Python environment with NumPy, SciPy and Torch.
2. Set `CORE` to that checkout. Choose a new external `ORACLE_ROOT` for the adapter and fixtures from `f89964d`. Keep this snapshot intact until the run completes.
3. Set `NATIVE` to the frozen executable. Select the CPU reference environment.
4. Choose new `PROTOCOL` and `RUN` directories outside the repository. Use absolute paths throughout.
5. Run the commands from the repository root.

```sh
make -f benchmarks/Makefile build/benchmarks/paired
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CORE_PYTHON="$CORE_PYTHON" bash tools/oracles/ramp.sh freeze "$PROTOCOL" "$CORE" "$ORACLE_ROOT" "$NATIVE"
build/benchmarks/paired run "$PROTOCOL/lock.json" "$RUN" --case ramp
build/benchmarks/paired report "$RUN"
```

The generated launchers embed the selected Python executable and
`PYTHONPATH`. Pin and protect that environment independently.
The protocol records package `RECORD` hashes for primary dependencies.
Those hashes do not establish the integrity of every live file or native
library. Retain the build revision, compiler and flags with the executable
digest to identify the measured binary.

## Acceptance and measurement

The [ramp adapter](../tools/oracles/ramp.sh) sets one thread and a 60-second timeout per
launch. It requests two warm-up pairs and ten measured pairs with order seed
20261211. The [paired protocol](../docs/migration/benchmarks.md) defines
the timing screen, bootstrap intervals and exit codes.

Both adapters check the same serialized ramp against the
[frozen oracle](../docs/explanation/oracle.md) before dispatch. Both require convergence
within 100 iterations and an independent full-mask comparison.
The normalized residual limit is 1e-12. The check requires exact hard anchors.
The verifier compares the native checkpoint with the reported field.
For the reference API call, it reads the JSON field.

| Measurement | Boundary |
| --- | --- |
| Adapter wall time | Python launch, oracle import, exact reference construction, dispatch and result output through exit |
| Reference dispatch | Git provenance checks, NumPy, SciPy and Torch imports, and API solve |
| Candidate dispatch | Child process launch with prepared rows, solve and checkpoint publication |
| Verification wall time | Separate Python verifier process from launch through exit on each side |
| Paired elapsed time | Adapter wall time plus verification wall time per arm |
| Peak resident set size | Linux `ru_maxrss` in KiB before output serialization, separately for the adapter and its largest child |

A child can inherit resident pages after a fork. These peaks exclude
simultaneous process-tree accounting. The timings combine initialization
and execution. They do not isolate numerical throughput or startup cost.
This experiment alone cannot establish a speed or memory improvement.

## Related CPU workloads

Build the [native benchmarks](../docs/migration/benchmarks.md#commands).
Use fresh output paths. Each executable in `build/benchmarks` accepts a native
executable followed by an output directory. Keep the host, build settings,
binary digest and workload revision with each report.

| Executable | Workload and comparison | Evidence boundary |
| --- | --- | --- |
| [coarse](coarse.cpp) | Frozen ramp and coupled cases with block widths 5 and 4. Compare one-level Schwarz with coarse factor 2, budget 512 | Two warm-up pairs, ten measured pairs, seed 723. Time includes native publication, readback and in-process rational comparison |
| [row_storage](row_storage.cpp) | Linux diagonal grid with 65,536 nodes under a 128 MiB child address-space limit | The [storage protocol](../docs/migration/benchmarks.md#guarded-storage) compares resident and spilled rows |
| [spill_scale](spill_scale.cpp) | Linux spilled grid with 1,048,576 nodes and 2,097,153 rows under a 24 MiB child address-space limit | Single launches for schedule, initial commit, resume, verification and continuous replay. Check generation identity, exact field and zero energy. No paired timing verdict |
| [tiles_e2](tiles_e2.cpp) | Synthetic zero start and merged tile start | The [tile experiment](../docs/explanation/tiles.md#e2-experiment-with-tile-initialization) separates paired timing from restart and memory checks |

Address-space limits constrain each native child. They do not cap total
resident memory or temporary file storage.
