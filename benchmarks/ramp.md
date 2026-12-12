# Ramp process pilot

The Linux-only adapter measures a fresh process for a 12-node FP64 CPU problem. It compares the original API checkout (Jacobi PCG eager) with the native prepared-row pilot. This is a dispatch and verification exercise. Resource policy, data conversion and publication differ between these paths. No performance promotion is supported.

Freeze the original API checkout at `3107852b06012b55603d8ffd274ead4bee573999`. Set `ORACLE_ROOT` to a read-only snapshot containing `tools/oracle.py` and `fixtures/oracle`. Set `NATIVE` to the frozen executable and select the CPU reference environment with absolute paths. Select new output directories outside the repository.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/ramp.py freeze "$PROTOCOL" "$CORE" "$ORACLE_ROOT" "$NATIVE"
python benchmarks/paired.py run "$PROTOCOL/lock.json" "$RUN" --case ramp
python benchmarks/paired.py report "$RUN"
```

The protocol uses two warmup pairs and ten measured pairs with a seeded order. Both adapters check the same serialized ramp against the frozen oracle before dispatch. Both must converge within 100 iterations and pass the independent full-mask comparison at relative residual ≤ 1e-12 with exact hard anchors. The verifier reads the native checkpoint and compares it with the reported field. The reference is an API call and the verifier reads its JSON field.

Each adapter starts Python, imports the oracle, constructs the exact reference and writes the result. The original additionally checks Git provenance and imports NumPy, SciPy and Torch in the timed region. The native path starts a child executable with prepared rows and persists its checkpoint. The external verifier starts a second Python process for each side. Timings sum adapter and verifier wall durations. The dispatch measurement includes reference imports and Git checks or native launch and publication. It does not isolate numerical throughput or startup. Linux ru_maxrss is sampled for the adapter before output serialization and separately for its largest child. The latter may include inherited RSS after fork. Neither is process-tree peak RSS. No memory or speed improvement can be inferred from this experiment alone.

The generated launchers embed the selected Python executable and PYTHONPATH. Pin and protect that environment independently. Package RECORD hashes are recorded for the primary dependencies. These hashes cannot guarantee all live files and native libraries are unmodified.
