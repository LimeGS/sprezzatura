# Direct C++ cuDSS comparison

This experiment compares one FP64 SLIM update on a fixed asymmetric
two-triangle chart. It leaves solver selection, the production CuPy path
and package dependencies unchanged. It measures numerical agreement only.
A full flatten, convergence, memory use and performance require separate
experiments on representative meshes.

## Run the checks

Use the [GPU campaign environment](gpu-runner.md) and an isolated clean
checkout with matching installed wheels. Select one visible GPU and a
C++20 compiler. The GPU check builds a disposable shared library against
the matching CUDA 12 and cuDSS 1.0.0.35 wheel headers. NVRTC compiles
the installed CUDA source for the selected device. Keep the 12.8 and
12.9 profiles separate. No system toolkit or new package is required.

Run from the repository root.

```bash
"$SCIENCE_PYTHON" -I tests/cudss_direct.py
"$SCIENCE_PYTHON" -I tools/check_cudss_direct.py
```

The first command uses only the installed CPU science environment. It
tests the dense oracle and mutations of the sparse indices, matrix,
right hand side, solution, trial, energy and reference. The second
requires the GPU. Save stdout separately from the reference runs.
Require exit code zero, a matching candidate revision and a JSON
`status` of `PASS`. Retain the runtime identity and hashes in that report.

## Interpretation

The [driver](../../tools/check_cudss_direct.py) verifies the installed
reference sources and uses the original host geometry preparation.
The [C++ probe](../../engine/backends/cuda/slim/step.cpp) uploads the
same arrays, launches the shared kernels with the CUDA driver and calls
[cuDSS](../../engine/backends/cuda/slim/factor.cpp) directly for analysis,
factorization and solution. It downloads the system before factorization
for independent checking. The fixed chart admits a full first trial.
Both paths must accept that trial without backtracking.

The comparison requires all 32 upper-triangle entries and their assembly
indices to match. An independent dense SVD constructs the expected matrix
and right hand side. Their relative and absolute tolerances are both
`1e-11`. The original-system residual norm divided by
`||A||_F ||x||_2 + ||b||_2` must be at most `1e-10`.
The direct output must keep both faces oriented and lower the decoded
energy. Relative agreement with its GPU energy must be within `1e-10`.
Relative energy agreement with CuPy and the maximum absolute difference
of translated UV coordinates must each be within `1e-8`.
