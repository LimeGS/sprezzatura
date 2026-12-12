# SDK capability diagnostics

Run the command in the Python environment you want to inspect. The default
`sprezzatura doctor` keeps its existing JSON output. It solves and verifies a
two-node CPU problem with the installed executable. Supply `--library` to
compare that result with a trusted build of the shared solver.

```sh
sprezzatura doctor --profile prepared --profile ct
sprezzatura doctor --profile solver --library "$WF_SOLVER_LIBRARY"
sprezzatura doctor --profile cuda
```

With one or more `--profile` arguments, JSON results appear under `profiles`.
Each distribution inventory lists the versions visible to the current
interpreter, missing names and installation guidance when applicable.
A `DETECTED` entry has metadata for each listed package. Its runtime remains
`NOT_RUN`. Only the solver entry can report `PASS` from a live CPU probe.
When checking prepared inputs, read both the prepared and solver entries.

| Selector | Scope |
|---|---|
| `solver` | Native CPU probe and optional shared library comparison |
| `prepared` | Scientific NPY bridge package markers and a separate solver probe |
| `ct` | Scientific CLI with vc-reader and numcodecs |
| `inference` | In-process model architecture dependencies. Lasagna, weights and device access require separate checks |
| `fibres` | Spline generation with the generator and Numba. Existing AFV imports are separate |
| `geometry` | Scientific CLI with libigl and scikit-image |
| `visualization` | Pillow and TIFF output in the scientific CLI. Optional plotting is separate |
| `cuda` | Linux x86-64 CLI CUDA SLIM package markers. No driver or GPU initialization |
| `studio` | Private Studio host wheel and key API packages. Container services, databases and web assets require separate checks |
| `all` | Every local inventory plus the CPU probe |

The command exits with 0 when all requested metadata is present on a
supported platform and any requested CPU probe succeeds. Missing packages,
unsupported platforms and failed probes produce exit code 1. Argument
errors use exit code 2. Specifying a library always requests the CPU probe.

These selectors describe checks. The SDK currently declares only the
dependency-free `solver` extra. Use the [scientific installation](sdk.md#scientific-npy-recipes)
and [separate Studio environments](../studio/README.md) for their respective
products. Missing entries under `all` are expected in isolated installations.
Keep those environments separate. The inventory reads local package metadata
without importing scientific packages, downloading files or switching
backends. Use the [qualification campaign](migration/qualification.md) for
lock and artifact identity, version compatibility and executable behavior.
