# SDK capability diagnostics

Run `sprezzatura-sdk doctor` in the Python environment under test.
The separate C++ command `sprezzatura doctor` reports engine identity.
The default command solves and verifies a two-node CPU problem with the
installed executable. It keeps the existing JSON format. Supply `--library` to
compare that result with a trusted build of the shared solver.

```sh
sprezzatura-sdk doctor --profile prepared --profile ct
sprezzatura-sdk doctor --profile solver --library "$WF_SOLVER_LIBRARY"
sprezzatura-sdk doctor --profile cuda
```

With one or more `--profile` arguments, JSON results appear under `profiles`.
Each distribution inventory lists the versions visible to the current
interpreter, missing names and installation guidance when applicable.
A `DETECTED` entry has metadata for each listed package. Its runtime stays
`NOT_RUN`. Only the solver entry can report `PASS` from a live CPU probe.

When checking prepared inputs, read both the prepared and solver entries.
For example, `cuda` can report `DETECTED` on a host without an accessible
GPU. To check actual field execution, run the
[CUDA hardware test](field-cuda.md#build-and-run) on the intended device.

| Selector | Scope |
|---|---|
| `solver` | Native CPU probe and optional shared library comparison |
| `prepared` | Path to the workflow library (`SPREZZATURA_LIBRARY`) and a separate CPU solver probe. No package markers. |
| `ct` | Scientific CLI with vc-reader and numcodecs |
| `inference` | In-process model architecture dependencies. Lasagna, weights and device access require separate checks |
| `fibres` | Spline generation with the generator and Numba. Existing AFV imports are separate |
| `geometry` | Scientific CLI with libigl and scikit-image |
| `visualization` | Pillow and TIFF output in the scientific CLI. Optional plotting is separate |
| `cuda` | Linux x86-64 CLI CUDA SLIM package markers. No driver or GPU initialization |
| `studio` | Private Studio host wheel and key API packages. Container services, databases and web assets require separate checks |
| `all` | Each local inventory plus the CPU probe |

The command exits with 0 when all requested metadata is present on a
supported platform and any requested CPU probe succeeds. Missing packages,
unsupported platforms and failed probes produce exit code 1. Argument
errors use exit code 2. Specifying a library always requests the CPU probe.

On exit 1, examine the failing entry before changing the environment.
For missing packages, follow the installation guidance for that profile.
For probe failures, verify the executable and shared library paths.
On exit 2, examine the selector and command arguments.

These selectors describe checks. The SDK declares the extras `solver`, `arrays` and `sparse`.
Only `solver` has no dependencies. Use the [SDK installation guide](sdk.md#install-and-check-the-standalone-session)
and [separate Studio environments](../../studio/README.md) for their respective
products. Missing entries under `all` are expected in isolated installations.

Keep those environments separate. The inventory reads local package metadata
without importing scientific packages, downloading files or switching
backends. Use the [qualification campaign](../migration/qualification.md) for
lock and artifact identity, version compatibility and executable behavior.
