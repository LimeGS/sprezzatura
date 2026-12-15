# Sprezzatura prepared CPU pilot

Private development distribution for Python 3.11 and 3.12 on POSIX systems.
Install the matching `sprezzatura-native` executable from the same source
revision separately, with its OpenSSL 3.x runtime. Set PATH to its directory.
The Python adapter has no third-party runtime dependencies.

Run this environment's `sprezzatura --help` for the available commands.
The standalone C++ workflow uses the same command name with a different interface.
Use only trusted WFROWS1 inputs. Create a new private directory for each session.
Inspect `converged` before consuming any output. Sessions run Jacobi PCG in float64 on CPU,
or AMG and ordered Schwarz when selected.
See docs/ref/sdk.md and docs/ref/native.md in the repository for examples, numerical
assumptions and recovery. Keep this distribution private.

For ordered multiplicative Schwarz, supply `block_size=N` to `Session` or
`inspect`, or pass `--block-size N` before the command. Each iteration counts
one full sweep. The native runtime commits a generation after each completed sweep.
Use the original width on verify and resume. Omitting the option selects PCG.

For durable policy decisions across complete Schwarz sweeps, start a
fresh workspace with `Session.run_policy`. Keep the adjacent journal and
native checkpoint together. See docs/explanation/recovery.md in the repository.

To run any native workflow command in process, set SPREZZATURA_LIBRARY to
libsprezzatura from the same revision and use `sprezzatura.commands` (one typed
function per command) or `sprezzatura.workflow.run`. See docs/ref/workflow-sdk.md.
