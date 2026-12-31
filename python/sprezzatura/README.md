# Sprezzatura prepared CPU pilot

This open-source Python SDK (MIT) supports Python 3.11 and 3.12 on POSIX systems.
Install the matching `sprezzatura-native` executable from the same source
revision independently, with its OpenSSL 3.x runtime. Set PATH to its directory.
The Python adapter has no third-party runtime dependencies.

Run `sprezzatura-sdk --help` for the Python console.
Use `sprezzatura --help` for the standalone C++ workflow.
Use only trusted WFROWS1 inputs. Make a new private directory for each session.

Before you use the output, examine `converged`.
Sessions run Jacobi PCG in float64 on CPU,
or AMG and ordered Schwarz when selected.
See docs/ref/sdk.md and docs/ref/native.md in the repository for examples, numerical
assumptions and recovery.

The [MIT License](LICENSE) covers this distribution.

For ordered multiplicative Schwarz, supply `block_size=N` to `Session` or
`inspect`, or pass `--block-size N` before the command. Each iteration counts
one full sweep. The native runtime commits a generation after each completed sweep.
When you verify or resume the session, use the initial width.
If you omit the option, the program selects PCG.

For durable policy decisions across complete Schwarz sweeps, start a
new workspace with `Session.run_policy`. Keep the adjacent journal and
native checkpoint together. See docs/explanation/recovery.md in the repository.

To run a native workflow command in the same process, set SPREZZATURA_LIBRARY to
libsprezzatura from the same revision. Use `sprezzatura.commands` (one typed
function per command) or `sprezzatura.workflow.run`. See docs/ref/workflow-sdk.md.
