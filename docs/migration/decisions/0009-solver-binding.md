# 0009 · In-process prepared CPU solves

Use the same C++20 parser, FP64 operators, solver and true-residual verifier
for the executable and the shared library. Version 1 takes a bounded WFROWS1
byte buffer, strategy parameters and caller-owned output buffers. See
[solver.h](../../../engine/include/wf/solver.h) for the layout. Each call
starts from the initial iterate and returns a verified report, including
convergence, on success. The caller must check convergence even after a zero
return code. No exceptions cross the C boundary.

The standard-library Python binding loads an explicitly selected trusted
library via ctypes. It releases the GIL during the native call. The wheel
contains no second solver or platform binary. The call has no checkpoint,
signal, spill, tensor or CUDA interface. Use Session and the matching
executable for durable state, pause and resume. Keep the executable and
shared library from one build. A path to an untrusted library can execute
arbitrary code in the Python process.

Compare exact reports for Jacobi, AMG and ordered Schwarz with the installed
CLI path, exercise malformed input and run the notebook cells in an isolated
interpreter. Separately check grid operations against installed Core.
These checks support the prepared CPU interface only. They do not establish
equivalence for arbitrary real volumes or a performance improvement.
