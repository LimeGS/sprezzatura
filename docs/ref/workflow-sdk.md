# In-process workflow SDK (C, C++ and Python)

## Isolated Python jobs

Studio Web and authenticated MCP share the project API. Studio authorizes and stages
revision files. `sprezzatura.worker.WorkerQueue` checks the consumer identity,
builds the assignment, publishes it and verifies completion and product hashes.
The C++ worker performs scientific validation and runs outside the HTTP process.
Use `capabilities()` for the supported subset. The binding generator reads `queue`
and `queue_excluded_options` from the native catalog. Rebuild the worker after changes.

```python
from sprezzatura.worker import Controls, WorkerQueue

# root and folder are absolute private paths. Stage the CT under folder/work first.
client = WorkerQueue(root, binary_sha256)
client.check_runtime()
controls = Controls(until="field")
metadata = client.prepare(folder, "run", recipe, None, controls)
attempt = client.submit(folder, metadata, controls)
state = client.status(folder)
```

Serialize submissions per folder. For a completed attempt use `client.submit(folder,
state, action="verify")` or `action="resume"` when supported. A queued attempt
can outlive the API. A queued receipt does not establish worker liveness.
See the [worker protocol](native-worker.md) for recovery limits.

`libsprezzatura` runs every command of the native `sprezzatura` executable
inside the calling process. It takes the same options and configuration files,
prints the same JSON result and returns the same exit codes. The library also
exports the whole host C ABI of the engine (`wf_*_v1`, see the
[API reference](../api.md)). Only the CUDA library `libwf_cuda` exports
`wf_field_solve_cells_v1`, `wf_field_solve_cells_fp32_v1` and
`wf_cuda_get_identity_v1`.

## Build and install

```sh
cmake -S . -B build/cpp -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build build/cpp --target sprezzatura_sdk --parallel 4
cmake --install build/cpp --prefix "$PREFIX" --component cpp-sdk
```

The `cpp-sdk` component installs `lib/libsprezzatura.so`, the static engine
libraries, every header under `include/wf` and `include/sprezzatura`,
`share/sprezzatura/catalogue.json` and the CMake package `Sprezzatura`.

| Target | Contents |
| --- | --- |
| `Sprezzatura::sdk` | `libsprezzatura`: the workflow ABI `sz_*_v1` and the host C ABI `wf_*_v1` |
| `Sprezzatura::workflow` | Static C++ engine: every function declared in `include/wf/*.hpp` |
| `Sprezzatura::cpu` | Static CPU solver core |

## Commands and configuration

`sz_catalogue_v1` returns the catalogue in `apps/native/catalogue.json`. Each
entry gives the command words, every option with its type, requirement and
default, the configuration that `--config` reads and the guide that documents
its keys. Every command reads its configuration strictly and refuses unknown
keys. The `mcp` stdio server is not available in process.

One command runs at a time in a process. A concurrent call returns `SZ_BUSY`.
The library installs no signal handler: `sz_cancel_v1` asks the active
command to stop at its next checkpoint, as the first SIGINT does for the
executable, and the call returns 130. Receipts record the SHA-256 of the
library (`sz_identity_v1`), so a run resumes only with the code that started it.

The SDK leaves fatal signal handlers under host control throughout a command.
This includes event logging for direct worker assignments and queued jobs.
The [dispatcher](../../apps/native/workflow.cpp) and [worker](../../apps/native/worker.cpp)
use the same [event limits](../../apps/native/event_limits.hpp).
The [queue](../../apps/native/worker_queue.cpp) uses the worker for each assignment.

### Prepared solver

Use the same [WFROWS1 commands](native.md) after `wfrows`. Supply separate
result and error slots. The library writes the result to a private stream.
It preserves the host's standard output and its SIGINT, SIGTERM and SIGPIPE
handlers. With `--events`, the library writes progress to standard error
after each commit. If delivery fails, read the durable cursor with `snapshot`.

A failed call returns code 1 and a diagnostic with its class. An unconverged
`wfrows verify` returns code 2 with the checkpoint report. After cancellation,
use the returned cursor or read a snapshot before resuming. Python waits for
the native result before reading or releasing either slot after Ctrl-C.

## C and C++

```c
#include <sprezzatura/sprezzatura.h>
const char* args[] = {"scroll", "solve", "--config", "scroll.json", "--output", "run", "--sweeps", "10"};
char *result, *error;
int code = sz_run_v1(args, 8, &result, &error);
/* use result (JSON) and error ("<class> error: <text>" or NULL) */
sz_free_v1(result);
sz_free_v1(error);
```

```cpp
#include <sprezzatura/sdk.hpp>
auto r = sprezzatura::run({"scroll", "solve"},
                          {{"config", "scroll.json"}, {"output", "run"}, {"sweeps", "10"}});
if (!r.ok()) throw std::runtime_error(r.error);
```

```cmake
find_package(Sprezzatura REQUIRED)
target_link_libraries(app PRIVATE Sprezzatura::sdk)      # commands in process
target_link_libraries(tool PRIVATE Sprezzatura::workflow) # C++ engine functions
```

## Python

Set `SPREZZATURA_LIBRARY` to `libsprezzatura` from the same revision.
`sprezzatura.commands` holds one typed function for each catalogue command.
`python/sprezzatura/generate_commands.py` generates it from the catalogue.

```python
from sprezzatura import commands, workflow

commands.scroll_solve(config="scroll.json", output="run", sweeps=10, keep_sweeps=2)
audit = commands.scroll_verify(config="scroll.json", output="run")
recipe = {"schema": "sprezzatura-native-v1", "ct": "ct.npy", ...}
result = commands.run(config=recipe, output="out", until="field")
print(result.code, result.data)
workflow.run("prepared build", config="recipe.json", output="prep", iterations=100)
```

Options are keyword arguments: `keep_sweeps=2` becomes `--keep-sweeps 2`,
`once=True` becomes `--once` and a list becomes a comma-separated value. A
configuration given as a mapping is written to
`sprezzatura-<command>-<sha256 prefix>.json` in `config_dir`, which defaults
to the current directory. Relative input paths in the mapping therefore
resolve from that directory. Exit code 1 raises `workflow.WorkflowError` unless
`check=False`. Other codes return in `Result.code`. Ctrl-C asks the command
to pause, and `workflow.cancel()` does the same from another thread.

Use the same library and recipe for [sweep verification](../guides/field/native-sweeps.md#verify-a-sweep-workspace).
If `scroll_solve` used a mapping, pass that mapping and the same `config_dir`
to `scroll_verify`. Verification reuses the existing `scroll-solve` configuration
path. It fails if the file is missing.

The same package also binds the host C functions: `relations.robust_weights`
evaluates `wf_robust_weights_v1`, `field.cuda_identity` calls
`wf_cuda_get_identity_v1`, and `field.solve_field(..., cells=FieldCells(...))`
solves with `wf_field_solve_cells_v1` or its FP32 variant on CUDA.
`field.error_text` expands a 256-byte error buffer with `wf_last_error_v1`.
