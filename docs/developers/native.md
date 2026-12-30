# C and C++ SDK

Select between complete workflow commands and individual numerical functions. Their ownership and failure contracts differ.

## Link an application

Use the [installed SDK from the tutorial](first-workflow.md). Keep the full installation prefix intact.
Save `demo.c` and `demo.cpp` from that tutorial beside this `CMakeLists.txt` in a new directory.

```cmake
cmake_minimum_required(VERSION 3.20)
project(ScanClients LANGUAGES C CXX)
find_package(Sprezzatura CONFIG REQUIRED)
add_executable(scan_c demo.c)
target_compile_features(scan_c PRIVATE c_std_11)
target_link_libraries(scan_c PRIVATE Sprezzatura::sdk)
add_executable(scan_cpp demo.cpp)
target_compile_features(scan_cpp PRIVATE cxx_std_20)
target_link_libraries(scan_cpp PRIVATE Sprezzatura::sdk)
```

Use the same shell as the tutorial. Run the commands from the new directory.

```sh
cmake -S . -B out -DCMAKE_PREFIX_PATH="$work/sdk"
cmake --build out --parallel 2
./out/scan_c
./out/scan_cpp
```

Examine the statuses from each client. The [package configuration](../../engine/cmake/SprezzaturaConfig.cmake.in)
locates Threads, OpenSSL, zlib and, for online builds, curl.
For an externally installed SDK, set `CMAKE_PREFIX_PATH` to its prefix.

## Call the workflow ABI from C

The [versioned C header](../../engine/include/sprezzatura/sprezzatura.h) controls each signature and lifetime.

1. Compare `sz_abi_version_v1()` with `SZ_ABI_VERSION`.
2. Read the command words and option names from `sz_catalogue_v1()`. The library owns the static text.
3. Allocate 65 bytes for the digest from `sz_identity_v1`. Examine its return code.
4. Pass NUL-terminated command words to `sz_run_v1`. Omit the executable name. Reject embedded NULs before conversion.
5. Initialize separate result and error pointers to `NULL`. Keep inputs alive until the call returns.
6. Read the two slots. Before you interpret the output, record the return code.
7. Release each slot with `sz_free_v1`. The function accepts `NULL`.

| Result | Next action |
| --- | --- |
| `SZ_INVALID` | Validate the count, words and output slots. |
| `SZ_BUSY` | Serialize calls in this process. The rejected call did no work. |
| `SZ_NO_MEMORY` | Before you try again, examine the saved state to see if the command ran. |
| Nonnegative command code | Apply the command's exit rules. Keep structured output on a failure. |

One command can run in a process at a time. The host owns signal handling.
Use `sz_cancel_v1()` from another thread to request a stop at a supported checkpoint.
Before you read or release the outputs, wait for the active call to end.

## Use the C++ wrapper

Include [`sprezzatura/sdk.hpp`](../../engine/include/sprezzatura/sdk.hpp).
Pass a vector of words to `sprezzatura::run` for an exact command line.
The wrapper rejects embedded NULs. For a flag without a value, use its single command word.

The returned `Result` owns `json` and `error`. Before you parse the text, examine `code`.
Catch `sprezzatura::Error` for a failed ABI call. Read `status()` to select the recovery action.
Use `sprezzatura::cancel()` from another thread to request a stop.

## Recover a workflow

For the native `run` command, examine `status` to find the committed stages.
Use `verify` to recompute the applicable checks. A status query alone cannot establish convergence.
For a valid paused workspace, call `resume` with the initial producer.

If the library, recipe or inputs change, keep the earlier run. Start a new run in a different workspace.
See the [recovery procedure](../tutorials/native-workflow.md#solve-stop-and-resume).
Other commands can use different continuation rules. Examine the command guide first.

## Call the engine directly

| Target or library | When to use it | Boundary |
| --- | --- | --- |
| `Sprezzatura::sdk` | Workflow commands and host `wf_*_v1` calls | Shared library. Use the relevant C header for buffers and status. |
| `Sprezzatura::workflow` | C++ algorithm and recipe functions | Static linkage. Rebuild the consumer against matching headers. |
| `Sprezzatura::cpu` | CPU solver core | Static linkage. Supply the problem in the selected solver format. |
| `libwf_cuda` | CUDA field functions | Separate device library with its own availability checks. |

For a C++ recipe runner, read [`wf/pipeline.hpp`](../../engine/include/wf/pipeline.hpp).
Pass a parsed JSON document and its base directory to `wf::flow::read_recipe`.
Examine `plan(recipe)`.

Set `RunOptions.output` and supply the digest of the calling executable in `binary_sha256`.
Call `run(recipe, options)`. Catch exceptions. Before you continue, examine the published state if available.

For a resident C field solve, start with [`wf/field.h`](../../engine/include/wf/field.h).
Allocate disjoint caller-owned arrays in C order. Put X last in a scalar ZYX grid.
Use XYZ for physical components. Keep each buffer alive for its documented lifetime.

Before you use the output, examine the function status. Examine the solver report for convergence.
Read the [engine API reference](../api.md) for exact sizes, error text and device-specific exports.

## Solve a four-node field in C

This synthetic [CPU field problem](../ref/field-cpu.md) uses the same ramp as the [Python array example](../ref/field-sdk.md#cpu-example).
The grid has four samples along X. A gradient of two field units per micrometre and spacing of 0.5 µm give a unit step.
The first node fixes the additive offset. NaN marks each free node.
Save the program as `ramp.c` in the client directory.

```c
#include <math.h>
#include <stdio.h>
#include <wf/field.h>

int main(void) {
    const double gradients[] = {2,0,0, 2,0,0, 2,0,0, 2,0,0};
    const double weights[] = {1, 1, 1, 1};
    const double fixed[] = {7, NAN, NAN, NAN};
    const wf_field_input_v1 input = {
        .shape_zyx = {1, 1, 4}, .nodes = 4, .spacing_xyz = {0.5, 1, 1},
        .target_xyz = gradients, .weights = weights, .fixed = fixed,
        .rtol = 1e-12, .maxiter = 100, .device = -1
    };
    double field[4];
    wf_field_report_v1 report;
    char error[256] = {0};
    if (wf_field_solve_v1(&input, field, 4, &report, error) != 0) {
        fprintf(stderr, "%s\n", error);
        return 1;
    }
    if (!report.converged) return 2;
    for (size_t i = 0; i < 4; ++i) {
        if (!isfinite(field[i]) || fabs(field[i] - (7.0 + i)) > 1e-12) return 3;
        printf("%.12g\n", field[i]);
    }
    return 0;
}
```

Link the host field function from the installed workflow library.

```sh
cc -std=c11 -I"$work/sdk/include" ramp.c -L"$work/sdk/lib" \
  -Wl,-rpath,"$work/sdk/lib" -lsprezzatura -lm -o ramp
./ramp
```

Expect four lines with values 7, 8, 9 and 10.
Set `maxiter` to zero in a copy and rebuild. The initial free values fail the convergence test on this input.
The ABI call succeeds and the example returns 2. These exit codes belong to this example.
The absolute field comparison applies only to this ramp.
