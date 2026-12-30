# Compare one workflow in four clients

Run the synthetic CPU demo in separate workspaces on Linux. This tutorial needs no scan, model weights or GPU.

## Prepare the sandbox

Start at the repository root in Bash. Use a private local POSIX filesystem.
Install the [build prerequisites](../tutorials/quick-start.md), a C compiler and Python 3.12 with `venv`.
The Python example uses the source package from this checkout. For a separate wheel installation, see the [Python guide](python.md).

```sh
set -eu
repo="$PWD"
work=$(mktemp -d)
cmake -S . -B "$work/build" -DCMAKE_BUILD_TYPE=Release -DWF_WORKFLOW=ON -DWF_CT=ON
cmake --build "$work/build" --target sprezzatura sprezzatura_sdk --parallel 2
cmake --install "$work/build" --component cpp-sdk --prefix "$work/sdk"
export SPREZZATURA_LIBRARY="$work/sdk/lib/libsprezzatura.so"
python3.12 -m venv "$work/venv"
export PYTHONPATH="$repo/python/sprezzatura/src"
cd "$work"
printf 'Client directory %s\n' "$PWD"
```

Keep the same shell for the remaining steps. Use the printed directory for the source files.
Select a new sandbox for each repetition. Each client makes its own demo, verifies the run and checks the exported TIFXYZ bundle.

## CLI

```sh
exe="$work/build/sprezzatura"
"$exe" demo --output cli-scan
"$exe" verify --output cli-scan/run
"$exe" verify-tifxyz --source cli-scan/run/render/data/tifxyz
```

## Python

Save this program as `demo.py`.

```python
from pathlib import Path

from sprezzatura import commands

root = Path("py-scan")
run = root / "run"

def expect(result, status):
    print(result.output)
    if result.code != 0 or (result.data or {}).get("status") != status:
        raise RuntimeError(result)

expect(commands.demo(output=root), "COMPLETE")
expect(commands.verify(output=run), "COMPLETE")
expect(commands.verify_tifxyz(source=run / "render/data/tifxyz"), "PASS")
```

```sh
"$work/venv/bin/python" demo.py
```

## C

Save this program as `demo.c`. Each command here takes three words.
The helper prints the raw result and releases the two output slots.

```c
#include <stdio.h>
#include <sprezzatura/sprezzatura.h>

static int invoke(const char *command, const char *option, const char *path) {
    const char *words[] = {command, option, path};
    char *out = NULL;
    char *err = NULL;
    int code = sz_run_v1(words, 3, &out, &err);
    if (out) puts(out);
    if (err) fprintf(stderr, "%s\n", err);
    sz_free_v1(out);
    sz_free_v1(err);
    return code;
}

int main(void) {
    if (sz_abi_version_v1() != SZ_ABI_VERSION) return 1;
    int code = invoke("demo", "--output", "c-scan");
    if (!code) code = invoke("verify", "--output", "c-scan/run");
    if (!code) code = invoke("verify-tifxyz", "--source", "c-scan/run/render/data/tifxyz");
    if (code) fprintf(stderr, "Command status %d\n", code);
    return code < 0 ? 1 : code;
}
```

```sh
cc -std=c11 -I"$work/sdk/include" demo.c -L"$work/sdk/lib" \
  -Wl,-rpath,"$work/sdk/lib" -lsprezzatura -o demo-c
./demo-c
```

## C++

Save this program as `demo.cpp`. The wrapper owns the returned strings.

```cpp
#include <iostream>
#include <sprezzatura/sdk.hpp>

int main() {
    try {
        for (const auto& words : std::vector<std::vector<std::string>>{
                 {"demo", "--output", "cpp-scan"},
                 {"verify", "--output", "cpp-scan/run"},
                 {"verify-tifxyz", "--source", "cpp-scan/run/render/data/tifxyz"}}) {
            auto result = sprezzatura::run(words);
            std::cout << result.json << '\n';
            if (!result.ok()) {
                std::cerr << result.error << '\n';
                return result.code;
            }
        }
    } catch (const sprezzatura::Error& error) {
        std::cerr << error.status() << ' ' << error.what() << '\n';
        return 1;
    }
    return 0;
}
```

```sh
c++ -std=c++20 -I"$work/sdk/include" demo.cpp -L"$work/sdk/lib" \
  -Wl,-rpath,"$work/sdk/lib" -lsprezzatura -o demo-cpp
./demo-cpp
```

## Compare results

1. Make sure that each client exits with code zero.
2. Read the three JSON results from each client. Expect `COMPLETE`, `COMPLETE` and `PASS` in that order.
3. Open `run/render/data/tifxyz/layers/0001.tif` under each scan directory. Expect a 21 × 20 float image at zero offset.
4. Compare the masks and layer samples for this synthetic input.
5. Before you compare receipts, read the [comparison rules](../ref/workflow-sdk.md). Producer digests, paths and timing can be different.

For a refusal check, run the C client again in the same directory.
Expect the existing demo destination to stop the command. Keep the initial outputs.
Use the same producer for [recovery](native.md#recover-a-workflow).
These checks cover integration. They leave the physical identity of real sheets unassessed.
