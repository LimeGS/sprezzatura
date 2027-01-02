# Runtime environment variables

Use these settings with the matching native process. Start with the defaults for a small local test.
Change one setting at a time. Record the effective values and the software revision.
Keep credentials, private paths and CT samples out of shared logs.

A shell assignment before the command applies to that process and its children.
The example limits the CPU team for one run. Use a new output name.

```sh
WF_FIELD_THREADS=2 SPREZZATURA_WATCHDOG=warn sprezzatura run --config recipe.json --output trial
```

## Compute and storage

| Name | Values and default | When to set it |
| --- | --- | --- |
| `WF_FIELD_THREADS` | 1–16. Default cap of four or the hardware count if lower | Limit CPU contention. The team size also depends on the node count. |
| `WF_MAX_ARRAY_VALUES` | 67108864–4294967296 values. Default is available bytes divided by 32, within these limits | Change the resident array limit only after you budget for all live arrays. Use decimal digits with no initial zeros. |
| `WF_FETCH_CONCURRENCY` | 1–128, default 32 | Reduce simultaneous fetches on a constrained connection. Omit leading zeros. |
| `SPREZZATURA_SHEET_WORKERS` | `auto` by default or a positive count | Use 1 for serial extraction. Memory, levels and available devices can lower the count. |
| `SPREZZATURA_LIBRARY` | Workflow shared library path | Python requires a regular file for the workflow ABI. |
| `WF_SOLVER_LIBRARY` | Solver shared library path | Python requires this file for the prepared CPU solver ABI. |
| `PATH` | Executable search path inherited from the shell | Select the installed command directory. Examine the resolved executable before you record a run. |
| `CUDA_VISIBLE_DEVICES` | Device selection for the CUDA runtime | Restrict the process to allocated devices. Examine the local ordinals before you select a GPU. |
| `WF_CUDA_LIBRARY` | CUDA field library path. For the resident solver, use the canonical absolute path. | Supply the matching field plugin for a GPU solve. Check its digest and device capabilities. |
| `WF_CUDA_CELL_ROWS` | `0` or `1`. Automatic when unset | Compare CSR with cell rows for eligible resident CUDA solves. Geometric preconditioning requires CSR. |
| `WF_CUDA_PCG_GRAPH` | Set `1` to request graph replay. Off by default | Compare GPU sweep performance with Jacobi and resident rows. Omit for spill mode. |
| `WF_SLIM_LIBRARY` | SLIM plugin path | Supply the plugin required by the selected refinement route. Keep the field library separate. |
| `WF_SURFACE_CUDA_LIBRARY` | Surface plugin path | If the reader permits a library from the environment, select it here for GPU surface solves. |
| `WF_SURFACE_PRECISION` | `auto`, `fp64` or `mixed` | For sheet extraction, start with automatic selection. Compare mixed precision with FP64. |
| `WF_GPU_SLIM_PCG` | Set `1` to force the low-VRAM FP64 Block-2x2 Jacobi PCG path. Unset by default | Compare GPU PCG against direct cuDSS or test the fallback path in sheet extraction. |
| `WF_DISABLE_CUDSS` | Set `1` to skip `dlopen` of `libcudss.so` variants. Unset by default | Force the fallback solver instead of loading cuDSS. |
| `WF_CUDSS_DETERMINISTIC` | Set `1` to enable `CUDSS_CONFIG_DETERMINISTIC_MODE` on SPD and HPD paths. Off by default | Request deterministic cuDSS solves. Off by default because cuDSS 0.8.0 SPD deterministic mode deadlocks on non-positive pivots during regularized retries. |
| `WF_CUDSS_PRECISION` | `fp64` or `mixed`. Automatic when unset: mixed on GPUs with at least a 16x FP32-to-FP64 ratio, otherwise FP64 | Override automatic SLIM cuDSS factorization precision when the caller requests automatic selection. |
| `WF_CUDA_RAST_MAX_VRAM_BYTES` | Decimal byte cap applied to the default budget of 65% of free VRAM up to 2 GiB. `0` raises an out-of-memory error; non-numeric values are ignored | Cap GPU rasterizer VRAM usage or test out-of-memory handling during surface extraction. |
| `WF_SURFACE_THREADS` | Positive decimal count capped at 128. Default is `hardware_concurrency` clamped to 1–64; forced to 1 when `RLIMIT_AS` is at most 512 MiB or unreadable | Limit parallel surface sampling when memory or CPU contention requires it. Address-space limits override explicit values. |
| `WF_BRICK_CACHE_MB` | Positive decimal mebibytes clamped to 32–4096 MiB. Default is available memory divided by 16 clamped to 256–2048 MiB; forced to 32 MiB when `RLIMIT_AS` is at most 512 MiB or unreadable | Limit the brick cache for the native surface sampler. Address-space limits override explicit values. |
| `WF_ZARR_CACHE_MIB` | Positive decimal mebibytes; invalid or non-positive values are ignored. Default is one decoded Z-layer clamped between 64 MiB and min(512 MiB, usable memory divided by 8); capped at 8 MiB when `RLIMIT_AS` is at most 512 MiB or unreadable | Limit or expand the decoded Zarr chunk cache for `ArrayReader`. Address-space limits cap explicit values at 8 MiB. |
| `WF_REQUIRE_EXPLICIT_PLUGINS` | `1` enables the restriction | Require explicit, pinned solver plugins in a managed worker. |
| `WF_CONFINED_PLUGINS` | `1` enables confinement | Limit plugin lookup to approved paths in a managed worker. |
| `STUDIO_ENGINE_SURFACE_CUDA_SHA256` | 64 lowercase SHA-256 hex digits | Pin the surface CUDA library selected for a managed job. |
| `STUDIO_ENGINE_CUDSS_SHA256` | 64 lowercase SHA-256 hex digits | Pin the cuDSS library selected for a managed job. |
| `SPREZZATURA_CUDA_SOLVER` | Executable path | If the adjacent executable is unavailable, select a compatible external solver. An explicit solver path takes precedence. |

See [solver selection](field-dispatch.md), [the CPU team](../../engine/src/solvers/field_team.hpp) and [array sizing](../../engine/src/workflow/arrays.cpp).

## Prediction and inference

| Name | Values and default | When to set it |
| --- | --- | --- |
| `SPREZZATURA_PROVIDER` | Trusted executable path | For stream commands, an explicit provider takes precedence. Otherwise the command can discover the installed worker. |
| `SPREZZATURA_NN_CHECKPOINT_SHA256` | Trusted SHA-256 digest, 64 lowercase hex digits | Pin the intended checkpoint when the worker requires an explicit digest. Never substitute an unverified hash. |
| `SPREZZATURA_NN_PRECISION` | `fp32` on CPU, `bf16` on CUDA by default | For winding inference, compare FP32 with BF16 on compatible hardware. Fibre inference takes precision from the protocol. Automatic CUDA selection can fall back to FP32. |
| `SPREZZATURA_NN_PRECISION_PROFILE` | Profile path, normally unset | Select a validated model profile. Do not set a global profile for the private inference queue. |
| `SPREZZATURA_NN_SURFACE_INPUT` | WSM v3 requires `zscore_nonzero`. Other supported inputs use `scaled` by default or `raw` | Match the checkpoint normalization. Changing it can change the output. |
| `SPREZZATURA_NN_LAYOUT` | `first` by default or `last` | Compare channel layouts on the same model and device. |
| `SPREZZATURA_NN_THREADS` | 1–256. Default hardware count within 1–32 | Limit each CPU worker when several run at once. |
| `SPREZZATURA_NN_CPU_CONV` | Automatic by default. `direct` disables the packed path | Use direct convolution as a CPU comparison. |
| `SPREZZATURA_NN_ATTENTION_MIB` | 1–4096 MiB, default 1024 | Decrease the attention score buffer if a chunk exceeds memory. |
| `SPREZZATURA_NN_ADAPTIVE` | `0` or `1` | Set 0 for a fixed comparison. A stream can enable adaptive selection when unset. |
| `SPREZZATURA_NN_PROFILE` | `1` enables timing, normally off | Enable for profiling. Disable for a timing comparison without diagnostic overhead. |
| `SPREZZATURA_NN_GRAD_FP32` | `1` enables the FP32 gradient path | Select for a precision comparison on supported models. |
| `SPREZZATURA_NN_ALGORITHMS` | Default selection, `heuristic` or `shared` | Compare algorithm selection costs. Sharing applies to BF16. |
| `SPREZZATURA_NN_POINTWISE` | Default GEMM selection or `cudnn` | Select cuDNN for a pointwise convolution comparison. |
| `SPREZZATURA_NN_TF32` | `0` disables TF32, otherwise enabled | Disable to compare floating point behavior on a supported GPU. |
| `SPREZZATURA_NN_CUDNN_GRAPH` | `0` disables the graph path, otherwise enabled | Disable to isolate a cuDNN graph problem. |
| `SPREZZATURA_NN_LT_BIAS` | `0` disables the bias path, otherwise enabled | Disable to isolate a GPU matrix operation problem. |

Check [model constraints](../guides/field/native-networks.md), [worker settings](../../engine/src/nn/serve.cpp) and [CUDA settings](../../engine/src/nn/cuda.cu).
The tuning switches can select different numerical paths. Compare the results on the same input.

## Monitoring

These values apply to [native events](../guides/operations/native-events.md).
Zero disables an individual stall, idle, disk, memory or residual threshold.
The heartbeat interval must stay positive.

| Name | Values and default | When to set it |
| --- | --- | --- |
| `SPREZZATURA_EVENTS` | Nonempty log path or `off`. Default `DIR.events.jsonl` | Set a separate private path for each job. Use the same path with `logs --log`. |
| `SPREZZATURA_WATCHDOG` | `warn` by default, `stop` or `off` | Start with warnings. To request a pause, choose stop. |
| `SPREZZATURA_HEARTBEAT_SECONDS` | 0.01–86400 s, default 30 | Increase for long jobs when log volume is excessive. |
| `SPREZZATURA_STALL_SECONDS` | 0–31536000 s, default 900 | Allow for the longest normal interval without progress. |
| `SPREZZATURA_GPU_IDLE_SECONDS` | 0–31536000 s, default 600 | Allow for CPU preparation before you interpret GPU inactivity. |
| `SPREZZATURA_DISK_FREE_MIN` | 0–1, default 0.10 | Reserve free space for outputs and checkpoints. |
| `SPREZZATURA_MEMORY_USED_MAX` | 0–1, default 0.90 | Lower the used fraction threshold on a shared host. |
| `SPREZZATURA_RESIDUAL_RISING` | Count 0–1000000, default 5 | Inspect repeated increases before you change the solver. |
| `SPREZZATURA_NVML` | Library path, default `libnvidia-ml.so.1` | Select an installed NVIDIA monitor library for GPU telemetry. |
| `SPREZZATURA_LOG_LEVEL` | Default `INFO` | Set the minimum structured log severity. Use DEBUG for diagnosis. |
| `SPREZZATURA_LOG_STDERR` | Default `OFF` | Mirror records at or above the selected threshold to the terminal. |
| `SPREZZATURA_LOG_FILE` | `off` by default, `auto` or a path | Use auto for a text mirror at `DIR.log`. |

Severity names ignore case. Use `DEBUG`, `INFO`, `WARN`, `ERROR`, `CRITICAL` or `OFF`.
The [event reader](../../engine/src/workflow/events.cpp) also accepts `WARNING`, `FATAL` and `NONE` for WARN, CRITICAL and OFF.

## Remote access and worker policy

| Name | Values and default | When to set it |
| --- | --- | --- |
| `HF_TOKEN` | Private access token | Only for authorized downloads that need authentication. |
| `HUGGING_FACE_HUB_TOKEN` | Private access token | Fallback if HF_TOKEN is absent or empty. |
| `SPREZZATURA_STUDIO_URL` | HTTPS base URL or literal HTTP loopback | Supply only the origin or append `/mcp`. Limit each MCP request to 4 MiB. |
| `SPREZZATURA_STUDIO_TOKEN` | Private bearer token | Required over HTTPS. Omit the development user. |
| `SPREZZATURA_STUDIO_USER` | Development user name | Only for HTTP on `127.0.0.1` or `[::1]`. Omit the token. |
| `SPREZZATURA_STUDIO_CA_BUNDLE` | CA file path | Supply an approved CA bundle when the default trust store is insufficient. |
| `STUDIO_ENGINE_PROVIDER_SHA256` | SHA-256 of the trusted executable | Pin the worker outside the queue before you enable queued inference. |
| `STUDIO_ENGINE_CHECKPOINTS` | JSON array of lowercase SHA-256 strings | List only approved checkpoints. An empty list does not enable inference. |
| `STUDIO_ENGINE_INFERENCE_CUDA` | `1` requests CUDA, otherwise off | Enable only with approved checkpoints and visible hardware. |
| `STUDIO_ENGINE_ONLINE_FETCH` | `1` permits online fetch with build support, otherwise off | Leave off for local inputs. |
| `WF_TEST_ALLOW_LOOPBACK_HTTP` | Set `1` for local test servers only. Off by default | Permit HTTP loopback fetches in controlled local tests. Never enable in shared deployments. |
| `STUDIO_ENGINE_CUDA_SHA256` | SHA-256 of the field library | Pin the library selected by WF_CUDA_LIBRARY for the queue. |

See [the remote client](../../apps/native/remote.cpp) and [worker verification](native-worker.md).
The supervisor owns the queue policy. Never place credentials in a recipe or notebook.
For Studio API, scheduler, worker, preview, and adapter settings, see [Studio environment variables](../../studio/docs/ENVIRONMENT.md).
