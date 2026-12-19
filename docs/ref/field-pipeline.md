# C++ field pipeline

The scientific field pipeline is provided by the native workflow. Use the
[prepared-row interface](native.md), the [scientific SDK](sdk.md), and the
[global sweeps guide](../guides/field/native-sweeps.md).

The former Python `winding-field` CLI adapter is retired. The native
executable, `libsprezzatura`, and the Python scientific handles execute the
same C++ recipe and receipt formats. The archive and rollback operations for
historical checkpoints are documented in the
[checkpoint migration guide](../guides/field/checkpoint-migration.md).

The [SDK workflow tests](../../python/sprezzatura/tests/workflow_sdk.py)
exercise preparation, resumed solving, verification, mesh extraction and the
scientific handles without a Python CLI installation.
