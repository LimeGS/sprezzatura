# Python signatures

Use the [developer guide](../developers/python.md) to select a handle and install its matching library.
The [site build](../api.md#build-the-documentation-site) reads definitions from the
[SDK source](../../python/sprezzatura/src/sprezzatura) without importing the package or loading a native library.

The index covers public function and class definitions. Examine the source for constants and type aliases.
A declaration can describe an internal implementation detail even when its name is visible.

Use the [SDK contracts](../specs/sdk.md) for supported behavior and compatibility.
Class pages list declared methods and annotated fields. Consult the source for inherited members,
generated constructors and decorators. The command pages use the [same catalogue](commands.md) as the CLI.

For optional GPU surface bindings, see `sprezzatura.surface_cuda` in the [workflow SDK](workflow-sdk.md#python) and [surface_cuda.h](../../engine/include/wf/surface_cuda.h).
Set `WF_SURFACE_CUDA_LIBRARY` or pass `library=` to load `libwf_surface_cuda.so`.
