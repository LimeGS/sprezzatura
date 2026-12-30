# Inspect your first sheet on CPU

Use this exercise to test the local installation. Then learn how to read a flat image.
The synthetic input contains a repeating pattern of two bright samples and two dark samples. It contains no writing.

## Prepare a private workspace

Use Bash on Linux. Use the [installation steps](../tutorials/quick-start.md) through the build of `build/cpp/sprezzatura`.
A matching extracted CLI archive also works. Use its absolute executable path in place of the first line below.

Run these commands from the repository root. Keep this shell open.
The last command prints the working directory. To find the example later, keep that path.

```sh
exe="$PWD/build/cpp/sprezzatura"
work=$(mktemp -d)
printf '%s\n' "$work"
```

Temporary storage can expire. For ongoing work, select a private directory on persistent local storage before you start.

## Reconstruct and verify

Run one command at a time. Stop at the first unexpected result.

```sh
"$exe" demo --output "$work/scan"
"$exe" verify --output "$work/scan/run"
surface="$work/scan/run/render/data/tifxyz"
"$exe" verify-tifxyz --source "$surface"
```

| Command | Expected result for this exercise | Scope |
| --- | --- | --- |
| `demo` | `COMPLETE` | Created the CT, recipe and reconstruction |
| `verify` | `COMPLETE` | Rechecked the saved workflow |
| `verify-tifxyz` | `PASS` | Checked the exported package |

Make sure that each of the three commands exits with code zero. If a check fails, see [diagnostics](../troubleshooting/README.md).

## Read the flat image

1. Open `scan/run/render/data/tifxyz/layers/0001.tif` under the printed workspace path.
2. Use a viewer that accepts 32-bit floating-point TIFF files.
3. Make sure the image is 21 pixels wide and 20 pixels high.
4. Zoom in on the middle layer.
5. Compare it with `layers/0000.tif` and `layers/0002.tif`.

The middle layer samples the surface. The other two layers sample the CT at −1.5 µm and +1.5 µm along the normal.
These file numbers apply to this recipe. Another recipe can specify a different order.

## Repeat with a deliberate pause

Use the same shell. Leave the first result intact. The demo recipe uses a persistent CPU session.

```sh
"$exe" plan --config "$work/scan/recipe.json"
"$exe" run --config "$work/scan/recipe.json" --output "$work/replay" --iterations 0
"$exe" status --output "$work/replay"
```

Look for `PAUSED`. The zero budget saves the initial state on this example. Resume with the recipe budget.

```sh
"$exe" resume --output "$work/replay"
"$exe" verify --output "$work/replay"
```

Expect `COMPLETE`. If the run remains paused, read `reason` and `last_stage` before you [resume](monitor.md).

Next, [use the same CT in Studio](studio.md) or [run the planar audit](../guides/surfaces/native-surface-audit.md).
For the audit tutorial, use its own new directory and relative paths.
