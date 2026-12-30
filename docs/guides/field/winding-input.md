# Compare Winding input scales on the same CT

Historical study. The native worker rejects the archived checkpoint below.
The reported comparison applies only to the recorded model and data.

Keep the default `scaled` until labelled surfaces and a matching checkpoint
establish which scale to use. Both paths consume the same unsigned CT bytes.
For a sample x, window mean m and sample standard deviation s, they compute
`(x - m) / max(s, floor)`. The floor is 255 for `scaled` and 1 for `raw`.

The [published inference code](https://github.com/ScrollPrize/villa/blob/3f7e0de539003b2391d99851cb9a84391cb2dbb9/vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_surface/infer_volume.py#L165)
divides by 255 before [standardisation](https://github.com/ScrollPrize/villa/blob/3f7e0de539003b2391d99851cb9a84391cb2dbb9/vesuvius/src/vesuvius/neural_tracing/winding_models/atlas_winding/atlas_mini_h.py#L144-L147).
Training uses the byte range. The floor makes the two transformations differ.

On 16 December 2026 the [published snapshot](https://huggingface.co/scrollprize/winding_surface_model_v2/tree/00375ee93f5c7dfdfb1274057b82720e3c5ca010)
contained the same `wsm_v2_ckpt_025000.pt` as the pinned worker.
The CPU study below keeps the weights and BF16 arithmetic fixed. The
[study record](../../../records/evidence/winding-input.json) gives hashes,
origins, validation errors and all diagnostic controls. CT and weights stay
outside Git. Observe the [scan terms](https://dl.ash2txt.org/LICENSE.txt).

## Reproduce a paired run

Build the [native workers](native-networks.md) with workflow and neural
support. Build the [offline tools](native-precision.md#build-the-offline-tools) from the repository root. Use a
new output directory for each experiment. For the 32³ diagnostic, use the decoded 128³ Scroll1A chunk `42/25/26` in [the CPU pilot](native-quant-bench.md#cpu-pilot-on-phercparis4).
Take the central 32 samples on each axis.
Save the bytes in contiguous ZYX order as `/tmp/42-32.raw`.

```sh
build=build/cpp
cmake --build "$build" --target sprezzatura sprezzatura-nn-quant
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Iengine/include \
  tests/integration/winding_uv_probe.cpp \
  "$build/engine/src/workflow/libwf_workflow.a" "$build/libwf_cpu.a" \
  -lcrypto -lz -ldl -pthread -o /tmp/winding_uv_probe
"$SPREZZATURA_QUANT_OFFLINE" surface --binary "$build/sprezzatura-nn-quant" \
  --checkpoint wsm_v2_ckpt_025000.pt --side 32 --spacing-um 7.91 \
  --cube /tmp/42-32.raw --output /tmp/winding-ablation \
  --coordinator "$build/sprezzatura" --plan tests/fixtures/winding-input-plan.json \
  --uv-probe /tmp/winding_uv_probe --ablate --split-phase
```

For a maps-only comparison, omit the last two lines of options. For the
context control, supply the central 64³ bytes and use `--side 64 --center-side 32`
without the two ablation flags. For the SLIM control, set
`recipe.surface.flattening` to `slim` in a copy of the plan. The probe
supports the LSCM seed and default CPU SLIM settings.

It reads the extracted
OBJ, checks its p95 against the native gate and reports per-component
distortion. It cannot issue a receipt. A completed diagnostic writes
`comparison.json` even if a reconstruction failed. Only `verified` means
both native run and verify succeeded.

## Input scale at fixed BF16

The support threshold is 0.2. Dice measures support agreement. The spacing
estimate is the median of voxel pitch divided by the magnitude of the phase
gradient in turns per voxel. Both estimates use the same interior centers
with common support and nonzero gradients. The phase error in the record
uses unaligned phase on all common support. These measures have no ground
truth for wrap width or circular correlation.

| Scroll1A window | Side | Support change with raw | Dice | Scaled spacing (µm) | Raw spacing (µm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 158 | 32 | +6.01% | 0.8884 | 97.86 | 175.67 |
| 221 | 32 | +9.39% | 0.9207 | 305.73 | 201.84 |
| 222 | 32 | +10.95% | 0.9167 | 83.18 | 60.83 |
| 221 | 64 | +30.62% | 0.7623 | 150.18 | 132.17 |
| 223 | 96 | +7.73% | 0.8655 | 811.13 | 189.48 |
| 221 | 192 | +10.48% | 0.8656 | 320.96 | 314.71 |

The five smaller scaled maps matched the earlier BF16 reference byte for
byte. Several crops share a center. Treat the rows as paired observations
on a single volume. Spacing can move in either direction across crops.

The central 32³ bytes of window 221 stayed constant.
The raw spacing change was −33.98% with a 32³ input, −8.56% with a 64³ input and −3.50% with
a 192³ input. Support Dice rose from 0.9207 to 0.9356 and 0.9612 on those
same centers. Across the full 192³ input, raw raised the supported count
from 1,116,077 to 1,233,034. The spacing estimate decreased by 1.95%.
A constant 20% correction is unsupported by these data.

## Why the level 4 UV check fails

This separate single-tile plan uses sign −1 and the earlier scaled BF16
smoke level. Both PCG solves converged, in 615 and 620 iterations. The
observed sample count above level 4 rose from 22 to 109. LSCM measured
0.063% p95 distortion on 40 scaled faces and 11.467% on 428 raw faces.

The unchanged limit is 2%. One 84-face component touching Y = 0 and Z = 31
accounted for 82 of the 83 faces above the limit. Its p95 was 31.00%.
The largest component had 324 faces and p95 of 1.62%. CPU SLIM still failed
on the full raw mesh at 4.11%. All components remained in the check.

The three bits in `reconstructions` select band, phase and normal axis,
respectively. Zero selects scaled and one selects raw. All four cases with
raw phase failed UV. Swapping phase alone also changes its gradient and
the signs chosen for the normal axes. To isolate those effects,
`phase_ablations` swaps scalar phase, explicit gradient and oriented normal
after tile reduction. Each prefix fixes the band and normal axes.

| Fields taken from the raw-phase tile | Scaled band and axes, p95 | Raw band and axes, p95 |
| --- | ---: | ---: |
| None | 0.063% | <0.001% (two faces) |
| Normal orientation only | 0.156% | 0.090% |
| Gradient only | 2.247% | 9.179% |
| Gradient and orientation | 3.308% | 11.467% |

Each scalar-only toggle preserved both field and mesh hashes across all
eight pairs. With an explicit gradient g, oriented unit normal n and band
probability p, [assembly](../../../engine/src/workflow/observations.cpp)
uses `(1-p)g + p max(0,g·n)n` before weighting and sign. The gradient change
alone produces rejection on this fixture. The normal sign modulates the
effect. This result is specific to fixed-sign, single-tile assembly.
The mixed controls isolate dependencies and are unsuitable for extraction.

With 16 voxels of real CT context on each side, the exact same central
bytes yielded observed fields of [−1.787, 0.481] and [−2.337, 1.024].
Neither reached level 4. A fixed numerical level cannot establish physical
sheet identity here. Use registered sheets across overlapping windows and
independent labels before you change the defaults.

## Repeat the precision search

Use the four central 32³ crops listed in the study record with the
[profile manifest format](native-precision.md). Keep calibration, search
and validation disjoint. Run each scale and format in a separate directory.

```sh
for scale in scaled raw; do
  for format in fp8 nvfp4; do
    SPREZZATURA_NN_THREADS=2 "$SPREZZATURA_QUANT_OFFLINE" pipeline run \
      --model winding --binary build/cpp/sprezzatura-nn-quant \
      --checkpoint wsm_v2_ckpt_025000.pt --dataset /tmp/ct/manifest.json \
      --surface-input "$scale" --formats "$format" --objective speed-quality \
      --sensitivity-budget 0 --budget 18 --output "/tmp/study-$scale-$format"
  done
done
```

Each search tried 18 weight and activation policies against its own BF16
reference. Only one raw FP8 policy passed search. The driver also measured
the best rejected policy in each other search for diagnosis. All four
selected policies exceeded the 0.1% interior level-change limit on at least
one validation crop.

On window 221 the FP8 counts were 2/1161 scaled and
3/1311 raw. NVFP4 gave 2/1161 scaled and 2/1311 raw, with additional failures
on window 222. The two validation crops have already informed earlier
experiments. Reserve new data for qualification. There is no accepted
profile or measured CUDA speedup from this trial.
