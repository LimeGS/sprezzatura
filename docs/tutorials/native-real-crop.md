# Replay a real CT crop

Use [the private crop test](../../tests/scripts/native-real-crop.sh) to compare field,
mesh, flattening and render results for one rectified CT patch. The test
does not assess a complete roll, face identity, or ink accuracy.

Use the [CT notebook](../notebooks/README.md#replay-a-real-crop) for the measured maps and deliberate errors.
It calls the CPU test below. A separate WSM v3 run uses the same CT.

## Data and calibration

Credit the Vesuvius Challenge open data contributors and ScrollPrize/villa.
Read the [source metadata](https://github.com/ScrollPrize/villa/blob/2546c088cca73607fcbfd2a657177c39524183cf/vesuvius/tests/ink_detection/fixtures/ink_roi_case.json)
and the [data license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt)
before use. Keep the CT and all products private. Do not commit the archive.

The test reads only `ct.npy` from the pinned
[ink ROI fixture](https://github.com/ScrollPrize/villa/blob/2546c088cca73607fcbfd2a657177c39524183cf/vesuvius/tests/ink_detection/fixtures/ink_roi_case.npz).
The source is PHerc0139, segment 20260317000000-w035_2026031718,
scan 20250728140407, 113 keV, surface volume level 0. The ZYX shape
is 17 × 80 × 80. The fixture selects depths 6 through 22. The test uses
a local zero origin, isotropic 9.362 µm sampling and unit field step.

The axis convention and level 0.5 are regression settings. Do not use
them for registration to the original scroll.

## Run on Linux

Build the standalone C++ CLI and SDK. Use a Release build with
`WF_WORKFLOW=ON`. Use a new output directory outside the checkout.

The script needs Bash, a C++20 compiler, curl for the public download,
unzip, OpenSSL, zlib and GNU core utilities. It checks the archive and
CT member SHA-256 before use. For an offline run set `WF_CT_FIXTURE`
to a local copy of the same archive. The script sets the CLI search
path to an empty location. It needs no Python interpreter.

```sh
bash tests/scripts/native-real-crop.sh build /tmp/pherc0139-cpu 0
```

For a GPU run, reserve idle devices first. Set `CUDA_VISIBLE_DEVICES`
to the selected device UUIDs. If the trusted FP64 solver is outside the build
directory, supply it with `WF_CUDA_LIBRARY`. Select 1 for a single
card or 2 for two cards. The script leaves device selection and occupancy
checks to the caller.

```sh
bash tests/scripts/native-real-crop.sh build /tmp/pherc0139-dual 2
```

## Read the results

- All modes prepare raw intensity samples from the rectified patch.
  Each mode pauses at sweep zero and resumes to complete one CPU solve.
  It extracts the mesh, flattens it with LSCM and samples three layers.

  It verifies TIFXYZ and reopens the result. Expect 64,085 observed nodes, 21,845 mesh vertices, 42,774
  faces and 4,800 covered pixels.
  The layer counts are 4,453, 4,800 and 4,796.
- The projection audit checks the delivered coordinates against the field,
  support and source CT. The regression bounds are 0.003 field steps of
  error and 1.03 maximum stretch. Every covered vertex needs support.
  On this input one triangle center has an unsupported interpolation
  corner.

    The test allows that one center. Keep this count visible in
    reports. These limits apply only to this crop.
- GPU modes also run the complete pipeline on visible CUDA ordinal 0.
  Both runs need global convergence. They must agree on mask and counts.
  The largest absolute field difference is limited to 1e-6. The largest
  covered XYZ component difference is limited to 0.01 µm.
- Mode 2 adds a separate **partial** solve. It partitions the patch into
  nine windows, pauses after one sweep and checks the second sweep
  against CPU. The same field tolerance applies. The second sweep does
  not converge. This case tests parallel ordering and recovery only.
  It does not publish a surface.

The final `REAL_CROP_PASS` record applies to the selected mode.
`physical_review` remains `unassessed`. Record the executable,
backend hashes and device identities separately. Keep only numerical
receipts in CI.

## Prepare a separate Paris4 winding pilot

Use a private directory outside Git. Keep CT, labels, coordinates, weights,
plans and images there. Read the [Spiral data terms](https://dl.ash2txt.org/LICENSE.txt)
and [ScrollPrize coordinate conventions](https://github.com/ScrollPrize/villa/blob/066e192acc50915847102196209f1b9a5c7d4d71/scrollprize.org/static/data/datasets/spiral-input-PHercParis4-README.md).
Reserve PHerc0139 for later evaluation with frozen settings. The rectified
patch above tests the pipeline only.

1. Select the ESRF scan `20260411134726`. Its L2 spacing is 9.6 µm.
   Keep winding points and the axis in XYZ L2 indices. Convert L0 fibre
   samples with the [voxel center rule](../guides/models/fibre-quality.md).
   Keep files without an explicit frame separate. Do not mix acquisitions.
2. Count absolute, relative and same-wrap points separately in 128³ cells.
   Count each fibre once per cell. Rank 512³ crops on the cell lattice.

    For the first crop, exclude a 24-sample border and maximize the product
    of the three point counts. Require distinct labels within each relative
    collection and distinct positions within each same-wrap collection.
    Record collection counts as well. Dense samples from one curve are correlated.
3. Assign whole regions and collections before solving. Exclude related
   fibres, patches and ancestor products across partitions. Examine model
   training provenance before you claim an independent test.
4. If you use absolute window indices, keep the full L2 Zarr shape.
   Inventory each required chunk by path, size and SHA-256. A missing
   chunk can decode as zero. If a required file is missing, stop.
5. Use the [WSM v3 pin](../guides/field/native-networks.md#winding-surface-v3)
   with the [winding stream](../guides/field/native-winding.md). In the plan,
   start 192³ windows at offsets 0, 160 and 320 from the crop start along
   each ZYX axis. The 27 windows overlap by 32 samples.

    Use the level
    origin in the plan. At ratio 4 the output grid is 128³ with 38.4 µm
    spacing. Its XYZ origin is the level origin plus 9.6 µm times the XYZ
    crop start. The last node is at sample offset 508 on each axis.
6. Require `READY`. Repeat the command with the same inputs and require
   27 retained windows and zero new predictions. Examine the provider,
   checkpoint, device, precision and normalization in `winding_receipt.json`.
   Bind its `manifest_sha256` to the [field recipe](../guides/field/native-winding-import.md).
   Start with resident CPU FP64 Jacobi PCG, `rtol` 1e-10 and a budget of
   4,000 iterations. Keep `sheet_step` at one nominal turn for this pilot.

```sh
sprezzatura plan --config field.json
sprezzatura field --config field.json --output solve
sprezzatura verify --output solve --chunk 32
```

Require a complete field, solver and verification convergence,
`streamed.global_converged`, positive observed support and zero anchor
error. Keep the residual, right-hand-side norm, mask and overlap diagnostics.
Treat each local solve as a separate gauge. Before you evaluate absolute turns, use independent calibration to find the sign and offset.

Then connect the field to the evaluation region. Report coverage, signed
relative errors, same-wrap drift by distance, seam jumps and CT alignment
separately. Review folds and sheet contacts on registered CT sections.
If these measurements are unavailable, keep physical review open.
