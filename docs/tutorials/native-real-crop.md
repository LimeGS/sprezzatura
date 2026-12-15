# Replay a real CT crop

Use [the private crop test](../../tests/scripts/native-real-crop.sh) to compare field,
mesh, flattening and render results for one rectified CT patch. The test
does not assess a complete roll, face identity, or ink accuracy.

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
to the selected device UUIDs. Use `WF_CUDA_LIBRARY` to supply the trusted
FP64 solver if it is outside the build directory. Select 1 for a single
card or 2 for two cards. The script leaves device selection and occupancy
checks to the caller.

```sh
bash tests/scripts/native-real-crop.sh build /tmp/pherc0139-dual 2
```

## Read the results

- All modes prepare the raw intensity samples from the rectified patch,
  pause at sweep zero, resume, complete one CPU solve, extract the mesh,
  flatten it with LSCM, sample three layers, verify TIFXYZ and reopen
  the result. Expect 64,085 observed nodes, 21,845 mesh vertices, 42,774
  faces, 4,800 covered pixels and layer counts 4,453, 4,800 and 4,796.
- The projection audit checks the delivered coordinates against the field,
  support and source CT. The regression bounds are 0.003 field steps of
  error and 1.03 maximum stretch. Every covered vertex needs support.
  On this input one triangle centre has an unsupported interpolation
  corner. The test allows that one centre. Keep this count visible in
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
backend hashes and device identities separately. Retain only numerical
receipts in CI.
