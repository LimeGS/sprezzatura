# 09 · Review the candidate on the original CT

Use this suggested research procedure to record physical observations.
The software leaves `physical_review` as `unassessed`. This procedure grants no production qualification.

## Inputs and outputs

Use an original registered CT, the complete candidate product and its verification reports.
Keep a separate review record in the private data workspace.
Leave the machine receipts unchanged.

## How it works

![The paths reach a contact. A trace can change bands there without a clear change in intensity.](../assets/pipeline/review.svg)

The paths reach a contact. A trace can change bands there without a clear change in intensity.

[Enlarge the diagram](../assets/pipeline/review.svg) · [Test step 09](../notebooks/patch.ipynb)

**Related notebooks** · [Whole scroll](../../notebooks/00_end_to_end/01_full_scroll_pipeline.ipynb) · [Extract and audit](../../notebooks/03_surfaces/01_extract_and_audit_from_drive.ipynb)

### Real CT example

The notebook maps row 42 and column 38 back to the rectified volume. The CT interpolation gives an intensity of approximately 84.84.
A deliberate change of two depth samples gives approximately 115.23.
The crop cannot establish physical identity in the roll.

[Replay step 09 on PHerc0139](../notebooks/real-ct.ipynb) · [Show private figures](../notebooks/README.md#replay-a-real-crop)

<div data-ct-stage="review"></div>

### Method

A reconstruction can satisfy its equations and still cross from one sheet to another.
At a contact, the wrong layer can have a similar intensity and orientation.
The [technical checks](verification.md#how-it-works) can reproduce the same error if the field already follows that layer.

Start at a point where the sheets are distinct. Trace the same material toward the contact on successive CT sections.
Compare that path with the positions of adjacent pixels in the flat image.
Repeat from the other side of the contact. If the paths cannot establish continuity, mark the region as unresolved.

### Worked example

Return to the [middle sample](rendering.md#worked-example) with intensity 70.
Suppose the output origin is `(10, 20, 30)` µm and the output voxel size is 2 µm.
At a covered pixel the three coordinate files give `(8.5, 4.5, 12.5)`.

```text
physical XYZ = (10, 20, 30) + 2 × (8.5, 4.5, 12.5) = (27, 29, 55) µm
full CT ZYX  = [(55 − 30) / 5, (29 − 20) / 3, (27 − 10) / 2] = [5, 3, 8.5]
```

The output voxel size differs from the CT spacing on Y and Z.
The calculation locates the pixel in the original volume. It cannot identify a sheet from the value 70 alone.
On a real scan, record the extent of the trace and the first point where the evidence becomes ambiguous.

## Procedure

1. Identify the candidate by run, level or turn, side, product digest and acquisition.
2. Before you examine the flat image, select the review locations. Include boundaries, holes, seams, folds and close contacts.
3. Examine the geometry mask at each selected pixel.
4. If the mask is zero, record an unmapped location. Skip the `-1` fill coordinates. Examine nearby supported pixels.
5. For mask value 255, convert XYZ to a physical position with the [TIFXYZ metadata](../ref/native-render.md).
6. Locate that position on registered CT sections.
7. Follow the material across adjacent sections.
8. Examine the individual masks for nearby depth samples.
9. Compare the candidate with valid samples on both sides.
10. Trace a continuous path through each suspected contact. Look for a jump to a neighbouring sheet.
11. Record excluded and unresolved regions separately from observed agreement.

### Locate a pixel without a new solve

Start with a verified product. The file check `sprezzatura verify-tifxyz --source result/render/data/tifxyz` uses the [plane output](README.md#compare-the-output-with-the-calculation).
There is no command flag for physical acceptance.

| Metadata in `meta.json` | Use |
| --- | --- |
| `output_origin_xyz_um` | Add this XYZ origin after you multiply the coordinate planes by `voxel_um`. |
| `voxel_um` | Scalar length in µm per output voxel. The native writer uses the smallest CT spacing. |
| `ct_origin_xyz_um`, `ct_spacing_xyz_um` | Subtract the CT origin from the physical point. Divide by the spacing on each axis. Reverse XYZ for array indexing. |
| `depth_offsets_um` | For a layer, add its signed distance times the unit normal to the physical point before conversion to CT indices. |

In the private viewer, select row 42 and column 38.
Compare the zero-offset intensity with the CT interpolation.
In the failure example, the displacement is along CT depth. A shift along the surface normal can have a different direction.

## Variants

For spiral seams, examine both sides of the cut in the CT and compare the expected neighbouring turn.
For a region bridged across absent observations, examine independent evidence wherever available.
If the only supporting fibres already constrained the solution, disclose that dependence.

## Check and recover

Record these items for each region that you examine.

| Record | Include |
| --- | --- |
| Identity | Reviewer, date, acquisition, product, revision and calibrated frame |
| Selection | Sampling method, inspected extent, missing coverage and masks |
| Observation | CT section or private image reference, fibre continuity, competing layer and visible defect |
| Decision | Scope of agreement, suspected mismatch or unresolved correspondence |
| Follow-up | Additional evidence needed, proposed correction and independent recheck |

If the correspondence is ambiguous, leave the region unresolved.
For a suspected mismatch, return to the earliest affected stage.
Keep the initial product for comparison. Repeat the technical checks on any replacement.

See the [real crop and pilot limits](../tutorials/native-real-crop.md), [scientific validation](../science/validation.md)
and [troubleshooting manual](../troubleshooting/README.md).

**Next** · Keep the review with the private experiment record. Report only conclusions within the inspected scope.
