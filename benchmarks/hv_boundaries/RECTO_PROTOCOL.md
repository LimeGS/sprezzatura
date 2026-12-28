# Recto alignment protocol

Compare with CPU Surface Nets and lock_mesh_to_sheet at c31b206, recto mode,
CT and the original cropped traces. Use the half-integer level nearest the
median of each overlapping WSM block. Keep local patches separate. Use the
pre-lock unit normal along increasing W as the common depth axis. No angular
unwrapping, pixel refinement, ink labels or production output changes.

Train only on the ten pilot crops. Reserve the same eight evaluation crops
for paired reporting. These are previously inspected regions. No score
selection on these crops. Retain the 41 visual cases as qualitative evidence
only. They have no anatomical depth labels.

Use the material band nearest the original seed by center within three voxels.
Require a complete visible run with a gap on both sides. Evaluate its inward
edge by local half contrast and check sensitivity with the fixed 80 crossing.
The increasing-W sign is assumed. Report yield, absolute depth error, bias,
P95, hits within one voxel, coverage by crop, and geometric regressions.
Compare to a constant offset fitted only on pilot. Report a change in reference
error separately from accuracy on the physical recto.

- E5 closes visible gaps in measured profiles, retains the known target
  position and adds blur and noise. Compare with training on open profiles only.
- E6 learns ordered recto, H, V and verso positions and variable thickness.
  Use real CT for the main evaluation. Keep simulated contact errors separate.
- E4 uses a local CT edge. E7 adds contiguous trace evidence and mesh adjacency.
  E8 fits an intensity model to the CT. Evaluate each on the same vertices.
- Reject invalid geometry and nonfinite estimates. Check synthetic registration,
  ordered layers, split isolation, trace interruptions, fit behavior, unsupported
  vertices and reproducibility. Do not enable automatic splits or update defaults.
