# Dense follow-up protocol

Baseline 48e59ef. Exploratory analysis on the same 10+8 crops. The eight
evaluation crops were seen during the previous trace study. Freeze settings
before reading dense results. Keep all 1,104 original records. Do not train on
these regions or adjust thresholds after looking at the outcomes.

1. Use the pinned AFV V2 network in CPU float32 on each original 128³ cube.
   Retain softmax channels 1 (V) and 2 (H), excluding the intersection class.
   Run the baseline profile detector without changing its thresholds. Compare
   both orders, distinct CT gap coverage at ±2 samples, sign controls and
   sensitivity to excluding the outer 16 voxels. Count overlapping rays.
2. Recover every V to H event with zero dark samples at threshold 80 from the
   sparse evaluation. Check the raw CT directly. Use a second local CT test
   on tangential flanks, independent of the dense scores. Require a bounded
   low run of at least two samples with three bright samples on each side.
   Use nearby midpoints within three voxels. Seek opposing support along at
   least two of four axes at radii 4, 6 and 8 voxels. Report incomplete windows,
   mixed evidence and missing support. Compare with H to V controls. Report
   dense matches separately. Cluster within two voxels for sensitivity.
3. Compare local surface reconstruction with CT anchors alone, plus signed
   V to H evidence, and with inverted order. Use the same 9 by 9 tangent
   grid, 2 voxel spacing and nearest observations within ±6 voxels. Exclude
   the central 3 by 3 samples from the fit. Use a smooth quadratic graph
   energy with CT weight 1, anatomy weight 0.5, edge weight 1 and zero
   displacement regularization 0.01. Evaluate at a fixed ray origin against
   the closest visible E0 gap within ±6 voxels. Use the same bilateral CT
   eligibility for every arm. Report paired MAE, tail error and per-crop
   effects. Apply all arms to the 1,104 events for descriptive comparison
   only. A predicted shift relative to an unlabelled contact is not an error.

A dark CT valley is a proxy. Local CT support cannot establish physical sheet
identity in fully fused material. Never authorize production splits or update
the production field from these measurements.
