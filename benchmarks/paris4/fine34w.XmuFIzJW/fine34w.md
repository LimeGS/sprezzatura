# Wider 10x10x0.14 mm crop at 34.56 um with second-order curvature

Symmetric +2.5 mm XY expansion of the verified 5x5 mm 34.56 um crop
(`x in [47,500, 57,500]`, `y in [27,500, 37,500]`, `z in z_mid +/- 2*34.56`,
5 Z-planes, ~432k nodes). Solved directly with CHOLMOD (`order = 2`,
`lambda = 1e-4`, `1e-10*lambda` floor), independent `long double` residual
`<= 1e-10`, train-only bounding box, 80/20 whole-parent CV with advancing-edge
nonpositive gating (`sign * du > 0`) and strict `strict_sup` vs `reg_fill`
stratification, plus read-only `held.bin` check. No WSM, CT or reserves in fit.
