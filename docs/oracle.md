# Exact CPU pilot

From the repository root, use Python 3.12. The tests and native comparison use the standard library. The optional original core comparison needs its own environment with CPU PyTorch, NumPy and SciPy and an unmodified checkout at tree `cf323dfb88c853c37ab8455d35453526a6cca561`. The eager result omits the kernel key in that tree. The command checks imported paths and prints the actual commit and versions.

```sh
python -m unittest discover -s tests -p 'oracle*.py'
python tools/oracle.py --core ../winding-field --native build/sprezzatura-native
```

Select one fixture with `--case ramp`, `--case coupled` or `--case constant`. Omit either implementation to test the other independently. With neither argument the command checks the fixtures and labels solver execution NOT_RUN. Any failed comparison exits nonzero. The exact fixture manifests and inputs under `fixtures/oracle` are read only by the tool. Review any modification against the original fixture commit independently. Never regenerate after a discrepancy.

Each full-support ZYX grid has shape 2 × 2 × 3, with XYZ spacing (2, 3, 5) µm and weight 1 + x + 2y + z at index (z,y,x). The unit is turns. Row targets are the physical gradient times the corresponding step. The ramp starts at 1.25 turns. The coupled case fixes the far corner to −1.75 turns and adds three cross-plane pair rows of weight 2.5 including a repeated pair. The zero-gradient constant case exercises a zero RHS and cannot establish layer separation. These are global Jacobi PCG tests only. They cover no block, codec, model, CT or physical validation claims.

The checker assembles the reduced normal matrix A and RHS b independently with exact rational arithmetic, eliminates hard anchors and solves by Gauss-Jordan elimination. It tests all nodes, exact anchors and a residual limit of 1e-12 on the free equations, normalized by ‖b‖₂ or 1 for zero RHS. From e = A⁻¹r the pointwise limit is ‖A⁻¹‖∞ × 1e-12 × (‖b‖₂ or 1). Relative field tolerance is zero. Both implementations face that same exact solution, with their mutual maximum difference reported separately. Percentiles use nearest rank. The native energy receipt is checked to 1e-12 relative or 1e-20 absolute near a zero-energy optimum. Norms and output statistics are rounded to binary64. This is a regression test, not a formal certificate.

The native run uses temporary copies of the prepared files. The evidence distinguishes input bytes from canonical problem hashes. The verifier decodes the published WFPCG1 field independently and checks its SHA-256 and agreement with the receipt. For both nonconstant cases it compares the complete checkpoint bytes after one iteration plus 99 more allowed iterations against one continuous budget of 100. The case manifest fixes full support and units by construction. WFROWS1 cannot express partial masks. No checkpoint is retained outside the temporary work directory.
