# 0007. Optional two-level correction for prepared rows

The ordered pilot has a global row stream, an explicit gauge and stable sweep
boundaries. A long-wavelength error can persist for many sweeps. Before each
local sweep allow a trilinear correction on a smaller grid using the same
observations, including those spanning multiple blocks.

Cache the geometry of the transfer and rebuild the projected rows with the
current targets on each sweep. This keeps the existing PCG and anonymous
row storage paths usable and avoids a dense global operator. It costs an
additional pass and up to eight transfer entries per free node. For row
width m, at most 8m contributions are merged before computing the diagonal.
The capped iterative solve may differ from the legacy sparse factorization.
The fine objective guard accepts only a decrease after rounding.

Keep this method opt-in. The scale is part of the WFSCHWARZ2 generation
identity. An interrupted unpublished update restarts with the previous
fine field. Reverting requires a separate one-level session. No projection
state is persisted. Legacy formats, production defaults and the CUDA SLIM
exporter are unchanged.

Qualification still requires volume-scale evidence, near-singular support
policy, mixed-precision checkpoint comparisons and the other P07 checks.
