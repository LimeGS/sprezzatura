"""Compatibility entry point using the sampler from this checkout."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

# An older installed SDK can have the same development version but no
# sampling module. Bind the historical command to its own source revision.
_source = (
    Path(__file__).resolve().parents[1]
    / "python/sprezzatura/src/sprezzatura/sampling.py"
)
if _source.is_file():
    spec = spec_from_file_location("_sprezzatura_checkout_sampling", _source)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load sampler from {_source}")
    sampling = module_from_spec(spec)
    spec.loader.exec_module(sampling)
else:
    from sprezzatura import sampling

if __name__ == "__main__":
    sampling.main()
else:
    # Existing callers patch crop callbacks on the imported module itself.
    sys.modules[__name__] = sampling
