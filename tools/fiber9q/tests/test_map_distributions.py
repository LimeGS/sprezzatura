"""Check independent histogram normalization, shared axis inputs, and PNG output."""

import numpy as np
import pytest
from fiber9q.tracing import map_distributions as distributions


def _stats():
    stats = {}
    rng = np.random.default_rng(913)
    for i, model in enumerate(("b3_6000", "b3_10000", "v2", "qual")):
        sites = rng.normal(1.1 + 0.25 * i, 1.3 + i, size=40000)
        volume = np.r_[sites, rng.normal(-3, 1.75 + i, size=180000)]
        items = []
        for t in (0.25, 0.35, 0.5, 0.75, 1.0):
            row = {"temperature": t}
            for key, z in (("histogram", volume), ("human_histogram", sites)):
                h, _ = np.histogram(1 / (1 + np.exp(-z / t)), range=(0, 1), bins=100)
                row[key] = h.tolist()
            items.append(row)
        stats[model] = {"temperatures": items}
    return stats


def test_curve_normalization():
    counts = [3] + [0] * 98 + [1]
    shares = distributions._shares(counts)
    assert shares[0] == 75 and shares[-1] == 25
    assert np.isnan(shares[1:-1]).all()
    with pytest.raises(ValueError):
        distributions._shares([0] * 100)


def test_temperature_grid(tmp_path):
    stats = _stats()
    stats["v2"]["temperatures"][0]["temperature"] = 1
    with pytest.raises(ValueError, match="distinct temperatures"):
        distributions.plot(tmp_path, stats)


def test_distributions_render(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.image import imread

    distributions.plot(tmp_path, _stats())
    image = imread(tmp_path / "distributions.png")
    assert image.shape[0] >= 1000 and image.shape[1] >= 1500 and image.std() > 0.08


def test_histogram_models():
    stats = _stats()
    assert len(distributions._curves(stats)) == 4 * 5 * 2
    stats["b3"] = stats.pop("b3_6000")
    with pytest.raises(ValueError, match="models"):
        distributions._curves(stats)
