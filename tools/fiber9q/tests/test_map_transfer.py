"""Exercise the paired map and trace coverage charts."""

import pytest
from fiber9q.tracing import map_transfer as transfer


def _data():
    rows = []
    for i, model in enumerate(("b3_6000", "b3_10000", "v2", "qual")):
        for t in (1.0, 0.75, 0.5, 0.35, 0.25):
            row = {"model": model, "temperature": t}
            for suffix, key, lift in (
                ("", "top10_exact", 0),
                ("_1vx", "top10_near", 0.17),
            ):
                support = row[key] = 0.57 + 0.06 * i + lift
                both = row["both" + suffix] = 0.22 + t * 0.12 + lift + i * 0.08
                row["map_only" + suffix] = support - both
                extra = row["trace_only" + suffix] = 0.03 + 0.02 * t
                row["neither" + suffix] = 1 - support - extra
            rows.append(row)
    return rows


def test_transfer_render(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.image import imread

    transfer.plot(tmp_path, _data()[::-1])
    image = imread(tmp_path / "transfer.png")
    assert image.shape[0] >= 1000 and image.shape[1] >= 1500 and image.std() > 0.08


@pytest.mark.parametrize("key", ["neither", "top10_near", "trace_only_1vx"])
def test_reject_bad_proportions(tmp_path, key):
    pytest.importorskip("matplotlib")
    rows = _data()
    rows[0][key] += 0.01
    with pytest.raises(ValueError, match="proportions"):
        transfer.plot(tmp_path, rows)
    assert not (tmp_path / "transfer.png").exists()


def test_reject_three_models(tmp_path):
    with pytest.raises(ValueError, match="4 models"):
        transfer.plot(tmp_path, _data()[5:])
    assert not (tmp_path / "transfer.png").exists()
