"""Wire format, evidence boundaries and checkpoint integrity without network access."""

import hashlib
import io
import struct
from types import SimpleNamespace

import numpy as np
import pytest
from fiber9q.tracing import trace_inputs as inputs


def _fixture(root):
    # Two disjoint runs of the same parent must remain separate. Keep the
    # uncertain family so the native scorer can report its support.
    np.save(root / "ct.npy", np.arange(120, dtype=np.uint8).reshape(4, 5, 6))
    np.savez(
        root / "lines.npz",
        points_zyx=np.array(
            [[1, 2, 3], [1, 2, 3.5], [2, 3, 4], [2.5, 3, 4], [1, 0, 0], [1.5, 0, 0]],
            np.float32,
        ),
        families=np.array([1, 1, 1, 1, 255, 255], np.uint8),
        instances=np.array([1, 1, 4, 4, 7, 7], np.int32),
        parent=np.array([5, 5, 5, 5, 8, 8], np.int32),
    )
    row = {
        "id": "tiny",
        "scroll": "s1a",
        "split": "validation",
        "voxel_size_um": 9,
        "ct": "ct.npy",
        "annotations": "lines.npz",
        "shape": [4, 5, 6],
        "counts": {"instances": 3, "points": 6},
        "ct_sha256": inputs.sha256(root / "ct.npy"),
        "annotations_sha256": inputs.sha256(root / "lines.npz"),
    }
    return SimpleNamespace(
        manifest=root / "manifest.json", splits={"validation": [row]}
    ), row


def test_wire_format(tmp_path):
    cohort, row = _fixture(tmp_path)
    dst = tmp_path / "wire"
    assert inputs.prepare_cube(cohort, row, dst) == (4, 5, 6)
    assert (dst / "ct.u8").read_bytes() == bytes(range(120))
    assert (dst / "truth.bin").read_bytes() == (
        struct.pack("<I", 3)
        + struct.pack("<IiI6f", 1, 5, 2, 3, 2, 1, 3.5, 2, 1)
        + struct.pack("<IiI6f", 1, 5, 2, 4, 3, 2, 4, 3, 2.5)
        + struct.pack("<IiI6f", 255, 8, 2, 0, 0, 1, 0, 0, 1.5)
    )
    with pytest.raises(FileExistsError):
        inputs.prepare_cube(cohort, row, dst)


@pytest.mark.parametrize(
    "change",
    [{"scroll": "s3"}, {"split": "test"}, {"id": "other"}, {"voxel_size_um": 7.91}],
)
def test_protect_holdout(tmp_path, change):
    cohort, row = _fixture(tmp_path)
    with pytest.raises(ValueError, match="S1A"):
        inputs.prepare_cube(cohort, {**row, **change}, tmp_path / "out")


def test_tamper_and_gaps(tmp_path):
    cohort, row = _fixture(tmp_path)
    path = tmp_path / "lines.npz"
    with np.load(path) as f:
        values = dict(f)
    values["points_zyx"][1, 2] = 4.5
    np.savez(path, **values)
    with pytest.raises(ValueError, match="checksum"):
        inputs.prepare_cube(cohort, row, tmp_path / "out")
    row["annotations_sha256"] = inputs.sha256(path)
    with pytest.raises(ValueError, match="Gap"):
        inputs.prepare_cube(cohort, row, tmp_path / "out")
    assert not (tmp_path / "out" / "truth.bin").exists()


def test_download_pin_and_reuse(tmp_path, monkeypatch):
    raw = b"weights"
    monkeypatch.setattr(inputs, "QUAL_SHA", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(inputs, "QUAL_BYTES", len(raw))
    calls = []

    def get(url, timeout):
        calls.append(url)
        return io.BytesIO(raw)

    monkeypatch.setattr(inputs, "urlopen", get)
    path = inputs.qual_checkpoint(tmp_path)
    assert path.read_bytes() == raw
    assert inputs.qual_checkpoint(tmp_path) == path
    assert inputs.qual_checkpoint(tmp_path, path) == path
    assert calls == [inputs.QUAL_URL]
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.qual_checkpoint(tmp_path, path)
    assert inputs.qual_checkpoint(tmp_path).read_bytes() == raw
    assert len(calls) == 2


@pytest.mark.parametrize("bad", [b"a", b"bad", b"longer"])
def test_reject_untrusted_download(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(inputs, "QUAL_BYTES", 3)
    monkeypatch.setattr(inputs, "urlopen", lambda *args, **kwargs: io.BytesIO(bad))
    with pytest.raises(ValueError, match="Qual"):
        inputs.qual_checkpoint(tmp_path)
    assert not list(tmp_path.iterdir())
