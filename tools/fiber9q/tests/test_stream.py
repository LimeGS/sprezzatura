"""Native streaming ridge protocol and exact agreement with the one-shot CLI."""

import io
import os
import struct
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import quant_geometry as q


@pytest.fixture
def worker():
    default = Path(__file__).resolve().parents[3] / "build/cpp/sprezzatura-nn"
    binary = Path(os.getenv("SPREZZATURA_NN", default))
    if not binary.is_file():
        pytest.skip("set SPREZZATURA_NN to a built native ridge worker")
    return binary


def ribbons():
    z, y, x = np.indices((24, 24, 24)) - 12
    return np.asarray(
        [
            np.exp(-((x + 2.3) ** 2 + (y + 2.3) ** 2 / 4) / 2),
            np.exp(-((x - 2.3) ** 2 + (z - 2.3) ** 2 / 4) / 2),
        ],
        dtype="=f4",
    )


def test_raw_multi_record_protocol_identical_to_legacy(worker):
    a = ribbons()
    frames = [
        a,
        np.roll(a, 1, axis=-1),
        np.zeros_like(a),
        np.random.default_rng(9).random(a.shape, dtype=np.float32),
    ]
    raw = [x.tobytes() for x in frames]

    def run(cmd, data):
        return subprocess.check_output([worker, cmd, "cpu", "24", "8"], input=data)

    expected = b"".join(run("ridge-risk", frame) + run("ridge", frame) for frame in raw)
    assert run("ridge-stream", b"".join(raw)) == expected


def test_stream_respects_native_gates_and_recycled_arrays(worker):
    ref = ribbons()
    other = np.roll(ref, 1, axis=-1)
    expected = q.evaluate("qual", ref, other, 8, worker)
    assert all(row["reference_nodes"] for row in expected["metrics"]["ridge"])
    with q.RidgeStream(worker, "cpu", 24, 8) as stream:
        assert q.evaluate("qual", ref, other, 8, stream) == expected
        assert stream.requests == 2
        assert q.risk("qual", other.copy(), 8, stream) == expected["risk"]
        assert stream.requests == 2
        other.fill(0)
        assert q.risk("qual", other, 8, stream) == 0
        assert stream.requests == 3
        assert q.evaluate("qual", other, other, 8, stream)["passed"]
        assert stream.requests == 3
        with pytest.raises(ValueError, match="mismatch"):
            q.risk("qual", other, 8, stream, "cuda:0")
        with pytest.raises(ValueError, match="mismatch"):
            q.risk("qual", other, 9, stream)
        other.flat[0] = np.nan
        with pytest.raises(ValueError, match="nonfinite"):
            q.risk("qual", other, 8, stream)
    with pytest.raises(RuntimeError, match="not active"):
        q.risk("qual", ref, 8, stream)


@pytest.mark.parametrize("value", [-0.1, 1.01, np.inf, np.nan, None])
def test_native_rejects_malformed_frame(worker, value):
    bad = ribbons()
    if value is not None:
        bad.flat[0] = value
    payload = bad.tobytes()
    result = subprocess.run(
        [worker, "ridge-stream", "cpu", "24", "8"],
        input=payload if value is not None else payload[:-1],
        capture_output=True,
        check=False,
    )
    assert result.returncode and result.stdout == b""


@pytest.mark.parametrize(
    "frame",
    [
        b"nan\n",
        b"1.000001\n",
        b"0.000000\n",
        b"0.000000\n" + struct.pack("=I", 513),
        b"0.000000\n" + struct.pack("=I", 1) + bytes(39),
        b"0.000000\n" + struct.pack("=If", 1, np.inf) + bytes(36),
    ],
)
def test_client_rejects_and_terminates_corrupt_worker(frame):
    with patch.object(q.subprocess, "Popen") as popen:
        proc = popen.return_value
        proc.stdin = io.BytesIO()
        proc.stdout = io.BytesIO(frame)
        proc.poll.return_value = None
        proc.communicate.return_value = b"", None
        with pytest.raises(ValueError), q.RidgeStream("worker", "cpu", 24, 8) as stream:
            q.risk("qual", ribbons(), 8, stream)
        proc.kill.assert_called()
