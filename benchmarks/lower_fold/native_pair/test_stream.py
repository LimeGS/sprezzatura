"""Linux regression tests, temporary stores only. No access to external hosts."""

import hashlib
import multiprocessing as mp
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np

import native_sources as src
from budget import CacheBudget


def _writer(path, started):
    started.wait(timeout=10)

    def fetch():
        with (path.parent / "count").open("a") as log:
            log.write("fetch\n")
        time.sleep(0.01)
        return b"hello"

    a, b = src._load_checked(path, fetch, bytes, 10)
    if a != b"hello" or b != src.sha(a):
        raise RuntimeError("wrong cache data")


class Check(unittest.TestCase):
    def test_four_ranks(self):
        ctx = mp.get_context("fork")
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "item.bin"
            started = ctx.Barrier(4)
            workers = [ctx.Process(target=_writer, args=(p, started)) for _ in range(4)]
            for w in workers:
                w.start()
            for w in workers:
                w.join(15)
                if w.is_alive():
                    w.kill()
                self.assertEqual(w.exitcode, 0)
            self.assertEqual((p.parent / "count").read_text(), "fetch\n")
            self.assertEqual(
                p.read_bytes(), hashlib.sha256(b"hello").digest() + b"hello"
            )

    def test_repair(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "data.bin"

            def decode(value):
                if value != b"good":
                    raise ValueError()
                return value

            for old in (b"broken", hashlib.sha256(b"bad").digest() + b"bad"):
                p.write_bytes(old)
                v, h = src._load_checked(p, lambda: b"good", decode, 12)
                self.assertEqual((v, h), (b"good", src.sha(b"good")))
                p.unlink()
            with self.assertRaises(ValueError):
                src._load_checked(p, lambda: b"bad", decode, 12)
            self.assertFalse(p.exists())
            self.assertEqual(
                src._load_checked(p, lambda: None, decode, 12), (None, None)
            )
            self.assertFalse(p.exists())

    def test_parallel_trim(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root) / "namespace"
            budget = CacheBudget([SimpleNamespace(cache=d, proofs={})], 128 / 2**30)

            def job(i):
                key = i % 8
                p = d / f"{key}.bin"
                data = bytes([key]) * 64
                arr, h = src._load_checked(p, lambda: data, bytes, 100)
                self.assertEqual((arr, h), (data, src.sha(data)))
                budget.trim()

            with ThreadPoolExecutor(6) as pool:
                list(pool.map(job, range(60)))
            budget.trim()
            self.assertLessEqual(sum(p.stat().st_size for p in d.glob("*.bin")), 128)
            self.assertFalse(list(d.glob("*.part")))

    def test_separate_index_stripe(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(src, "sha", return_value="222"),
            src.cache_lock(Path(root) / "data.bin"),
            src.cache_lock(Path(root) / "index.footer"),
        ):
            self.assertEqual(len(list((Path(root) / ".locks").glob("*/*"))), 2)

    def test_ranges(self):
        url = "https://test.invalid/field"

        class Reply:
            def __init__(self, status, headers=None):
                self.status_code = status
                self.headers = httpx.Headers(headers or {})

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def iter_raw(self, **kwargs):
                yield b"123"

        with patch.object(src, "_client") as make:
            stream = make.return_value.stream
            stream.return_value = Reply(206, {"content-range": "bytes 2-4/5"})
            self.assertEqual(src.read_blob(url, (-3, None)), b"123")
            self.assertEqual(src.read_blob(url, (2, 4)), b"123")
            with self.assertRaises(ValueError):
                src.read_blob(url, (1, 3))
            stream.return_value = Reply(404)
            self.assertIsNone(src.read_blob(url, sparse=True))
            with self.assertRaises(RuntimeError):
                src.read_blob(url)
            stream.return_value = Reply(200)
            with self.assertRaises(RuntimeError):
                src.read_blob(url, (1, 3))
            with self.assertRaises(ValueError):
                src.read_blob(url, limit=2)

    def test_session(self):
        src.close_http()
        a = src._client(src.CT)
        self.assertIs(a, src._client(src.CT))
        src.close_http()
        self.assertTrue(a.is_closed)
        with self.assertRaises(ValueError):
            src._https_only(httpx.Request("GET", "http://example.invalid"))

    def test_dispatch(self):
        work = src.Store.__new__(src.Store)
        work.shape = np.array([8] * 3)
        work.chunk = np.array([2] * 3)
        work.dtype = np.dtype("u1")
        work.jobs = 3
        current = peak = 0
        lock = threading.Lock()

        def load(k):
            nonlocal current, peak
            with lock:
                current += 1
                peak = max(peak, current)
            time.sleep(0.001)
            with lock:
                current -= 1
            return np.full((2, 2, 2), np.ravel_multi_index(k, (4, 4, 4)), dtype="u1")

        work.load = load
        volume = work.read([1] * 3, [7] * 3)
        self.assertEqual(peak, 3)
        expect = np.arange(64).reshape(4, 4, 4)
        for ax in range(3):
            expect = np.repeat(expect, 2, axis=ax)
        np.testing.assert_array_equal(volume, expect[1:7, 1:7, 1:7])


if __name__ == "__main__":
    unittest.main()
