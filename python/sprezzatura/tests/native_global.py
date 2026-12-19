"""Independent checks of native streamed residual verification."""

import unittest

import numpy as np
from sprezzatura import global_residual
from sprezzatura.restrict import StencilConstraints


def reader(data):
    return lambda lo, hi: data[tuple(slice(a, b) for a, b in zip(lo, hi))]


class GlobalResidual(unittest.TestCase):
    def setUp(self):
        self.shape = (4, 5, 9)
        self.phi = np.broadcast_to(np.arange(9.0), self.shape).copy()
        self.weights = np.ones(self.shape, np.float32)
        self.target = np.zeros((*self.shape, 3), np.float32)
        self.target[..., 0] = 1
        self.observed = np.ones(self.shape, bool)
        self.observed[1::2, ::3] = False

    def observations(self, lo, hi):
        return (
            reader(self.target)(lo, hi),
            reader(self.weights)(lo, hi),
            reader(self.observed)(lo, hi),
            {},
        )

    def verify(
        self,
        shape,
        chunk,
        spacing,
        read,
        observations,
        *,
        fixed=None,
        constraints=None,
        rtol=1e-6,
        stop=None,
        gauge_offset=None,
        regions=None,
    ):
        def anchors(lo, hi):
            values = np.full(tuple(hi - lo), np.nan)
            if fixed is None:
                if np.all(lo == 0):
                    values[0, 0, 0] = 0.0
            else:
                values[...] = fixed(lo, hi)
            return values

        return global_residual.verify(
            shape,
            chunk,
            spacing,
            read,
            observations,
            anchors,
            constraints,
            rtol,
            stop,
            gauge_offset,
            regions,
        )

    def check(self, **kwargs):
        args = self.shape, 3, [1, 2, 3], reader(self.phi), self.observations
        regions = []
        result = self.verify(*args, regions=regions, **kwargs)
        self.assertEqual(result["verification_kernel"], "native-host-fp64-v1")
        self.assertTrue(regions)
        self.assertEqual(result["observed_nodes"], self.observed.sum())
        return result

    def test_affine_seam_and_zero_rhs(self):
        self.assertTrue(self.check()["global_converged"])
        self.phi[:, :, 3] += 0.05
        self.assertFalse(self.check()["global_converged"])
        self.target.fill(0)
        self.assertIsNone(self.check()["relative_residual"])
        self.phi.fill(0)
        self.assertEqual(self.check()["relative_residual"], 0.0)

    def test_stop_hook_cannot_change_verified_spacing(self):
        spacing = np.ones(3)

        def recycle():
            spacing[0] = 3
            return False

        result = self.verify(
            self.shape,
            3,
            spacing,
            reader(self.phi * 3),
            self.observations,
            stop=recycle,
        )
        self.assertEqual(spacing[0], 3)
        self.assertFalse(result["global_converged"])

    def test_grouped_exterior_and_hard_anchors(self):
        random = np.random.default_rng(14)
        self.phi[:] = random.normal(size=self.shape)
        self.target[:] = random.normal(size=self.target.shape)
        self.weights[:] = random.uniform(0.04, 2, size=self.shape)
        fixed = np.full(self.shape, np.nan)
        fixed.flat[[2, 173]] = self.phi.flat[[2, 173]]
        rows = StencilConstraints(
            [[0, 177], [173, 1], [28, 2]],
            [[1, -1], [1, -1], [1, -1]],
            self.shape,
            weights=[1, 0.5, 1.5],
            groups=[99, 99, -1],
            targets=[1, 3, 8],
        )
        result = self.check(fixed=reader(fixed), constraints=rows.restrict)
        self.assertEqual(result["free_nodes"], self.phi.size - 2)
        self.assertFalse(result["global_converged"])

    def test_exterior_reads_preserve_current_crop_and_pins(self):
        # A constant offset satisfies both the gradient and the long pair.
        # Only the prescribed origin detects it.
        shape = (2, 2, 9)
        phi = np.broadcast_to(np.arange(9.0) + 5, shape)
        pins = np.full(shape, np.nan)
        pins.flat[0] = 0
        rows = StencilConstraints([[0, 8]], [[1, -1]], shape, targets=[-8])

        def reused(data):
            scratch = np.empty(data.size)

            def load(lo, hi):
                crop = reader(data)(lo, hi)
                out = scratch[: crop.size].reshape(crop.shape)
                out[...] = crop
                return out

            return load

        for reuse in ("field", "pins"):
            with self.subTest(reuse=reuse):
                result = self.verify(
                    shape,
                    3,
                    [1, 1, 1],
                    reused(phi) if reuse == "field" else reader(phi),
                    self.observations,
                    fixed=reused(pins) if reuse == "pins" else reader(pins),
                    constraints=rows.restrict,
                )
                self.assertEqual(result["status"], "NONCONVERGED")
                self.assertFalse(result["global_converged"])
                self.assertEqual(result["free_nodes"], 35)
                self.assertEqual(result["fixed_max_error"], 5.0)
                self.assertEqual(result["residual_l2"], 0.0)

    def test_codec_zero_and_early_stop(self):
        offset = 0.35
        self.phi[:] = (self.phi - offset).astype("f4").astype("f8") + offset
        self.assertTrue(self.check(gauge_offset=offset)["global_converged"])
        self.phi.flat[0] += 1e-12
        self.assertFalse(self.check(gauge_offset=offset)["global_converged"])
        paused = self.verify(
            self.shape,
            3,
            [1, 2, 3],
            reader(self.phi),
            self.observations,
            stop=lambda: True,
        )
        self.assertEqual(paused["status"], "PAUSED")
        self.assertFalse(paused["global_converged"])

    def test_native_provider_and_missing_offset_gauge(self):
        self.phi += 3
        pins = np.full(self.shape, np.nan)
        rows = StencilConstraints([[0]], [[1]], self.shape, targets=[3])

        class Provider:
            def __call__(self, *args):
                raise AssertionError("reference provider was called")

            def native(self, lo, hi, nodes):
                from sprezzatura.restrict import restrict

                return restrict(rows, lo, hi, nodes)

        result = self.verify(
            self.shape,
            3,
            [1, 2, 3],
            reader(self.phi),
            self.observations,
            fixed=reader(pins),
            constraints=Provider(),
        )
        self.assertEqual(result["free_nodes"], self.phi.size)
        self.assertTrue(result["global_converged"])


if __name__ == "__main__":
    unittest.main()
