import unittest

import numpy as np
import tensorflow as tf

from mcrpy.descriptors.Correlations import Correlations
from mcrpy.descriptors.FFTCorrelations import FFTCorrelations


class TestCorrelationsNonPeriodic(unittest.TestCase):
    def test_one_period(self):
        """For a periodic field f (h x w), the non-periodic descriptor of f tiled to (h + L - 1) x (w + 2 L) has
        exactly h x w valid positions, one full period, so it equals the periodic descriptor of f."""
        rng = np.random.default_rng(0)
        h, w, L = 24, 20, 6
        f = (rng.random((h, w)) < 0.3).astype(np.float64)
        f = 0.5 * (f + np.roll(f, 1, 0))
        big = np.tile(f, (3, 3))[: h + L - 1, : w + 2 * L]
        periodic = Correlations.make_singlephase_descriptor(desired_shape_2d=(h, w), limit_to=L, periodic=True)
        non_periodic = Correlations.make_singlephase_descriptor(desired_shape_2d=big.shape, limit_to=L, periodic=False)
        expected = periodic(tf.constant(f[None, :, :, None])).numpy()
        result = non_periodic(tf.constant(big[None, :, :, None])).numpy()
        self.assertLess(np.abs(result - expected).max(), 1e-12)


class TestFFTCorrelationsNonPeriodic(unittest.TestCase):
    def test_brute_force(self):
        """periodic=False: the mean over the pixel pairs that do not wrap around the edge, at every lag; the
        periodic default: the mean over all pixels with periodic wrap."""
        rng = np.random.default_rng(0)
        h, w, L = 22, 18, 5
        f = (rng.random((h, w)) < 0.3).astype(np.float64)
        lags = range(-L + 1, L)
        for periodic in (True, False):
            expected = np.zeros((2 * L - 1, 2 * L - 1))
            for a, i in enumerate(lags):
                for b, j in enumerate(lags):
                    if periodic:
                        expected[a, b] = np.mean(f * np.roll(f, (-i, -j), (0, 1)))
                    else:
                        x0, x1, y0, y1 = max(0, -i), h - max(0, i), max(0, -j), w - max(0, j)
                        expected[a, b] = np.mean(f[x0:x1, y0:y1] * f[x0 + i : x1 + i, y0 + j : y1 + j])
            descriptor = FFTCorrelations.make_singlephase_descriptor(
                desired_shape_2d=(h, w), limit_to=L, periodic=periodic
            )
            self.assertLess(np.abs(descriptor(tf.constant(f)).numpy() - expected).max(), 1e-12, periodic)


if __name__ == "__main__":
    unittest.main()
