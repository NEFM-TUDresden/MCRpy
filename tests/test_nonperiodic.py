import unittest

import numpy as np
import tensorflow as tf

from mcrpy.descriptors.Correlations import Correlations
from mcrpy.descriptors.FFTCorrelations import FFTCorrelations


class TestCorrelationsNonPeriodic(unittest.TestCase):
    def test_brute_force(self):
        """The mean over the pixels x for which x + r lies inside the image for every lag r, also for the smallest
        multigrid level (width 2 L)."""

        def threshold(x):
            low, high, y = (1 / (1 + np.exp(-10 * (v - 0.75))) for v in (0, 1, x))
            return (y - low) / (high - low)

        rng = np.random.default_rng(0)
        L = 5
        lags = [(i, j) for i in range(L) for j in range(L)] + [(i, -j) for i in range(1, L) for j in range(1, L)]
        for h, w in ((22, 18), (2 * L, 2 * L)):
            f = rng.random((h, w))
            rows, cols = np.arange(h - L + 1)[:, None], np.arange(L - 1, w - L + 1)
            maps = [threshold(0.5 * (f[rows, cols] + f[rows + i, cols + j])).ravel() for i, j in lags]
            expected = np.array(maps) @ np.transpose(maps) / len(maps[0])
            descriptor = Correlations.make_singlephase_descriptor(desired_shape_2d=(h, w), limit_to=L, periodic=False)
            result = descriptor(tf.constant(f[None, :, :, None])).numpy()
            self.assertLess(np.abs(result - expected).max(), 1e-7, (h, w))  # the threshold constants are float32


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
