"""Orientation descriptors against direct NumPy evaluations. Random fields Z (H, W, n) stand for the SHSH fields."""

import itertools
import unittest
from unittest import mock

import numpy as np
import tensorflow as tf

import mcrpy
from mcrpy.descriptors.OrientationCorrelations import OrientationCorrelations
from mcrpy.descriptors.OrientationDisorientationDistribution import OrientationDisorientationDistribution
from mcrpy.descriptors.OrientationThreePointVariogram import OrientationThreePointVariogram
from mcrpy.descriptors.OrientationTwoPointCorrelations import OrientationTwoPointCorrelations
from mcrpy.descriptors.OrientationTwoPointVariogram import OrientationTwoPointVariogram
from mcrpy.descriptors.OrientationVariationMoments import OrientationVariationMoments
from mcrpy.descriptors.Variation import Variation
from mcrpy.orientation import Quaternion
from mcrpy.src.Symmetry import Cubic

from helpers import relative_error, voronoi_quaternions

H, W, L, N_TERMS = 16, 20, 4, 3
ALL_LAGS = list(itertools.product(range(-L + 1, L), repeat=2))
HALF_LAGS = ALL_LAGS[len(ALL_LAGS) // 2 :]  # from (0, 0) on


def random_field(n_terms=N_TERMS, shape=(H, W)):
    return np.random.default_rng(0).normal(size=(*shape, n_terms))


def shifted(z, i, j):
    """Z(x + (i, j)), periodic."""
    return np.roll(z, (-i, -j), axis=(0, 1))


def evaluate(descriptor, z, **kwargs):
    model = descriptor.make_orientation_descriptor(
        desired_shape_2d=z.shape[:2], limit_to=L, n_shsh_terms=z.shape[-1], **kwargs
    )
    return model(tf.constant(z[None])).numpy()


def variation_moment(z, p, eps=0.0):
    """As in Variation, the differences are those of the field padded by one row and one column."""
    padded = np.pad(z, ((0, 1), (0, 1), (0, 0)), mode="wrap")
    total = sum(np.sum((np.diff(padded, axis=a) ** 2 + eps**2) ** (p / 2) - eps**p, axis=(0, 1)) for a in (0, 1))
    return total / z[..., 0].size


class TestSHSHDescriptors(unittest.TestCase):
    def test_two_point_correlations(self):
        z = random_field()
        expected = [np.mean(z[..., a] * shifted(z[..., a], *lag)) for a in range(N_TERMS) for lag in HALF_LAGS]
        pairs = itertools.combinations(range(N_TERMS), 2)
        expected += [np.mean(z[..., a] * shifted(z[..., b], *lag)) for a, b in pairs for lag in ALL_LAGS]
        constant = np.repeat(z.mean(axis=(0, 1)), len(ALL_LAGS))
        result = evaluate(OrientationTwoPointCorrelations, z, twopoint_include_constant=False)
        np.testing.assert_allclose(result, expected, atol=1e-12)
        result = evaluate(OrientationTwoPointCorrelations, z)
        np.testing.assert_allclose(result, [*expected, *constant], atol=1e-12)

    def test_two_point_variogram(self):
        z = random_field()
        for order in (1.0, 1.5, 2.0):
            expected = [0.5 * np.mean(np.abs(shifted(z, *lag) - z) ** order, axis=(0, 1)) for lag in HALF_LAGS[1:]]
            result = evaluate(OrientationTwoPointVariogram, z, variogram_order=order)
            np.testing.assert_allclose(result, np.transpose(expected).reshape(-1), atol=1e-12)
        with self.assertRaises(AssertionError):
            evaluate(OrientationTwoPointVariogram, z, variogram_order=0.5)

    def test_semivariogram(self):
        """The two-point variogram of order 2 is S(0) - S(r) and the diagonal of the three-point variogram."""
        z = random_field()
        semivariogram = evaluate(OrientationTwoPointVariogram, z, variogram_order=2.0).reshape(N_TERMS, -1)
        correlations = evaluate(OrientationTwoPointCorrelations, z)[: N_TERMS * len(HALF_LAGS)].reshape(N_TERMS, -1)
        np.testing.assert_allclose(semivariogram, correlations[:, :1] - correlations[:, 1:], atol=1e-12)
        order = [TestThreePointVariogram.LAGS.index(lag) for lag in HALF_LAGS[1:]]
        diagonal = np.einsum("nkk->nk", evaluate(OrientationThreePointVariogram, z))
        np.testing.assert_allclose(semivariogram, diagonal[:, order], atol=1e-12)

    def test_variation_moments(self):
        z, moments, eps = random_field(), (0.25, 1.0, 4.0), 1e-3
        result = evaluate(OrientationVariationMoments, z, variation_moments=moments, variation_moments_epsilon=eps)
        expected = np.stack([variation_moment(z, p, eps) for p in moments], axis=-1)
        np.testing.assert_allclose(result, expected.reshape(-1), rtol=1e-12)

    def test_variation(self):
        """The moment p = 1 is the descriptor Variation of each field, for any number of SHSH terms."""
        variation = Variation.make_singlephase_descriptor()
        for n_terms in (3, 9, 12):
            z = random_field(n_terms)
            result = evaluate(OrientationVariationMoments, z, variation_moments=(1.0,), variation_moments_epsilon=0.0)
            expected = [variation(tf.constant(z[None, :, :, i : i + 1])).numpy().item() for i in range(n_terms)]
            np.testing.assert_allclose(result, expected, rtol=1e-12)

    def test_variation_of_phases(self):
        """All moments of a phase indicator are the same."""
        z = (random_field(1) > 0).astype(float)
        moments = (0.25, 1.0, 4.0)
        result = evaluate(OrientationVariationMoments, z, variation_moments=moments, variation_moments_epsilon=1e-60)
        np.testing.assert_allclose(result, np.repeat(variation_moment(z, 1.0), len(moments)), rtol=1e-12)

    def test_correlations(self):
        z = random_field()
        m = np.array([0.5 * (shifted(z, *lag) + z) for lag in [(0, 0), *TestThreePointVariogram.LAGS]])
        inside = m[:, : H - L + 1, L - 1 : W - L + 1]  # x + r inside the microstructure for every lag r
        for periodic, x in ((True, m), (False, inside)):
            expected = np.einsum("ahwn,bhwn->nab", x, x) / x[0, :, :, 0].size
            result = evaluate(OrientationCorrelations, z, periodic=periodic)
            np.testing.assert_allclose(result, expected, atol=1e-12)


class TestThreePointVariogram(unittest.TestCase):
    LAGS = [*itertools.product(range(L), repeat=2)][1:] + [(i, -j) for i in range(1, L) for j in range(1, L)]

    def test_values(self):
        z = random_field()
        d = np.array([np.abs(shifted(z, *lag) - z) for lag in self.LAGS])
        inside = d[:, : H - L + 1, L - 1 : W - L + 1]  # x + r inside the microstructure for every lag r
        for periodic, x in ((True, d), (False, inside)):
            expected = 0.5 * np.einsum("ahwn,bhwn->nab", x, x) / x[0, :, :, 0].size
            result = evaluate(OrientationThreePointVariogram, z, periodic=periodic)
            np.testing.assert_allclose(result, expected, atol=1e-12)

    def test_gradient(self):
        """Against automatic differentiation, for 9, 3 and 1 SHSH terms at a time and a field as small as the lags."""
        weights = np.random.default_rng(1).normal(size=(9, len(self.LAGS), len(self.LAGS)))

        def reference(z):
            d = tf.stack([tf.abs(tf.roll(z[0], (-i, -j), axis=(0, 1)) - z[0]) for i, j in self.LAGS])
            return 0.5 * tf.einsum("ahwn,bhwn->nab", d, d) / (d.shape[1] * d.shape[2])

        for shape, max_gib in (((20, 24), 1.0), ((20, 24), 3e-4), ((20, 24), 0.0), ((4, 4), 1.0)):
            with mock.patch("mcrpy.descriptors.OrientationThreePointVariogram.MAX_GIB", max_gib):
                model = OrientationThreePointVariogram.make_orientation_descriptor(
                    desired_shape_2d=shape, limit_to=L, n_shsh_terms=9
                )
            z = tf.constant(random_field(9, shape)[None])
            gradients = []
            for function in (reference, model):
                with tf.GradientTape() as tape:
                    tape.watch(z)
                    loss = tf.reduce_sum(function(z) * weights)
                gradients.append(tape.gradient(loss, z))
            self.assertLess(relative_error(gradients[1], gradients[0]), 1e-12, (shape, max_gib))


class TestDisorientationDistribution(unittest.TestCase):
    def disorientation(self, q1, q2):
        """Smallest angle in degrees between q1 and the symmetrically equivalent orientations of q2."""
        equivalents = Cubic.apply_to_orientation(Quaternion(tf.constant(q2.reshape(-1, 4))))
        cos_half = np.max([np.abs(np.sum(q1.reshape(-1, 4) * e.x.numpy(), axis=-1)) for e in equivalents], axis=0)
        return np.degrees(2 * np.arccos(np.clip(cos_half, 0, 1)))

    def test_sharp_thresholds(self):
        """With a very small softness it is the fraction of pixel pairs above each threshold."""
        q = voronoi_quaternions((64, 64), n_grains=24, noise=0.01)
        thresholds = (0.5, 2.0, 15.0, 45.0)
        descriptor = OrientationDisorientationDistribution.make_descriptor(
            desired_shape_2d=(64, 64),
            limit_to=8,
            symmetry=Cubic,
            disorientation_thresholds=thresholds,
            disorientation_softness=1e-4,
        )
        ms = mcrpy.Microstructure(q, ori_repr="UnnormalizedQuaternion", symmetry=Cubic)
        with tf.GradientTape() as tape:
            result = descriptor(ms.ori_repr(ms.x))
        self.assertTrue(np.all(np.isfinite(tape.gradient(result, ms.x))))
        expected = [
            [np.mean(self.disorientation(q, shifted(q, lag * i, lag * j))[:, None] > thresholds, axis=0) for i, j in d]
            for lag, d in itertools.product((1, 2, 4), [((1, 0), (0, 1), (1, 1), (1, -1))])
        ]
        np.testing.assert_allclose(result[0], expected, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
