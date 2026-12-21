"""In-graph 3D gradient and XLA compilation against the original implementations: same loss and gradient to rounding."""

import unittest
from unittest import mock

import numpy as np
import tensorflow as tf

from mcrpy.src import functions, loss_computation

from helpers import build_dmcr, relative_error, voronoi, voronoi_quaternions

SHAPE_2D, SHAPE_3D = (32, 32), (16, 16, 16)
QUATERNIONS = voronoi_quaternions(SHAPE_2D)
PHASES = voronoi(SHAPE_2D) % 2
ORIENTATION_DESCRIPTORS = ["OrientationThreePointVariogram", "OrientationVariationMoments"]
MORE_ORIENTATION_DESCRIPTORS = [
    "OrientationTwoPointCorrelations",
    "OrientationTwoPointVariogram",
    "OrientationDisorientationDistribution",
    "OrientationCorrelations",
]
PHASE_DESCRIPTORS = ["Correlations", "Variation"]


class LossTestCase(unittest.TestCase):
    def assert_same(self, result, expected, message=None):
        (loss, grads), (expected_loss, expected_grads) = result, expected
        self.assertGreater(np.abs(expected_grads[0]).max(), 0, message)
        self.assertLess(relative_error(loss, expected_loss), 1e-12, message)
        self.assertLess(relative_error(grads[0], expected_grads[0]), 1e-10, message)


class TestGradient3D(LossTestCase):
    def compare(self, dmcr):
        """One slice per batch, and all slices of a direction in one batch."""
        ori_repr = dmcr.ms.ori_repr if dmcr.use_orientations else None
        expected = loss_computation.make_3d_gradients(dmcr.loss, dmcr.ms.shape)(dmcr.ms)
        for pixels in (1, 2**17):
            in_graph = loss_computation.make_3d_gradients_in_graph(dmcr.loss, ori_repr, slice_batch_pixels=pixels)
            self.assert_same(in_graph(dmcr.ms), expected, pixels)

    def test_orientations(self):
        self.compare(build_dmcr(QUATERNIONS, ORIENTATION_DESCRIPTORS, SHAPE_3D))

    def test_more_orientations(self):
        self.compare(build_dmcr(QUATERNIONS, MORE_ORIENTATION_DESCRIPTORS, SHAPE_3D, n_shsh_terms=3))

    def test_phases_multigrid(self):
        self.compare(build_dmcr(PHASES, PHASE_DESCRIPTORS, SHAPE_3D, use_multigrid_reconstruction=True))

    def test_multiphase(self):
        phases = voronoi(SHAPE_2D) % 3
        self.compare(build_dmcr(phases, PHASE_DESCRIPTORS, SHAPE_3D, use_multiphase=True))

    def test_non_cubic(self):
        self.compare(build_dmcr(PHASES, PHASE_DESCRIPTORS, (16, 12, 10), anisotropic=True))

    def test_greedy_batch_size(self):
        """The command line passes batch_size as a float."""
        dmcr = build_dmcr(PHASES, ["Variation"], SHAPE_3D, greedy=True, batch_size=2.0)
        loss, _ = dmcr.opt.call_loss(dmcr.ms)
        self.assertGreater(float(loss), 0)


class TestJitCompile(LossTestCase):
    def compare(self, reference, descriptors, shape, **settings):
        expected, result = (
            dmcr.opt.call_loss(dmcr.ms)
            for dmcr in (
                build_dmcr(reference, descriptors, shape, jit_compile=jit, **settings) for jit in (False, True)
            )
        )
        self.assert_same(result, expected)

    def test_2d(self):
        self.compare(QUATERNIONS, ORIENTATION_DESCRIPTORS, SHAPE_2D)

    def test_2d_fft(self):
        fft_descriptors = ["OrientationFFTCorrelations", "OrientationFFTCrossCorrelations", "ODFExpansion"]
        self.compare(QUATERNIONS, fft_descriptors, SHAPE_2D)

    def test_2d_more(self):
        self.compare(QUATERNIONS, MORE_ORIENTATION_DESCRIPTORS, SHAPE_2D)

    def test_3d(self):
        self.compare(QUATERNIONS, ORIENTATION_DESCRIPTORS, SHAPE_3D)

    def test_3d_more(self):
        self.compare(QUATERNIONS, MORE_ORIENTATION_DESCRIPTORS, SHAPE_3D, n_shsh_terms=3)

    def test_3d_low_memory(self):
        """OrientationThreePointVariogram with one SHSH term at a time."""
        with mock.patch("mcrpy.descriptors.OrientationThreePointVariogram.MAX_GIB", 0.0):
            self.compare(QUATERNIONS, ["OrientationThreePointVariogram"], SHAPE_3D)

    def test_ignored_for_phases(self):
        self.assertFalse(build_dmcr(PHASES, ["Variation"], SHAPE_2D, jit_compile=True).jit_compile)

    def test_inline_is_reset(self):
        """Functions decorated after a jit_compile set-up are tf.functions again."""
        self.assertTrue(
            build_dmcr(QUATERNIONS, ["OrientationVariationMoments"], SHAPE_2D, jit_compile=True).jit_compile
        )
        self.assertIsInstance(functions.function(lambda x: x), type(tf.function(lambda x: x)))


if __name__ == "__main__":
    unittest.main()
