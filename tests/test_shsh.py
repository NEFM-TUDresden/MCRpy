import unittest

import numpy as np
import tensorflow as tf

from mcrpy.orientation import Quaternion, UnnormalizedQuaternion
from mcrpy.src.SHSH import make_angle_shsh_encoding, make_shsh_encoding
from mcrpy.src.Symmetry import Cubic

from helpers import build_dmcr, relative_error, voronoi_quaternions

SHAPE = (8, 10)
N_SHSH = len(Cubic.expansion_table)


def random_quaternions(seed: int) -> np.ndarray:
    q = np.random.default_rng(seed).normal(size=(*SHAPE, 4))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def encode(make_encoding, q) -> tf.Tensor:
    return make_encoding(Cubic, N_SHSH, SHAPE)(UnnormalizedQuaternion(q))


class TestPolynomialEncoding(unittest.TestCase):
    """The polynomial SHSH against the angle-based reference."""

    def test_values_and_gradient(self):
        tf.config.run_functions_eagerly(True)  # building the graph of the reference takes minutes
        self.addCleanup(tf.config.run_functions_eagerly, False)
        q = tf.constant(0.5 * random_quaternions(0))  # unnormalized
        weights = tf.constant(np.random.default_rng(1).normal(size=(1, *SHAPE, N_SHSH)))
        results = []
        for make_encoding in (make_shsh_encoding, make_angle_shsh_encoding):
            with tf.GradientTape() as tape:
                tape.watch(q)
                z = encode(make_encoding, q)
                weighted_sum = tf.reduce_sum(z * weights)
            results.append((z.numpy(), tape.gradient(weighted_sum, q).numpy()))
        self.assertEqual(results[0][0].shape, (1, *SHAPE, N_SHSH))
        self.assertLess(np.abs(results[0][0] - results[1][0]).max(), 1e-10)
        self.assertLess(relative_error(results[0][1], results[1][1]), 1e-8)

    def test_invariance(self):
        """The SHSH do not change under q -> -q and the crystal symmetry operations."""
        q = random_quaternions(2)
        z = encode(make_shsh_encoding, tf.constant(q))
        for equivalent in [-q] + [e.x for e in Cubic.apply_to_orientation(Quaternion(tf.constant(q)))]:
            self.assertLess(np.abs(encode(make_shsh_encoding, tf.constant(equivalent)) - z).max(), 1e-10)


class TestSharedEncoding(unittest.TestCase):
    def test_loss(self):
        """Encoding once for all descriptors gives the same loss and gradient as encoding in every descriptor."""
        descriptors = ["OrientationThreePointVariogram", "OrientationVariationMoments"]
        dmcr = build_dmcr(voronoi_quaternions((16, 16)), descriptors, (16, 16))
        self.assertEqual(len({d.encoding_key for d in dmcr.descriptors}), 1)
        shared = dmcr.opt.call_loss(dmcr.ms)
        for descriptor in dmcr.descriptors:
            descriptor.encoding_key = None
        dmcr._create_loss(mg_levels=1, mg_level=0)
        dmcr._create_optimizer()
        separate = dmcr.opt.call_loss(dmcr.ms)
        self.assertLess(relative_error(shared[0], separate[0]), 1e-12)
        self.assertLess(relative_error(shared[1][0], separate[1][0]), 1e-10)


if __name__ == "__main__":
    unittest.main()
