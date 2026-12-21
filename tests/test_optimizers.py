"""LBFGSGPU against SciPy's L-BFGS-B on a small test function and on a reconstruction."""

import types
import unittest

import numpy as np
import scipy.optimize as sopt
import tensorflow as tf

from mcrpy.optimizers.LBFGSB import LBFGSB
from mcrpy.optimizers.LBFGSGPU import LBFGSGPU

from helpers import build_dmcr, voronoi_quaternions

SHAPE = (1, 8, 8, 1)
RNG = np.random.default_rng(0)
X0 = RNG.uniform(0, 1, size=SHAPE)
CENTER = tf.constant(RNG.uniform(-0.5, 1.5, size=SHAPE))  # partly outside [0, 1], so that some bounds are active
SCALE = tf.constant(RNG.uniform(0.5, 5, size=SHAPE))


def phase_loss(x):
    """Not quadratic: weighted squares and a coupling of neighbours as in the Rosenbrock function."""
    flat = tf.reshape(x, [-1])
    return tf.reduce_sum(SCALE * (x - CENTER) ** 2) + 0.5 * tf.reduce_sum((flat[1:] - flat[:-1] ** 2) ** 2)


def run(optimizer_class, loss_function, x0, **settings):
    """Losses of all evaluations and the result."""

    def call_loss(ms):
        with tf.GradientTape() as tape:
            loss = loss_function(ms.x)
        return loss, [tape.gradient(loss, ms.x)]

    losses = []
    optimizer = optimizer_class(callback=lambda n_iter, loss, ms: losses.append(float(loss)), **settings)
    optimizer.set_call_loss(call_loss)
    ms = types.SimpleNamespace(x=tf.Variable(x0))
    optimizer.optimize(ms)
    return np.array(losses), ms.x.numpy()


class TestBounds(unittest.TestCase):
    def test_lbfgsb(self):
        for bounds in (True, False):
            _, x = run(LBFGSB, phase_loss, X0, max_iter=100, desired_shape_extended=SHAPE, lbfgs_bounds=bounds)
            self.assertEqual(x.min() >= 0 and x.max() <= 1, bounds)


class TestLBFGSGPU(unittest.TestCase):
    def test_same_losses_as_scipy(self):
        def value_and_gradient(x):
            x = tf.Variable(x.reshape(SHAPE))
            with tf.GradientTape() as tape:
                loss = phase_loss(x)
            reference.append(float(loss))
            return float(loss), tape.gradient(loss, x).numpy().ravel()

        for bounds in (True, False):
            for memory in (1, 3, 10):
                reference = []
                sopt.minimize(
                    value_and_gradient,
                    X0.ravel(),
                    jac=True,
                    tol=0,
                    method="L-BFGS-B",
                    bounds=[(0, 1)] * X0.size if bounds else None,
                    options={"maxcor": memory, "maxfun": 25},
                )
                losses, x = run(LBFGSGPU, phase_loss, X0, max_iter=25, lbfgs_bounds=bounds, lbfgs_memory=memory)
                np.testing.assert_allclose(losses, reference[:25], rtol=1e-9, err_msg=f"{bounds}, {memory}")
                self.assertEqual(x.min() >= 0 and x.max() <= 1, bounds)
                self.assertEqual(float(phase_loss(x)), losses.min())

    def test_reconstruction(self):
        """Same losses as LBFGSB for orientations, until the rounding errors have grown."""
        for bounds in (True, False):
            losses = []
            for optimizer_type in ("LBFGSB", "LBFGSGPU"):
                dmcr = build_dmcr(
                    voronoi_quaternions((32, 32)),
                    ["OrientationVariationMoments"],
                    (32, 32),
                    optimizer_type=optimizer_type,
                    lbfgs_bounds=bounds,
                    max_iter=20,
                )
                dmcr.opt.optimize(dmcr.ms)
                losses.append([float(loss) for _, loss in dmcr.convergence_data["line_data"]][:20])
            np.testing.assert_allclose(losses[1][:10], losses[0][:10], rtol=1e-9)
            np.testing.assert_allclose(losses[1], losses[0], rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
