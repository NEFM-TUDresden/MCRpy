"""LBFGSB with and without bounds on a small test function."""

import types
import unittest

import numpy as np
import tensorflow as tf

from mcrpy.optimizers.LBFGSB import LBFGSB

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


if __name__ == "__main__":
    unittest.main()
