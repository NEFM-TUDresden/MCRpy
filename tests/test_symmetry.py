"""The SHSH, the fundamental zone and the IPF colors of every crystal symmetry against their definitions."""

import collections
import os
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from mcrpy.orientation import Quaternion, UnnormalizedQuaternion
from mcrpy.src.Microstructure import Microstructure
from mcrpy.src.SHSH import make_shsh_encoding
from mcrpy.src.Symmetry import symmetries

# number of SHSH per order n: (n + 1) * number of invariants of the rotation group among the harmonics of degree n / 2
N_SHSH = {
    "cubic": {8: 9, 12: 13},
    "hexagonal": {4: 5, 8: 9, 12: 26},
    "tetragonal": {4: 5, 8: 18, 10: 11, 12: 26},
}


def random_quaternions(n: int) -> np.ndarray:
    q = np.random.default_rng(0).normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def all_shsh(symmetry, q) -> np.ndarray:
    """All SHSH in the table at the quaternions q (N, 4)."""
    n_shsh = len(symmetry.expansion_table)
    encoding = make_shsh_encoding(symmetry, n_shsh, (len(q),))
    return encoding(UnnormalizedQuaternion(tf.constant(q))).numpy().reshape(len(q), n_shsh)


def quadrature():
    """Points q (N, 4) and weights that integrate polynomials up to degree 25 on the unit sphere of q exactly."""
    u, weights = np.polynomial.legendre.leggauss(8)
    angles = 2 * np.pi * np.arange(26) / 26
    u, b, c = np.meshgrid((u + 1) / 2, angles, angles, indexing="ij")
    q = np.stack([(1 - u) ** 0.5 * np.cos(b), (1 - u) ** 0.5 * np.sin(b), u**0.5 * np.cos(c), u**0.5 * np.sin(c)], -1)
    return q.reshape(-1, 4), np.repeat(np.pi**2 * weights / 26**2, 26**2)


class TestSHSH(unittest.TestCase):
    def test_complete(self):
        for name, symmetry in symmetries.items():
            self.assertEqual(collections.Counter(n for n, _ in symmetry.expansion_table), N_SHSH[name], name)

    def test_orthonormal(self):
        q, weights = quadrature()
        for name, symmetry in symmetries.items():
            z = all_shsh(symmetry, q)
            np.testing.assert_allclose((weights * z.T) @ z, np.eye(z.shape[1]), atol=1e-9, err_msg=name)

    def test_invariance(self):
        """No change under q -> -q and the crystal symmetry operations."""
        q = random_quaternions(200)
        for name, symmetry in symmetries.items():
            z = all_shsh(symmetry, q)
            for equivalent in [-q] + [e.x.numpy() for e in symmetry.apply_to_orientation(Quaternion(tf.constant(q)))]:
                np.testing.assert_allclose(all_shsh(symmetry, equivalent), z, atol=1e-9, err_msg=name)


class TestSymmetry(unittest.TestCase):
    def test_from_npy(self):
        """Loading with the name of a symmetry gives equivalent orientations in its fundamental zone."""
        q = random_quaternions(400).reshape(20, 20, 4)
        with tempfile.TemporaryDirectory() as folder:
            filename = os.path.join(folder, "ms.npy")
            np.save(filename, q)
            for name, symmetry in symmetries.items():
                ori = Microstructure.from_npy(filename, ori_repr="UnnormalizedQuaternion", symmetry=name).ori
                loaded = ori.to_quaternion()
                self.assertTrue(np.all(symmetry.in_fz(loaded, EPS=1e-9)), name)
                cos_half = [np.abs(np.sum(q * e.x, axis=-1)) for e in symmetry.apply_to_orientation(loaded)]
                np.testing.assert_allclose(np.max(cos_half, axis=0), 1, atol=1e-9, err_msg=name)

    def test_fundamental_zone(self):
        """Contains 1 / n_symmetries of all orientations, and an equivalent of every orientation."""
        n = 20000
        ori = Quaternion(tf.constant(random_quaternions(n)))
        for name, symmetry in symmetries.items():
            expected = 1 / symmetry.n_symmetries
            fraction = np.mean(symmetry.in_fz(ori))
            self.assertLess(abs(fraction - expected), 4 * (expected / n) ** 0.5, name)
            projected = symmetry.project_to_fz(ori)
            self.assertTrue(np.all(symmetry.in_fz(projected, EPS=1e-9)), name)
            cos_half = [np.abs(np.sum(e.x * projected.x, axis=-1)) for e in symmetry.apply_to_orientation(ori)]
            np.testing.assert_allclose(np.max(cos_half, axis=0), 1, atol=1e-9, err_msg=name)

    def test_ipf_colors(self):
        """The same for all equivalent orientations."""
        ori = Quaternion(tf.constant(random_quaternions(200)))
        for name, symmetry in symmetries.items():
            for equivalent in symmetry.apply_to_orientation(ori):
                np.testing.assert_allclose(symmetry.to_ipf(equivalent), symmetry.to_ipf(ori), atol=1e-6, err_msg=name)


if __name__ == "__main__":
    unittest.main()
