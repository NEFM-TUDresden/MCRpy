"""Whole reconstructions: fundamental zone, seed and multigrid levels."""

import tempfile
import unittest
from unittest import mock

import numpy as np

import mcrpy
from mcrpy.src.DMCR import DMCR
from mcrpy.src.Symmetry import Cubic

from helpers import build_dmcr, voronoi, voronoi_quaternions

QUATERNIONS = voronoi_quaternions((32, 32))
PHASES = voronoi((32, 32)) % 2


def reconstruct(reference, descriptor_types, shape=(32, 32), **settings):
    """Characterize the reference and reconstruct it. Returns the convergence data and the result."""
    common = dict(limit_to=4, symmetry=Cubic, ori_repr="UnnormalizedQuaternion")
    ms = mcrpy.Microstructure(reference.copy(), ori_repr="UnnormalizedQuaternion", symmetry=Cubic)
    characterized = descriptor_types + (["VolumeFractions"] if ms.has_phases else [])
    characterization = mcrpy.characterize(
        ms, settings=mcrpy.CharacterizationSettings(**common, descriptor_types=characterized, use_multiphase=False)
    )
    folder = tempfile.mkdtemp()
    settings = mcrpy.ReconstructionSettings(
        **common, descriptor_types=descriptor_types, data_folder=folder, target_folder=folder, **settings
    )
    return mcrpy.reconstruct(characterization, shape, settings=settings)


def losses(data) -> np.ndarray:
    return np.array([float(loss) for _, loss in data["line_data"]])


class TestFundamentalZone(unittest.TestCase):
    def test_multigrid(self):
        """The orientations are in the fundamental zone before each interpolation and in the result."""
        resample = DMCR.resample_microstructure
        with mock.patch.object(DMCR, "resample_microstructure", autospec=True, side_effect=resample) as calls:
            _, result = reconstruct(
                QUATERNIONS, ["OrientationVariationMoments"], max_iter=30, use_multigrid_reconstruction=True
            )
        self.assertEqual(calls.call_count, 2)
        for ms in [call.args[1] for call in calls.call_args_list] + [result]:
            self.assertTrue(np.all(Cubic.in_fz(ms.ori, EPS=1e-9)))


class TestSeed(unittest.TestCase):
    def check(self, *args, **settings):
        """Same losses with the same seed only."""
        a, b, c = (losses(reconstruct(*args, seed=seed, **settings)[0]) for seed in (1, 1, 2))
        np.testing.assert_allclose(a, b, rtol=1e-9)
        self.assertGreater(np.abs(a - c).max(), 1e-6 * a.max())

    def test_initial_microstructure(self):
        self.check(PHASES, ["Correlations"], max_iter=5)

    def test_simulated_annealing(self):
        self.check(PHASES, ["Correlations"], max_iter=30, optimizer_type="SimulatedAnnealing")

    def test_greedy(self):
        self.check(PHASES, ["Variation"], (16, 16, 16), max_iter=5, optimizer_type="Adam", greedy=True)


class TestMultigrid(unittest.TestCase):
    def levels(self, **settings):
        """Pixels per side and number of evaluations of each level."""
        data, _ = reconstruct(
            PHASES,
            ["Correlations"],
            use_multigrid_reconstruction=True,
            optimizer_type="LBFGSGPU",
            convergence_data_steps=1,
            **settings,
        )
        sides = [ms.spatial_shape[0] for ms in data["raw_data"][:-1]]  # the last one is the result
        return [(side, sides.count(side)) for side in sorted(set(sides))]

    def test_levels(self):
        self.assertEqual(self.levels(max_iter=3), [(8, 3), (16, 3), (32, 3)])
        self.assertEqual(self.levels(max_iter_per_level=[5, 4, 3]), [(8, 5), (16, 4), (32, 3)])
        self.assertEqual(self.levels(max_iter_per_level=[4, 3], start_level=1), [(16, 4), (32, 3)])
        self.assertEqual(self.levels(max_iter=3, minimal_resolution=8), [(16, 3), (32, 3)])

    def test_wrong_levels(self):
        for settings in (
            dict(minimal_resolution=32),
            dict(start_level=3),
            dict(max_iter_per_level=[5, 4]),
            dict(max_iter_per_level=[5], start_level=1),
        ):
            with self.assertRaises(ValueError):
                self.levels(**settings)

    def test_upsampling(self):
        """nearest copies each pixel, linear does not."""
        x = QUATERNIONS[:16, :16]
        ms = mcrpy.Microstructure(x.copy(), ori_repr="UnnormalizedQuaternion", symmetry=Cubic)
        for upsampling in ("nearest", "linear"):
            dmcr = build_dmcr(QUATERNIONS, ["OrientationVariationMoments"], (32, 32), upsampling=upsampling)
            copied = np.repeat(np.repeat(ms.x.numpy(), 2, axis=1), 2, axis=2)
            self.assertEqual(np.array_equal(dmcr.resample_microstructure(ms), copied), upsampling == "nearest")


if __name__ == "__main__":
    unittest.main()
