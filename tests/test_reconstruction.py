"""Whole reconstructions: fundamental zone, seed, multigrid levels, the stored convergence data and early stopping.
Also the normalized descriptor weights."""

import logging
import tempfile
import unittest
from unittest import mock

import numpy as np

import mcrpy
from mcrpy.optimizers.SPOptimizer import SPOptimizer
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


class TestConvergenceData(unittest.TestCase):
    def test_no_raw_data(self):
        """Only the result is stored, but the losses of all iterations."""
        for keep_raw_data in (True, False):
            data, result = reconstruct(
                PHASES, ["Correlations"], max_iter=5, convergence_data_steps=2, seed=0, keep_raw_data=keep_raw_data
            )
            self.assertEqual(len(data["raw_data"]), len(data["scatter_data"]))
            self.assertGreaterEqual(len(data["line_data"]), 6)
            self.assertEqual(len(data["raw_data"]) > 1, keep_raw_data)
            np.testing.assert_array_equal(data["raw_data"][-1].x, result.x)

    def check_components(self, *args, **settings):
        """The terms of the descriptors add up to the loss, also after the final projection to the fundamental zone."""
        data, _ = reconstruct(*args, component_data_steps=2, **settings)
        components = data["component_data"]
        self.assertEqual(components.shape[1], 3 + len(args[1]))
        self.assertTrue(np.all(components[:, 3:] > 0))
        np.testing.assert_allclose(components[:, 3:].sum(axis=1), components[:, 2], rtol=1e-9)

    def test_components_phases(self):
        self.check_components(PHASES, ["Correlations", "Variation"], max_iter=5, use_multigrid_reconstruction=True)

    def test_components_3d(self):
        self.check_components(PHASES, ["Correlations", "Variation"], (16, 16, 16), max_iter=4)

    def test_components_orientations(self):
        types = ["OrientationTwoPointCorrelations", "OrientationVariationMoments"]
        self.check_components(QUATERNIONS, types, max_iter=30, optimizer_type="LBFGSGPU")

    def test_components_greedy(self):
        """Of all slices, and the run is the same as without them."""
        args = (PHASES, ["Correlations", "Variation"], (16, 16, 16))
        settings = dict(max_iter=4, optimizer_type="Adam", greedy=True, seed=0)
        data, _ = reconstruct(*args, component_data_steps=2, **settings)
        np.testing.assert_array_equal(losses(data), losses(reconstruct(*args, **settings)[0]))
        components = data["component_data"]
        full, _ = reconstruct(*args, component_data_steps=1, **{**settings, "greedy": False})
        np.testing.assert_allclose(components[0, 3:], full["component_data"][0, 3:], rtol=1e-9)


def level_lengths(data) -> list:
    """Evaluations of each multigrid level: n_iter starts again on each level, the last entry is the result."""
    iters = [n for n, _ in data["line_data"][:-1]]
    starts = [i for i, n in enumerate(iters) if i == 0 or n <= iters[i - 1]]
    return [end - start for start, end in zip(starts, starts[1:] + [len(iters)])]


class TestEarlyStopping(unittest.TestCase):
    def test_rule(self):
        """The level ends at the first evaluation at which the best loss improved by less than stop_rtol of its value
        over the last stop_window evaluations."""
        settings = dict(max_iter=200, optimizer_type="LBFGSGPU", stop_window=10, stop_rtol=0.3, seed=0)
        data, _ = reconstruct(PHASES, ["Correlations"], **settings)
        best = np.minimum.accumulate(losses(data)[:-1])
        stop = next(i for i in range(10, len(best)) if best[i - 10] - best[i] < 0.3 * best[i])
        self.assertEqual(len(best), stop + 1)
        self.assertLess(len(best), 200)

    def lengths(self, optimizer_type, **settings) -> list:
        """Evaluations of each level with a stop_rtol so large that every level stops at evaluation stop_window."""
        settings = dict(max_iter=40, optimizer_type=optimizer_type, stop_window=5, stop_rtol=1e3, **settings)
        return level_lengths(reconstruct(PHASES, ["Correlations"], **settings)[0])

    def test_lbfgsgpu(self):
        self.assertEqual(self.lengths("LBFGSGPU", use_multigrid_reconstruction=True), [6, 6, 6])

    def test_adam(self):
        self.assertEqual(self.lengths("Adam"), [6])

    def test_simulated_annealing(self):
        self.assertEqual(self.lengths("SimulatedAnnealing"), [7])  # its first callback comes after one step

    def test_lbfgsb(self):
        (length,) = self.lengths("LBFGSB")
        self.assertTrue(6 <= length < 20, length)  # SciPy ends the current iteration first

    def test_default_lbfgsb(self):
        """Without early stopping, the SciPy callback changes nothing."""
        settings = dict(max_iter=30, optimizer_type="LBFGSB", seed=0)
        data, _ = reconstruct(PHASES, ["Correlations"], **settings)
        with mock.patch.object(SPOptimizer, "stop_at_max_iter", lambda *_: None):
            unchanged, _ = reconstruct(PHASES, ["Correlations"], **settings)
        np.testing.assert_array_equal(losses(data), losses(unchanged))

    def test_tnc(self):
        with mock.patch.object(logging, "warning") as warning:  # mcrpy replaces the handlers of the root logger
            reconstruct(PHASES, ["Correlations"], max_iter=10, optimizer_type="TNC", stop_window=5)
        warning.assert_any_call("TNC cannot stop early, it runs max_iter evaluations")


class TestDescriptorWeights(unittest.TestCase):
    def test_default(self):
        self.assertEqual(DMCR(descriptor_types=["Correlations", "Variation"]).descriptor_weights, [1.0, 1.0])

    def test_normalized(self):
        """Divided by the norm of each desired descriptor, by the mean norm of the directions if anisotropic."""
        dmcr = DMCR(descriptor_types=["Correlations", "Variation"], descriptor_weights=[2.0, 3.0])
        dmcr.assign_desired_descriptor([np.full((1, 1, 4), 0.5), np.array([[[3.0, 4.0]]])])
        np.testing.assert_allclose(dmcr._normalized_weights(), [2.0, 3.0 / 5.0])
        dmcr.assign_desired_descriptor([(np.ones(4), np.ones(16)), (np.ones(1), np.ones(9))])
        np.testing.assert_allclose(dmcr._normalized_weights(), [2.0 / 3.0, 3.0 / 2.0])

    def test_zero(self):
        dmcr = DMCR(descriptor_types=["Correlations", "Variation"])
        dmcr.assign_desired_descriptor([np.ones(4), np.zeros(2)])
        with self.assertRaisesRegex(ValueError, "Variation is zero"):
            dmcr._normalized_weights()


if __name__ == "__main__":
    unittest.main()
