"""Whole reconstructions: fundamental zone."""

import tempfile
import unittest
from unittest import mock

import numpy as np

import mcrpy
from mcrpy.src.DMCR import DMCR
from mcrpy.src.Symmetry import Cubic

from helpers import voronoi_quaternions

QUATERNIONS = voronoi_quaternions((32, 32))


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


if __name__ == "__main__":
    unittest.main()
