"""Synthetic data and a DMCR set-up shared by the tests."""

import copy
import tempfile

import numpy as np

import mcrpy
from mcrpy.reconstruct import setup_reconstruction
from mcrpy.src.DMCR import DMCR
from mcrpy.src.Symmetry import Cubic


def voronoi(shape, n_grains: int = 10, seed: int = 3):
    """Grain index of each pixel of a periodic Voronoi structure."""
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), axis=-1)
    distances = []
    for center in rng.uniform(0, 1, size=(n_grains, len(shape))) * np.array(shape):
        d = np.abs(grid - center)
        distances.append(np.sum(np.minimum(d, np.array(shape) - d) ** 2, axis=-1))
    return np.argmin(distances, axis=0)


def voronoi_quaternions(shape, n_grains: int = 10, noise: float = 0.02, seed: int = 3) -> np.ndarray:
    """Voronoi grains with random unit quaternions and small misorientations within the grains, (*shape, 4)."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n_grains, 4))
    q = (q / np.linalg.norm(q, axis=-1, keepdims=True))[voronoi(shape, n_grains, seed)]
    q = q + noise * rng.normal(size=q.shape)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def build_dmcr(reference: np.ndarray, descriptor_types, desired_shape, anisotropic: bool = False, **settings) -> DMCR:
    """Characterize the 2D reference (quaternions or phases) and set up a DMCR for desired_shape (2D or 3D) with a
    random initial microstructure (seed 0), ready for dmcr.opt.call_loss(dmcr.ms)."""
    descriptor_settings = dict(
        descriptor_types=list(descriptor_types),
        limit_to=settings.pop("limit_to", 4),
        n_shsh_terms=settings.pop("n_shsh_terms", 9),
        use_multigrid_descriptor=settings.get("use_multigrid_reconstruction", False),
        symmetry=Cubic,
        ori_repr="UnnormalizedQuaternion",
    )
    use_multiphase = settings.get("use_multiphase", False)
    ms = mcrpy.Microstructure(
        reference, use_multiphase=use_multiphase, ori_repr="UnnormalizedQuaternion", symmetry=Cubic
    )
    characterization = mcrpy.characterize(
        ms, settings=mcrpy.CharacterizationSettings(**descriptor_settings, use_multiphase=use_multiphase)
    )
    if anisotropic:
        for name in descriptor_types:
            characterization[name] = tuple(characterization[name] for _ in range(3))
    folder = tempfile.mkdtemp()
    settings = mcrpy.ReconstructionSettings(**descriptor_settings, data_folder=folder, target_folder=folder, **settings)
    settings, desired = setup_reconstruction(copy.deepcopy(characterization), desired_shape, settings, None)
    dmcr = DMCR(**vars(settings))
    dmcr.assign_desired_descriptor(desired)
    np.random.seed(0)
    dmcr.setup_optimization(desired_shape, dmcr._determine_mg_levels(desired, desired_shape), None, 0)
    return dmcr


def relative_error(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return np.abs(a - b).max() / np.abs(b).max()
