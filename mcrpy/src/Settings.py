"""
Copyright 10/2020 - 04/2021 Paul Seibert for Diploma Thesis at TU Dresden
Copyright 05/2021 - 12/2021 TU Dresden (Paul Seibert as Scientific Assistant)
Copyright 2022 TU Dresden (Paul Seibert as Scientific Employee)

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from dataclasses import dataclass, field
import logging
from typing import Any, List, Tuple, Union


@dataclass
class CommonSettings:
    data_folder: str = None
    target_folder: str = None
    information: str = None
    logfile_name: str = "logfile"
    logging_level: int = logging.INFO
    logfile_date: bool = False


@dataclass
class DescriptorSettings:
    descriptor_types: List[str] = field(default_factory=lambda: ["Correlations"])
    ori_repr: str = "Rodrigues"
    n_shsh_terms: int = 9
    slice_mode: str = "average"
    nl_method: str = "relu"
    full_3d: bool = False
    limit_to: int = 16
    threshold_steepness: float = 10.0
    grey_values: bool = False
    use_multigrid_descriptor: bool = True
    isotropic: bool = False
    periodic: bool = True
    gram_weights_filename: str = "vgg19_normalized.pkl"
    symmetry: Any = None
    twopoint_include_constant: bool = True  # OrientationTwoPointCorrelations: also the ODF coefficients
    variogram_order: float = 1.0  # OrientationTwoPointVariogram: a in 0.5 <|dZ|^a>, 1 = madogram, 2 = semivariogram
    variation_moments: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)  # OrientationVariationMoments: p in <|dZ|^p>
    variation_moments_epsilon: float = 1e-3  # OrientationVariationMoments: smoothing of |dZ|^p at 0
    # OrientationDisorientationDistribution: thresholds in degrees, sigmoid width / threshold
    disorientation_thresholds: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0, 45.0)
    disorientation_softness: Union[float, Tuple[float, ...]] = 0.25

    def __post_init__(self):
        if "GramMatrices" in self.descriptor_types or "OrientationGramMatrices" in self.descriptor_types:
            assert self.limit_to >= 16, "Gram Matrices require limit of 16 due to CNN architecture"


@dataclass
class OptimizerSettings:
    optimizer_type: str = "LBFGSB"
    learning_rate: float = 0.01
    beta_1: float = 0.9
    beta_2: float = 0.999
    rho: float = 0.95
    momentum: float = 0.0
    initial_temperature: float = 0.0001
    final_temperature: float = None
    cooldown_factor: float = 0.9
    mutation_rule: str = "relaxed_neighbor"
    acceptance_distribution: str = "zero_tolerance"
    lbfgs_bounds: bool = True  # LBFGSB, LBFGSGPU: bounds [-1, 1] for orientations, [0, 1] for phases
    lbfgs_memory: int = 10  # LBFGSGPU: number of previous steps used to approximate the curvature


@dataclass
class LossSettings:
    loss_type: str = "MSE"
    descriptor_weights: List[float] = None  # normalized by the norm of each desired descriptor, None: 1 each
    oor_multiplier: float = 1000.0
    phase_sum_multiplier: float = 1000.0


@dataclass
class CharacterizationSettings(CommonSettings, DescriptorSettings):
    microstructure_filenames: List[str] = None
    use_multiphase: bool = True


@dataclass
class ReconstructionSettings(CommonSettings, OptimizerSettings, LossSettings, DescriptorSettings):
    descriptor_filename: str = None
    max_iter: int = 500
    convergence_data_steps: int = 50
    outfile_data_steps: int = None
    tolerance: float = 1e-12
    use_multigrid_reconstruction: bool = False
    use_multiphase: bool = False
    greedy: bool = False
    batch_size: float = 1
    profile: bool = False
    jit_compile: bool = False  # compile loss and gradient with XLA
    slice_batch_pixels: int = 1 * 128 * 128  # 3D: max. pixels evaluated at once, n*h*w for n slices of h x w
    seed: int = None  # of all random numbers, None: different in every run
    max_iter_per_level: List[int] = None  # multigrid: max_iter of each level, coarse to fine
    start_level: int = None  # multigrid: skip the coarser levels, 0 is the finest
    minimal_resolution: int = None  # multigrid: half the pixels per side of the coarsest level, None: limit_to
    upsampling: str = "linear"  # multigrid: interpolation to the next level, "linear" or "nearest"
    keep_raw_data: bool = True  # store the microstructure every convergence_data_steps, not only the result
    component_data_steps: int = None  # store the term of each descriptor in the loss every x steps
    stop_window: int = None  # end a level once the best loss improved by < stop_rtol over this many steps, None: off
    stop_rtol: float = 0.01  # early stopping: relative improvement of the best loss, see stop_window


@dataclass
class MatchingSettings(CharacterizationSettings, ReconstructionSettings):
    add_dimension: int = None
    use_multiphase: bool = False


def select_subsettings(from_settings, to_settings_class):
    from_settings_dict = from_settings if isinstance(from_settings, dict) else vars(from_settings)
    dummy_settings_dict = vars(to_settings_class())
    for k in dummy_settings_dict:
        if k in from_settings_dict:
            dummy_settings_dict[k] = from_settings_dict[k]
    return to_settings_class(**dummy_settings_dict)
