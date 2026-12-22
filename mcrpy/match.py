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

from __future__ import annotations

import argparse
import contextlib
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import logging
import subprocess
from typing import List, Tuple

from mcrpy.src import log

import numpy as np
import tensorflow as tf

with contextlib.suppress(Exception):
    tf.config.experimental.enable_tensor_float_32_execution(False)
# tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# print('#######################################################')
# print(tf.__version__)
# print(tf.config.list_physical_devices())
# print('#######################################################')

from mcrpy.characterize import characterize, save_characterization
from mcrpy.reconstruct import reconstruct, save_convergence_data, save_last_state
from mcrpy.src import fileutils
from mcrpy.src.Settings import MatchingSettings, CharacterizationSettings, ReconstructionSettings, select_subsettings
from mcrpy.src.Microstructure import Microstructure
from mcrpy.src.descriptor_factory import descriptor_choices


def main(args: argparse.Namespace):
    """Main function for matching script. This wraps some i/o around the match() function in order to make it usable
    via a command line interface and via a GUI. When mcrpy is used as a Python module directly, this main function is not called.
    """
    initial_microstructure, add_dimension = extract_args(args)
    settings = MatchingSettings(**vars(args))

    settings.target_folder = fileutils.create_target_folder(settings)
    log.setup_logging(settings.target_folder, settings)
    microstructure_filename = fileutils.copy_ms_to_target(settings.target_folder, settings)[0]
    microstructure = Microstructure.from_npy(
        microstructure_filename,
        use_multiphase=settings.use_multiphase,
        ori_repr=settings.ori_repr,
        symmetry=settings.symmetry,
    )

    # run matching
    characterization, convergence_data, last_frame = match(
        microstructure, add_dimension=add_dimension, initial_microstructure=initial_microstructure, settings=settings
    )

    # add settings to convergence data
    convergence_data["settings"] = settings

    # save results
    save_results(settings, microstructure_filename, characterization, convergence_data, last_frame)


def save_results(settings, microstructure_filename, characterization, convergence_data, last_frame):
    info_file_additive, information_additives, foldername = prepare_saving(settings, microstructure_filename)

    # save characterization
    save_characterization(characterization, info_file_additive, settings.target_folder)

    # derive base name from input microstructure filename and strip _characterization if present
    base = os.path.splitext(os.path.basename(microstructure_filename))[0]
    if base.endswith("_characterization"):
        base = base[: -len("_characterization")]

    # save convergence data and last state using derived names
    convergence_out = os.path.join(foldername, f"{base}_convergence_data{information_additives}.pickle")
    save_convergence_data(convergence_data, convergence_out)

    last_frame_out = os.path.join(foldername, f"{base}_reconstructed{information_additives}.npy")
    save_last_state(last_frame, last_frame_out)


def prepare_saving(settings, microstructure_filename):
    info_file_additive = (
        ".".join(os.path.split(microstructure_filename)[-1].split(".")[:-1])
        + "_"
        + (f"{settings.information}_" if settings.information is not None else "")
    )
    information_additives = "" if settings.information is None else f"_{settings.information}"
    foldername = settings.target_folder if settings.target_folder is not None else ""
    return info_file_additive, information_additives, foldername


def extract_args(args):
    initial_microstructure = (
        None
        if args.initial_microstructure_file is None
        else Microstructure.from_npy(
            args.initial_microstructure_file,
            use_multiphase=args.use_multiphase,
            ori_repr=args.ori_repr,
            symmetry=args.symmetry,
        )
    )
    del args.initial_microstructure_file
    add_dimension = args.add_dimension
    del args.add_dimension
    return initial_microstructure, add_dimension


@log.log_this
def match(
    microstructure: Microstructure,
    add_dimension: int = None,
    initial_microstructure: Microstructure = None,
    settings: MatchingSettings = None,
):
    """Match a microstructure by characterizing it and immediately reconstructing from the same descriptor. This is not really
    an application scenario, but helps in research and development. Also, it allows to check whether a certain set of descriptors
    and settings are suitable for reconstruction a certain type of microstructure. Under the hood, this function does nothing but
    calling characterize() and reconstruct() after each other. For an understanding of the settings for characterization and
    reconstruction, read the documentation of these two functions. As an extra argument, add_dimension can be passed. If this is
    set to an integer, the reconstruction adds add_dimension pixels as a third dimension to reconstruct a 3d microstructure from
    descriptors that are computed on a 2d slice. For more information on the 2D-to-3D reconstruction, read Seibert et al,
    Descriptor-based reconstruction of three-dimensional microstructures through gradient-based optimization, Acta Materialia,
    2022."""
    settings = setup_settings(microstructure, settings)

    # prepare characterization
    characterization_settings = select_subsettings(settings, CharacterizationSettings)

    # run characterization
    characterization = characterize(microstructure, settings=characterization_settings)

    desired_shape, reconstruction_settings = setup_reconstruction(microstructure, add_dimension, settings)

    # run reconstruction
    convergence_data, last_frame = reconstruct(
        characterization, desired_shape, settings=reconstruction_settings, initial_microstructure=initial_microstructure
    )
    return characterization, convergence_data, last_frame


def setup_reconstruction(microstructure, add_dimension, settings):
    desired_shape = microstructure.spatial_shape
    if add_dimension is not None:
        if microstructure.is_3D:
            raise ValueError("Provided settings for add_dimension, but microstructure is " + "already 3D.")
        elif len(desired_shape) == 2:
            desired_shape = tuple(list(desired_shape) + [add_dimension])
        else:
            raise ValueError
    reconstruction_settings = select_subsettings(settings, ReconstructionSettings)
    return desired_shape, reconstruction_settings


def setup_settings(microstructure, settings):
    if settings is None:
        settings = MatchingSettings()
    if settings.grey_values and settings.use_multiphase:
        raise ValueError("Cannot set both grey_values and use_multiphase!")
    if microstructure.n_phases > 2 and not settings.use_multiphase:
        raise ValueError(f"Microstructure has {microstructure.n_phases} phases, but use_multiphase is False!")
    return settings


def cli_main():
    parser = argparse.ArgumentParser(
        description="Match a given microstructure by characterising and then reconstructing it."
    )
    parser.add_argument(
        "--microstructure_filenames",
        nargs="+",
        type=str,
        help="File of MS that shall be matched",
        default=["example_microstructures/pymks_ms_64x64_2.npy"],
    )
    parser.add_argument(
        "--initial_microstructure_file",
        type=str,
        help="Microstructure to initializa with. If None, random initialization is used",
        default=None,
    )
    parser.add_argument(
        "--data_folder", type=str, help="Results folder. If None, default with timestamp.", default="results"
    )
    parser.add_argument(
        "--descriptor_types",
        nargs="+",
        type=str,
        help="Descriptor types (list)",
        default=["Correlations"],
        choices=descriptor_choices,
    )
    parser.add_argument(
        "--descriptor_weights",
        nargs="+",
        type=float,
        help="Descriptor weights (list), normalized by the norm of each desired descriptor. Default: 1 each.",
        default=None,
    )
    parser.add_argument(
        "--optimizer_type", type=str, help="Optimizer type defined in optimizer plugins.", default="LBFGSB"
    )
    parser.add_argument("--loss_type", type=str, help="Loss type defined in loss plugins.", default="MSE")
    parser.add_argument("--nl_method", type=str, help="Nonlinearity method.", default="relu")
    parser.add_argument(
        "--gram_weights_filename", type=str, help="Gram weigths filename wo path.", default="vgg19_normalized.pkl"
    )
    parser.add_argument("--learning_rate", type=float, help="Learning rate of optimizer.", default=0.01)
    parser.add_argument("--beta_1", type=float, help="beta_1 parameter of optimizer.", default=0.9)
    parser.add_argument("--beta_2", type=float, help="beta_2 parameter of optimizer.", default=0.999)
    parser.add_argument("--rho", type=float, help="rho parameter of optimizer.", default=0.9)
    parser.add_argument("--momentum", type=float, help="momentum parameter of optimizer.", default=0.0)
    parser.add_argument(
        "--limit_to", type=int, help="Limit in pixels to which to limit the characterisation metrics.", default=16
    )
    parser.add_argument(
        "--threshold_steepness",
        type=float,
        help="Steepness of soft threshold function. Regularisation parameter.",
        default=10,
    )
    parser.add_argument("--initial_temperature", type=float, help="Initial temperature for annealing", default=0.0001)
    parser.add_argument("--final_temperature", type=float, help="Final temperature for annealing", default=None)
    parser.add_argument("--cooldown_factor", type=float, help="Cooldown factor for annealing", default=0.9)
    parser.add_argument("--mutation_rule", type=str, help="Mutation rule for YT", default="relaxed_neighbor")
    parser.add_argument(
        "--acceptance_distribution", type=str, help="Acceptance distribution for YT", default="zero_tolerance"
    )
    parser.add_argument(
        "--no_lbfgs_bounds",
        dest="lbfgs_bounds",
        action="store_false",
        help="LBFGSB and LBFGSGPU without the bounds [-1, 1] for orientations and [0, 1] for phases.",
    )
    parser.set_defaults(lbfgs_bounds=True)
    parser.add_argument(
        "--lbfgs_memory",
        type=int,
        help="LBFGSGPU: number of previous steps used to approximate the curvature. Lower it to save GPU memory.",
        default=10,
    )
    parser.add_argument("--max_iter", type=int, help="Maximum number of iterations.", default=500)
    parser.add_argument("--ori_repr", type=str, help="Orientation representation.", default="Rodrigues")
    parser.add_argument(
        "--n_shsh_terms",
        type=int,
        help="Number of expansion terms in SHSH. Complete orders: 9 or 22 for cubic, 5, 14 or 40 for hexagonal and "
        "5, 23, 34 or 60 for tetragonal symmetry.",
        default=9,
    )
    parser.add_argument("--convergence_data_steps", type=int, help="Each x steps write data", default=10)
    parser.add_argument("--outfile_data_steps", type=int, help="Each x steps write data to disk", default=None)
    parser.add_argument("--add_dimension", type=int, help="Add dimension. Value in pixels or None", default=None)
    parser.add_argument("--tolerance", type=float, help="Resonctruction tolerance.", default=1e-10)
    parser.add_argument("--oor_multiplier", type=float, help="Penalty weight for OOR in loss", default=1000.0)
    parser.add_argument(
        "--phase_sum_multiplier", type=float, help="Penalty weight for phase sum in loss", default=1000.0
    )
    parser.add_argument("--slice_mode", type=str, help="Average or sample slices?", default="average")
    parser.add_argument(
        "--symmetry",
        type=str,
        help="Crystal symmetry if orientations are considered: cubic, hexagonal or tetragonal. Default is None.",
        default=None,
    )
    parser.add_argument(
        "--information", type=str, help="Information that is added to files that are written.", default=None
    )
    parser.add_argument("--logfile_name", type=str, help="Name of logfile w/o extension.", default="logfile")
    parser.add_argument("--logging_level", type=int, help="Logging level.", default=logging.INFO)
    parser.add_argument("--logfile_date", dest="logfile_date", action="store_true")
    parser.set_defaults(logfile_date=False)
    parser.add_argument("--non_periodic", dest="periodic", action="store_false")
    parser.set_defaults(periodic=True)
    parser.add_argument("--full_3d", dest="full_3d", action="store_true")
    parser.set_defaults(full_3d=False)
    parser.add_argument("--grey_values", dest="grey_values", action="store_true")
    parser.set_defaults(grey_values=False)
    parser.add_argument("--isotropic", dest="isotropic", action="store_true")
    parser.set_defaults(isotropic=False)
    parser.add_argument("--use_multiphase", dest="use_multiphase", action="store_true")
    parser.set_defaults(use_multiphase=False)
    parser.add_argument("--no_multigrid_descriptor", dest="use_multigrid_descriptor", action="store_false")
    parser.set_defaults(use_multigrid_descriptor=True)
    parser.add_argument("--use_multigrid_reconstruction", dest="use_multigrid_reconstruction", action="store_true")
    parser.set_defaults(use_multigrid_reconstruction=False)
    parser.add_argument("--greedy", dest="greedy", action="store_true")
    parser.set_defaults(greedy=False)
    parser.add_argument("--profile", dest="profile", action="store_true")
    parser.set_defaults(profile=False)
    parser.add_argument(
        "--batch_size",
        type=float,
        help="Batch size for greedy optimization in 3D, ie how many slices are considered per step",
        default=1,
    )
    parser.add_argument(
        "--jit_compile", dest="jit_compile", action="store_true", help="Compile loss and gradient with XLA."
    )
    parser.set_defaults(jit_compile=False)
    parser.add_argument(
        "--slice_batch_pixels",
        type=int,
        help="3D: maximum number of pixels evaluated at once. For n slices of h x w pixels use n*h*w. "
        "Increase it if your hardware allows, lower it to save memory.",
        default=1 * 128 * 128,
    )
    parser.add_argument(
        "--seed", type=int, help="Seed of all random numbers. Default is None: different in every run.", default=None
    )
    parser.add_argument(
        "--max_iter_per_level",
        nargs="+",
        type=int,
        help="Multigrid reconstruction: max_iter of each level, coarse to fine (list). Default is max_iter for all.",
        default=None,
    )
    parser.add_argument(
        "--start_level",
        type=int,
        help="Multigrid reconstruction: skip the levels coarser than this one, 0 is the finest. Useful to continue "
        "from an initial microstructure. Default is None: start at the coarsest.",
        default=None,
    )
    parser.add_argument(
        "--minimal_resolution",
        type=int,
        help="Multigrid reconstruction: the coarsest level has at least twice this many pixels per side. Coarser levels "
        "of the descriptors are not used. Default is limit_to.",
        default=None,
    )
    parser.add_argument(
        "--upsampling",
        type=str,
        help="Multigrid reconstruction: interpolation to the next level. nearest copies pixels, so that no new "
        "orientations or phase values are created at boundaries.",
        default="linear",
        choices=["linear", "nearest"],
    )
    parser.add_argument(
        "--no_raw_data",
        dest="keep_raw_data",
        action="store_false",
        help="Store only the resulting microstructure in the convergence data, not one every convergence_data_steps. "
        "Saves GPU memory in 3D.",
    )
    parser.set_defaults(keep_raw_data=True)
    parser.add_argument(
        "--component_data_steps",
        type=int,
        help="Each x steps store the term of each descriptor in the loss. Default is None: never.",
        default=None,
    )
    parser.add_argument(
        "--stop_window",
        type=int,
        help="Early stopping: end a multigrid level once the best loss improved by less than stop_rtol over this many "
        "evaluations. max_iter stays the upper limit. Not for TNC. Default is None: off.",
        default=None,
    )
    parser.add_argument(
        "--stop_rtol",
        type=float,
        help="Early stopping: improvement of the best loss over stop_window, relative to its value.",
        default=0.01,
    )
    args = parser.parse_args()
    main(args)


if __name__ == "__main__":
    cli_main()
