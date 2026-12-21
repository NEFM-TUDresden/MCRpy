"""
Copyright 2026 TU Dresden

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

import logging
from typing import Callable, List

import numpy as np
import tensorflow as tf

from mcrpy.src import functions
from mcrpy.src import descriptor_factory
from mcrpy.descriptors.OrientationDescriptor import OrientationDescriptor
from mcrpy.orientation import UnnormalizedQuaternion
from mcrpy.src.Symmetry import Cubic, Symmetry


class OrientationDisorientationDistribution(OrientationDescriptor):
    """Fraction of pixel pairs whose disorientation angle exceeds each threshold in disorientation_thresholds (in
    degrees), per lag and direction. Each step is smoothed by a sigmoid of width disorientation_softness * threshold
    (one value, or one per threshold).

    Multigrid level l uses pairs that are 2^l pixels apart along the axes, because averaging orientations across a 
    boundary has no meaning. The comparison is relative: (current - desired) / (desired + disorientation_floor)."""

    is_differentiable = True
    default_weight = 1.0
    required_orientation_representation = UnnormalizedQuaternion
    directions = ((1, 0), (0, 1), (1, 1), (1, -1))

    @staticmethod
    def make_pair_distribution(thresholds, softness, symmetry: Symmetry, delta: float = 1e-6) -> Callable:
        """Makes a function of the unit quaternions and a shift in pixels. delta keeps the gradient finite at 0."""
        operations = np.stack([s.x.numpy().reshape(4) for s in symmetry.symmetry_operations])
        operations_conj = tf.constant((operations * np.array([1.0, -1.0, -1.0, -1.0])).T, dtype=tf.float64)
        thresholds = np.radians(thresholds)
        widths = thresholds * np.asarray(softness)

        def misorientation(a: tf.Tensor, b: tf.Tensor) -> tf.Tensor:
            """conj(a) * b"""
            a0, av = a[..., :1], -a[..., 1:]
            b0, bv = b[..., :1], b[..., 1:]
            scalar = a0 * b0 - tf.reduce_sum(av * bv, -1, keepdims=True)
            return tf.concat([scalar, a0 * bv + b0 * av + tf.linalg.cross(av, bv)], -1)

        def distribution(q: tf.Tensor, shift: List[int]) -> tf.Tensor:
            neighbour = tf.roll(q, [-s for s in shift], axis=[1, 2])
            equivalents = tf.tensordot(misorientation(q, neighbour), operations_conj, axes=1)
            cos_half = tf.reduce_max(tf.abs(equivalents), axis=-1)
            angle = 2.0 * tf.math.atan2(tf.sqrt(tf.nn.relu(1.0 - tf.square(cos_half)) + delta**2), cos_half)
            return tf.reduce_mean(tf.sigmoid((tf.reshape(angle, [-1, 1]) - thresholds) / widths), axis=0)

        return distribution

    @classmethod
    def make_lag_descriptor(
        cls,
        lags: List[int],
        # ToDo: explore alternative threshold values
        disorientation_thresholds=(0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 30.0, 45.0),
        disorientation_softness=0.25,
        symmetry: Symmetry = Cubic,
        **kwargs,
    ) -> Callable:
        distribution = cls.make_pair_distribution(disorientation_thresholds, disorientation_softness, symmetry)

        @functions.function
        def model(x) -> tf.Tensor:
            q = x.astype(UnnormalizedQuaternion).x
            q = q / tf.norm(q, axis=-1, keepdims=True)
            return tf.stack([tf.stack([distribution(q, [lag * c for c in d]) for d in cls.directions]) for lag in lags])

        return model

    @classmethod
    def make_singlegrid_descriptor(cls, **kwargs) -> Callable:
        return cls.make_lag_descriptor([1], **kwargs)

    @classmethod
    def make_multigrid_descriptor(cls, desired_shape_2d=None, limit_to: int = 8, **kwargs) -> Callable:
        mg_levels = int(np.floor(np.log(min(desired_shape_2d) / limit_to) / np.log(2)))
        logging.info(f"Could create all {mg_levels} MG levels")
        return cls.make_lag_descriptor([2**level for level in range(mg_levels)], **kwargs)

    @classmethod
    def make_comparison(cls, disorientation_floor: float = 0.01, **kwargs) -> Callable:
        @functions.function
        def compare(x, y):
            return (x - y) / (y + disorientation_floor)

        return compare


def register() -> None:
    descriptor_factory.register("OrientationDisorientationDistribution", OrientationDisorientationDistribution)
