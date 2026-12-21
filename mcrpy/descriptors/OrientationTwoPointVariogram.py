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

import tensorflow as tf

from mcrpy.src import functions
from mcrpy.src import descriptor_factory
from mcrpy.descriptors.OrientationDescriptor import OrientationDescriptor


class OrientationTwoPointVariogram(OrientationDescriptor):
    """Periodic two-point variogram of each SHSH field Z, 0.5 <|Z(x + r) - Z(x)|^a> with a = variogram_order >= 1, for
    half of the lags |r_i| < limit_to without r = 0.

    a = 1 is the madogram. a = 2 is the semivariogram: the diagonal of OrientationThreePointVariogram, and equal to
    S(0) - S(r) of the auto-correlations in OrientationTwoPointCorrelations, to which it adds no information."""

    is_differentiable = True
    default_weight = 1.0
    required_orientation_representation = None  # none means SHSH

    @classmethod
    def make_orientation_descriptor(
        cls,
        desired_shape_2d=(64, 64),
        limit_to: int = 8,
        n_shsh_terms: int = None,
        variogram_order: float = 1.0,
        **kwargs,
    ) -> callable:
        assert variogram_order >= 1, "The gradient is infinite for variogram_order < 1"
        H, W = desired_shape_2d
        lags = [(0, j) for j in range(1, limit_to)]
        lags += [(i, j) for i in range(1, limit_to) for j in range(-limit_to + 1, limit_to)]

        @functions.function
        def model(shsh_input: tf.Tensor) -> tf.Tensor:
            z = tf.transpose(shsh_input[0, :, :, :n_shsh_terms], [2, 0, 1])
            d = tf.stack([tf.abs(tf.roll(z, shift=[-i % H, -j % W], axis=[1, 2]) - z) for i, j in lags], axis=1)
            if variogram_order != 1.0:
                d = d**variogram_order
            return 0.5 * tf.reshape(tf.reduce_mean(d, axis=[2, 3]), [-1])

        return model


def register() -> None:
    descriptor_factory.register("OrientationTwoPointVariogram", OrientationTwoPointVariogram)
