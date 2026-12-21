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

from typing import Callable, Tuple

import tensorflow as tf

from mcrpy.src import functions
from mcrpy.src import descriptor_factory
from mcrpy.descriptors.OrientationDescriptor import OrientationDescriptor
from mcrpy.descriptors.Descriptor import make_image_padder


class OrientationVariationMoments(OrientationDescriptor):
    """Mean of |dZ|^p of the differences dZ between neighbouring pixels of each SHSH field, for every p in
    variation_moments.

    This generalizes the phase descriptor Variation. p = 1 is the same mean variation, applied to each SHSH field. A
    phase indicator only jumps between 0 and 1, so that all p give the same value. The SHSH fields jump by any amount,
    and p = 1 cannot differentiate between a few large jumps, like grain boundaries, and many small steps. Adding
    several moments p can do this.

    |dZ|^p is smoothed as (dZ^2 + eps^2)^(p/2) - eps^p with eps = variation_moments_epsilon. The comparison is
    relative, so that all moments have the same scale."""

    is_differentiable = True
    default_weight = 1.0
    required_orientation_representation = None  # none means SHSH

    @classmethod
    def make_orientation_descriptor(
        cls,
        variation_moments: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0),  # ToDo: Check alternative values for moments
        variation_moments_epsilon: float = 1e-3,
        **kwargs,
    ) -> Callable:
        tile_img = make_image_padder(1, 1)
        eps = variation_moments_epsilon

        @functions.function
        def moments(img: tf.Tensor) -> tf.Tensor:
            img_tiled = tile_img(tf.expand_dims(img, axis=-1))
            d_vertical = tf.reshape(img_tiled[:, 1:, :, :] - img_tiled[:, :-1, :, :], [-1])
            d_horizontal = tf.reshape(img_tiled[:, :, 1:, :] - img_tiled[:, :, :-1, :], [-1])
            d2 = tf.square(tf.concat([d_vertical, d_horizontal], 0))
            n_pixels = tf.cast(tf.math.reduce_prod(tf.shape(img)), tf.float64)
            return tf.stack(
                [tf.reduce_sum(tf.pow(d2 + eps**2, 0.5 * p) - eps**p) / n_pixels for p in variation_moments]
            )

        @functions.function
        def model(x: tf.Tensor) -> tf.Tensor:
            return tf.concat([moments(x[:, :, :, i]) for i in range(x.shape[-1])], 0)

        return model

    @classmethod
    def make_comparison(cls, **kwargs):
        @functions.function
        def compare(x, y):
            return x / y - 1.0

        return compare


def register() -> None:
    descriptor_factory.register("OrientationVariationMoments", OrientationVariationMoments)
