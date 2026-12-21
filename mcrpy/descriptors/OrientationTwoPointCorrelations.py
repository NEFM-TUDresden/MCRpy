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

import itertools

import tensorflow as tf

from mcrpy.src import functions
from mcrpy.src import descriptor_factory
from mcrpy.descriptors.OrientationDescriptor import OrientationDescriptor


class OrientationTwoPointCorrelations(OrientationDescriptor):
    """Periodic two-point auto- and cross-correlations of the SHSH fields, S_ab(r) = <Z_a(x) Z_b(x + r)> for lags
    |r_i| < limit_to, as a flat vector without redundant values: S_aa(r) = S_aa(-r) for half of the lags, S_ab with
    a < b for all lags. twopoint_include_constant adds the constant harmonic Z_0 = 1, i.e. S_0a(r) = <Z_a>, which are
    the coefficients of the ODF."""

    is_differentiable = True
    default_weight = 1.0
    required_orientation_representation = None  # none means SHSH

    @classmethod
    def make_orientation_descriptor(
        cls,
        desired_shape_2d=(64, 64),
        limit_to: int = 8,
        n_shsh_terms: int = None,
        twopoint_include_constant: bool = True,
        **kwargs,
    ) -> callable:
        H, W = desired_shape_2d
        width = 2 * limit_to - 1
        assert width <= min(H, W), "The lag window is larger than the microstructure, choose a smaller limit_to"
        lag_zero = (width**2 - 1) // 2  # the lags from here on are the half window

        pairs = list(itertools.combinations(range(n_shsh_terms), 2))
        pair_a = [a for a, _ in pairs]
        pair_b = [b for _, b in pairs]

        def correlate(fa: tf.Tensor, fb: tf.Tensor) -> tf.Tensor:
            """Correlations of the fields with the spectra fa and fb, (n, width**2)."""
            s = tf.signal.irfft2d(tf.math.conj(fa) * fb, fft_length=[H, W]) / (H * W)
            s = tf.roll(s, shift=[limit_to - 1, limit_to - 1], axis=[1, 2])[:, :width, :width]
            return tf.reshape(s, [-1, width**2])

        @functions.function
        def model(shsh_input: tf.Tensor) -> tf.Tensor:
            fields = tf.transpose(shsh_input[0, :, :, :n_shsh_terms], [2, 0, 1])
            spectra = tf.signal.rfft2d(fields)
            parts = [tf.reshape(correlate(spectra, spectra)[:, lag_zero:], [-1])]
            if pairs:
                parts.append(tf.reshape(correlate(tf.gather(spectra, pair_a), tf.gather(spectra, pair_b)), [-1]))
            if twopoint_include_constant:  # repeated for every lag, like the other pairs
                means = tf.reduce_mean(fields, axis=[1, 2])
                parts.append(tf.reshape(tf.tile(means[:, None], [1, width**2]), [-1]))
            return tf.concat(parts, axis=0)

        return model


def register() -> None:
    descriptor_factory.register("OrientationTwoPointCorrelations", OrientationTwoPointCorrelations)
