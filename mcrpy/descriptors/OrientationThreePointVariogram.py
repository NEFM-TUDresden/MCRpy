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

import numpy as np
import tensorflow as tf

from mcrpy.src import functions
from mcrpy.src import descriptor_factory
from mcrpy.descriptors.OrientationDescriptor import OrientationDescriptor

MAX_GIB = 1.0  # of the differences evaluated together, controls peak memory


class OrientationThreePointVariogram(OrientationDescriptor):
    """Hybrid of variogram and three-point correlations of each SHSH field Z,
    0.5 <|Z(x + r1) - Z(x)| |Z(x + r2) - Z(x)|>, for all pairs of the lags (i, j) != 0 and (i, -j) below limit_to.
    The opposite lags are left out, so the pairs (r1, -r2), with x between the two other pixels, are not included."""

    is_differentiable = True
    default_weight = 10.0
    required_orientation_representation = None  # none means SHSH

    @classmethod
    def make_orientation_descriptor(
        cls,
        desired_shape_2d=(64, 64),
        limit_to: int = 8,
        n_shsh_terms: int = None,
        periodic: bool = True,
        **kwargs,
    ) -> callable:
        """The gradient is written out: it recomputes the differences for a few SHSH terms at a time (at most MAX_GIB)
        instead of storing them for all terms."""
        H, W = desired_shape_2d
        L = limit_to
        lags = [(i, j) for i in range(L) for j in range(L)][1:] + [(i, -j) for i in range(1, L) for j in range(1, L)]

        # pixels x: all of them, or without periodicity those with x + r inside the microstructure for every lag r
        rows_x = np.arange(H) if periodic else np.arange(H - L + 1)
        cols_x = np.arange(W) if periodic else np.arange(L - 1, W - L + 1)
        n_rows, n_cols, n_lags = len(rows_x), len(cols_x), len(lags)
        n_px = n_rows * n_cols
        assert n_px > 0, "The lags are larger than the microstructure, choose a smaller limit_to"
        col_0 = int(cols_x[0])
        rows = np.array([(rows_x + i) % H for i, _ in lags], dtype=np.int32)  # rows of x + r, (n_lags, n_rows)
        cols = np.array([(cols_x + j) % W for _, j in lags], dtype=np.int32)  # (n_lags, n_cols)
        col_segments = np.arange(n_lags, dtype=np.int32)[:, None] * W + cols

        # number of SHSH terms evaluated together
        max_terms = MAX_GIB * 2**30 / (8 * n_lags * n_px)
        chunk = max((c for c in range(1, n_shsh_terms + 1) if n_shsh_terms % c == 0 and c <= max_terms), default=1)
        n_chunks = n_shsh_terms // chunk

        def differences(z: tf.Tensor) -> tf.Tensor:
            """Z(x + r) - Z(x) of the fields z (chunk, H, W), as (chunk, n_lags, n_px)."""
            shifted = tf.transpose(tf.gather(z, rows, axis=1), [1, 0, 2, 3])
            shifted = tf.transpose(tf.gather(shifted, cols, axis=3, batch_dims=1), [1, 0, 2, 3])
            return tf.reshape(shifted - z[:, None, :n_rows, col_0 : col_0 + n_cols], [chunk, n_lags, n_px])

        def differences_adjoint(dd: tf.Tensor) -> tf.Tensor:
            """Adjoint of differences: (chunk, n_lags, n_px) -> (chunk, H, W). Written out because XLA would recompile
            the gradient of tf.gather for every new microstructure."""
            dd = tf.reshape(dd, [chunk, n_lags, n_rows, n_cols])
            dz = tf.math.unsorted_segment_sum(tf.transpose(dd, [1, 3, 0, 2]), col_segments, n_lags * W)
            dz = tf.transpose(tf.reshape(dz, [n_lags, W, chunk, n_rows]), [0, 3, 2, 1])  # (n_lags, n_rows, chunk, W)
            dz = tf.transpose(tf.math.unsorted_segment_sum(dz, rows, H), [1, 0, 2])
            return dz - tf.pad(tf.reduce_sum(dd, axis=1), [[0, 0], [0, H - n_rows], [col_0, W - n_cols - col_0]])

        def variogram(z: tf.Tensor) -> tf.Tensor:
            d = tf.abs(differences(z))
            return tf.linalg.matmul(d, d, transpose_b=True) * (0.5 / n_px)

        def variogram_gradient(z: tf.Tensor, dg: tf.Tensor) -> tf.Tensor:
            d = differences(z)
            m = (dg + tf.linalg.matrix_transpose(dg)) * (0.5 / n_px)
            return differences_adjoint(tf.sign(d) * tf.linalg.matmul(m, tf.abs(d)))

        def map_chunks(function: callable, inputs: list, output_shape: list) -> tf.Tensor:
            """Apply function to one chunk after the other. Not tf.map_fn, because XLA cannot compile that inside the
            tf.vectorized_map over the slices of a 3D structure."""
            if n_chunks == 1:
                return function(*(x[0] for x in inputs))[None]

            def body(i: tf.Tensor, output: tf.Tensor):
                result = function(*(tf.gather(x, i) for x in inputs))
                return i + 1, tf.concat([output[1:], result[None]], axis=0)

            start = (tf.constant(0), tf.zeros([n_chunks, chunk, *output_shape], tf.float64))
            return tf.while_loop(lambda i, _: i < n_chunks, body, start, parallel_iterations=1)[1]

        @tf.custom_gradient
        def variograms(fields: tf.Tensor) -> tf.Tensor:
            """(n_chunks, chunk, H, W) -> (n_chunks, chunk, n_lags, n_lags)"""

            def gradient(dg: tf.Tensor) -> tf.Tensor:
                return map_chunks(variogram_gradient, [fields, dg], [H, W])

            return map_chunks(variogram, [fields], [n_lags, n_lags]), gradient

        @functions.function
        def model(shsh_input: tf.Tensor) -> tf.Tensor:
            fields = tf.transpose(shsh_input[0, :, :, :n_shsh_terms], [2, 0, 1])
            return tf.reshape(variograms(tf.reshape(fields, [n_chunks, chunk, H, W])), [n_shsh_terms, n_lags, n_lags])

        return model


def register() -> None:
    descriptor_factory.register("OrientationThreePointVariogram", OrientationThreePointVariogram)
