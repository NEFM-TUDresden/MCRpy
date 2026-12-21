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

import logging
import numpy as np
import tensorflow as tf

from mcrpy.src import functions
from mcrpy.src import descriptor_factory
from mcrpy.descriptors.Descriptor import make_image_padder
from mcrpy.descriptors.OrientationDescriptor import OrientationDescriptor


class OrientationCorrelations(OrientationDescriptor):
    is_differentiable = True
    default_weight = 10.0
    required_orientation_representation = None  # none means SHSH
    orientation_representation_dimension: int = 9  # !!!!!!!!!!!!!!! TODO

    @staticmethod
    def make_orientation_descriptor(
        desired_shape_2d=(64, 64),
        limit_to: int = 8,
        l_threshold_value: float = 0.75,
        threshold_steepness: float = 10,
        periodic: bool = True,
        n_shsh_terms: int = None,
        **kwargs,
    ) -> callable:
        """Makes a function that computes the differentiable two- and three-point multigrid auto-correlation function of phase 1 given a field.
        Differs from make_diff_correlations in that the multigrid version is computed.
        For more information, see the paper:
            Seibert, Ambati, Raßloff, Kästner, Reconstructing random heterogeneous media through differentiable optimization, 2021.
        Note that this function does not perform the increasing soft threshold correction derived in the appendix of the mentioned paper.py .
        It therefore computes \bar{S}, not \tilde{S}. This is fine, but requires D^\text{des} to be computed accordingly.
        """
        H, W = desired_shape_2d
        H_conv = limit_to
        W_conv = limit_to
        assert periodic or W >= 2 * W_conv - 1, "The lags are larger than the microstructure, choose a smaller limit_to"
        z_lower_bound = tf.cast(
            1.0 / (1.0 + tf.math.exp(-((0.0 - l_threshold_value) * threshold_steepness))), dtype=tf.float64
        )
        z_upper_bound = tf.cast(
            1.0 / (1.0 + tf.math.exp(-((1.0 - l_threshold_value) * threshold_steepness))), dtype=tf.float64
        )
        a = tf.cast(1.0 / (z_upper_bound - z_lower_bound), dtype=tf.float64)
        b = tf.cast(-a * z_lower_bound, dtype=tf.float64)

        tile_img = make_image_padder(min(W_conv, W) - 1, min(H_conv, H) - 1)

        # @functions.function
        def make_dense_filters() -> tf.Tensor:
            """Make the convolution filter masks for the convolve threshold reduce pipeline for computing spatial correlations in a differentiable manner.
            This includes negative correlation vector components.
            The symmetry of the ensemble with respect to reversing the direction of the correlation vector is exploited by computing only half the correlations.
            As a further code optimization, to reduce the stencil size, those masks that correspond to negative indices are shifted such that they lie
            entirely in the positive index quadrant, with the correlation vector not starting at the origin but above.
            This shifts the resulting ensembles up, making them equally useable for computing two-point correlations, but not usable for three-point correlations.
            Therefore, they are shifted back again later in a different substep via the function fix_ensemble_shift.
            Furthermore, note that the masks are constructed in a sparse manner that would enable the usage of a sparse array data type that can
            exploit the extreme sparsity of these masks.
            However, at the moment of writing this, TensorFlow does not support convolutions with sparse kernels, which are admittedly hard to optimize.
            Therefore, the sparse data structure is converted to dense at the end of the function."""
            in_channels = 1
            out_channels = H_conv * W_conv + (H_conv - 1) * (W_conv - 1)
            n_entries = out_channels * 2 - 1
            filter_indices = np.zeros((n_entries, 4), dtype=np.int64)
            filter_values = np.zeros((n_entries), dtype=np.float64)
            filter_denseshape = np.array([H_conv, W_conv, in_channels, out_channels], dtype=np.int64)
            entry_index = 0
            for i in range(H_conv):
                for j in range(W_conv):
                    k = i * W_conv + j

                    if i == 0 and j == 0:
                        filter_indices[entry_index] = (0, 0, 0, 0)
                        filter_values[entry_index] = 1
                        entry_index += 1
                        continue
                    filter_indices[entry_index] = (0, 0, 0, k)
                    filter_values[entry_index] = 0.5
                    entry_index += 1

                    filter_indices[entry_index] = (i, j, 0, k)
                    filter_values[entry_index] = 0.5
                    entry_index += 1
            for i in range(1, H_conv):
                for minus_j in range(1, W_conv):
                    j = -minus_j
                    k = H_conv * W_conv + (i - 1) * (W_conv - 1) + (minus_j - 1)

                    filter_indices[entry_index] = (0, W_conv - 1, 0, k)
                    filter_values[entry_index] = 0.5
                    entry_index += 1

                    filter_indices[entry_index] = (i, W_conv - 1 + j, 0, k)
                    filter_values[entry_index] = 0.5
                    entry_index += 1

            filter_indices_tf = tf.constant(filter_indices)
            filter_values_tf = tf.cast(tf.constant(filter_values), tf.float64)
            filter_denseshape_tf = tf.constant(filter_denseshape)
            filters_tf_unordered = tf.sparse.SparseTensor(filter_indices_tf, filter_values_tf, filter_denseshape_tf)
            filters_tf = tf.sparse.reorder(filters_tf_unordered)
            filters_tf_dense = tf.sparse.to_dense(filters_tf)
            filters_tf_dense = tf.cast(filters_tf_dense, tf.float64)
            return filters_tf_dense

        @functions.function
        def fix_ensemble_shift(img_convolved: tf.Tensor) -> tf.Tensor:
            """Fixes ensemble shift that results from convolution filter optimization undertaken in make_dense_filters.
            The negatives start at the pixel lwm1 columns further, so they are moved by lwm1 columns to get all lags at the same pixel.
            Without periodicity, only the pixels are kept for which all lags lie inside the image.
            """
            lwm1 = W_conv - 1
            lim_area = H_conv * W_conv
            n_cols = img_convolved.shape[2]
            positives = img_convolved[:, :, :, :lim_area]
            negatives = img_convolved[:, :, :, lim_area:]
            negatives_fixed = negatives[:, :, : n_cols - lwm1, :]
            if periodic:
                negatives_fixed = tf.concat([negatives[:, :, n_cols - lwm1 :, :], negatives_fixed], 2)
            else:
                positives = positives[:, :, lwm1:, :]
            img_convolved_fixed = tf.concat([positives, negatives_fixed], 3)
            return img_convolved_fixed

        @functions.function
        def normalized_gm(activations: tf.Tensor, layer_area: int, n_channels: int) -> tf.Tensor:
            """Compute normalized Gram matrix."""
            F = tf.reshape(activations, (layer_area, n_channels))
            gram_matrix = tf.linalg.matmul(tf.transpose(F), F)
            normalized_gram_matrix = gram_matrix / layer_area
            return normalized_gram_matrix

        @functions.function
        def l_gram_function(img_thresholded: tf.Tensor) -> tf.Tensor:
            _, img_height, img_width, out_channels = img_thresholded.shape.as_list()
            layer_area = img_height * img_width
            img_gramed = normalized_gm(img_thresholded, layer_area, out_channels)
            return img_gramed

        filters = make_dense_filters()

        @functions.function
        def model(x):
            descriptors = []
            for o_dim in range(n_shsh_terms):
                mg_input = tf.expand_dims(x[:, :, :, o_dim], axis=-1)
                img_tiled = tile_img(mg_input) if periodic else mg_input
                img_convolved = tf.nn.conv2d(img_tiled, filters=filters, strides=[1, 1, 1, 1], padding="VALID")
                img_convolved_fixed = fix_ensemble_shift(img_convolved)
                # img_thresholded = tf.nn.sigmoid((img_convolved_fixed - l_threshold_value) * threshold_steepness) * a + b
                # mg_gram = l_gram_function(img_thresholded)
                mg_gram = l_gram_function(img_convolved_fixed)
                descriptors.append(mg_gram)
            return tf.stack(descriptors, axis=0)

        return model


def register() -> None:
    descriptor_factory.register("OrientationCorrelations", OrientationCorrelations)
