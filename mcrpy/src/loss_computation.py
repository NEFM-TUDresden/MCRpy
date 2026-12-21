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
from typing import Union, Tuple, List

import tensorflow as tf
import numpy as np

from mcrpy.src.Microstructure import Microstructure


def make_2d_nograds(loss_function: callable) -> callable:
    """Return a function that computes the loss function given a 2D
    microstructure.
    """

    def loss_computation_inner(ms: Microstructure):
        loss = loss_function(ms.xx)
        return loss

    return loss_computation_inner


def make_2d_gradients(loss_function: callable) -> callable:
    """Return a function that computes the loss function and its gradient
    given a 2D microstructure.
    """

    def gradient_computation(ms: Microstructure):
        optimize_var = [ms.x]
        with tf.GradientTape(persistent=False) as tape:
            loss = loss_function(ms.xx)
            grads = tape.gradient(loss, optimize_var)
        return loss, grads

    return gradient_computation


def make_2d_gradients_compiled(loss_function: callable, ori_repr: type) -> callable:
    """Same as make_2d_gradients for orientations, as one XLA-compiled function."""

    @tf.function(jit_compile=True)
    def value_and_gradient(x: tf.Tensor):
        with tf.GradientTape() as tape:
            tape.watch(x)
            loss = loss_function(ori_repr(x))
        return loss, tape.gradient(loss, x)

    def gradient_computation(ms: Microstructure):
        loss, grads = value_and_gradient(ms.x)
        return loss, [grads]

    return gradient_computation


def make_3d_gradients(
    loss_function: Union[callable, List[callable], Tuple[callable]], shape_3d: Tuple[int]
) -> callable:
    """Return a function that computes the loss function and its gradient
    given a 3D microstructure. Does not use tf.GradientTape trivially
    because of memory issues, but swaps the gradient and the sum over all
    slices in order to copmute the gradient as a sum of gradients of slice-
    wise loss functions.
    Reference implementation for make_3d_gradients_in_graph.
    """
    anisotropic = isinstance(loss_function, (tuple, list))

    zero_grads = tf.constant(np.zeros((1, *shape_3d), dtype=np.float64), dtype=tf.float64)
    grads = tf.Variable(initial_value=zero_grads, trainable=False, dtype=tf.float64)
    inner_grads = tf.Variable(initial_value=zero_grads, trainable=False, dtype=tf.float64)

    def repetitive_gradient_accumulation(ms: Microstructure):
        optimize_var = [ms.x]
        grads.assign(zero_grads)
        total_loss = 0
        for spatial_dim in range(3):
            use_loss = loss_function[spatial_dim] if anisotropic else loss_function
            for slice_index in range(ms.spatial_shape[spatial_dim]):
                inner_loss = 0
                with tf.GradientTape() as tape:
                    ms_slice = ms.get_slice(spatial_dim, slice_index)
                    inner_loss = use_loss(ms_slice)
                    partial_grads = tape.gradient(inner_loss, optimize_var)[0]
                total_loss = total_loss + inner_loss
                grads.assign_add(partial_grads)
        return total_loss, [grads]

    return repetitive_gradient_accumulation


def make_3d_gradients_in_graph(
    loss_function: Union[callable, List[callable], Tuple[callable]],
    ori_repr: type = None,
    jit_compile: bool = False,
    slice_batch_pixels: int = 1 * 128 * 128,
) -> callable:
    """Same loss and gradient as make_3d_gradients, computed in a single graph. Per direction, the slices are
    brought to the leading axis and evaluated in vectorized batches of at most slice_batch_pixels pixels.
    """
    anisotropic = isinstance(loss_function, (tuple, list))
    wrap = ori_repr if ori_repr is not None else (lambda x: x)

    def direction(use_loss: callable, slices: tf.Tensor):
        """Sum of the losses of the slices (n, h, w, c) and its gradient."""

        def one_slice(s):
            s = s[None]
            with tf.GradientTape() as tape:
                tape.watch(s)
                loss = use_loss(wrap(s))
            return loss, tape.gradient(loss, s)[0]

        n_slices, h, w, _ = slices.shape
        max_batch = min(max(1, slice_batch_pixels // (h * w)), n_slices)
        batch = max(b for b in range(1, max_batch + 1) if n_slices % b == 0)
        n_batches = n_slices // batch
        batches = tf.reshape(slices, [n_batches, batch, *slices.shape[1:]])

        def body(i, total, grads):
            if batch == 1:
                loss, grad = one_slice(batches[i][0])
                grad = grad[None]
            else:
                loss, grad = tf.vectorized_map(one_slice, batches[i], fallback_to_while_loop=False)
            return i + 1, total + tf.reduce_sum(loss), grads.write(i, grad)

        _, total, grads = tf.while_loop(
            lambda i, *_: i < n_batches,
            body,
            (tf.constant(0), tf.constant(0.0, tf.float64), tf.TensorArray(tf.float64, size=n_batches)),
            parallel_iterations=1,
        )
        return total, tf.reshape(grads.stack(), slices.shape)

    @tf.function(jit_compile=True if jit_compile else None)
    def value_and_gradient(x: tf.Tensor):
        total_loss = tf.constant(0.0, tf.float64)
        total_grads = tf.zeros_like(x)
        for spatial_dim in range(3):
            use_loss = loss_function[spatial_dim] if anisotropic else loss_function
            perm = [spatial_dim] + [d for d in range(3) if d != spatial_dim] + [3]
            loss, grads = direction(use_loss, tf.transpose(x[0], perm))
            total_loss += loss
            total_grads += tf.transpose(grads, np.argsort(perm))[None]
        return total_loss, total_grads

    def gradient_computation(ms: Microstructure):
        loss, grads = value_and_gradient(ms.x)
        return loss, [grads]

    return gradient_computation


def make_3d_gradients_greedy(
    loss_function: Union[callable, List[callable], Tuple[callable]], shape_3d: Tuple[int], batch_size: int = 1
) -> callable:
    """Greedily compute just a random slice and return the result."""
    anisotropic = isinstance(loss_function, (tuple, list))

    zero_grads = tf.constant(np.zeros((1, *shape_3d), dtype=np.float64), dtype=tf.float64)
    grads = tf.Variable(initial_value=zero_grads, trainable=False, dtype=tf.float64)

    def repetitive_gradient_accumulation(ms: Microstructure):
        optimize_var = [ms.x]
        grads.assign(zero_grads)
        total_loss = 0
        for spatial_dim in range(3):
            use_loss = loss_function[spatial_dim] if anisotropic else loss_function
            n_slices = int(batch_size) if batch_size >= 1 else int(ms.spatial_shape[spatial_dim] * batch_size)
            slice_indices = tf.cast(
                tf.random.uniform([n_slices], minval=0, maxval=ms.spatial_shape[spatial_dim]), tf.int32
            )
            for n_slice in range(n_slices):
                with tf.GradientTape() as tape:
                    ms_slice = ms.get_slice(spatial_dim, slice_indices[n_slice])
                    inner_loss = use_loss(ms_slice)
                    partial_grads = tape.gradient(inner_loss, optimize_var)[0]
                total_loss = total_loss + inner_loss
                grads.assign_add(partial_grads)
        return total_loss, [grads]

    return repetitive_gradient_accumulation


def make_3d_star(loss_function: callable) -> callable:
    """Return a function that computes the loss function and its gradient
    given a 3D microstructure for a sparse loss function. Unlike, the function
    make_3d_gradients, which computes the loss and its gradients on all slices
    of the Microstructure, this function only considers 6 slices: Assuming that
    only two pixels have changed in the Microstructure, for example, during an
    iteration of the Yeong-Torquato algorithm, it is only required to probe
    these 6 slices to compute whether the pixel swap was good or not. While this
    greatly improves efficiency ofer a dense implementation, it also means that
    the loss values of the Yeong-Torquato algorithm in two subsequent iterations
    are completely unrelated and cannot be interpreted well. The indices of the
    swapped pixels are not given, but are expected to be store in the
    Microstructure object.
    """
    anisotropic = isinstance(loss_function, (tuple, list))

    def loss_accumulation(ms: Microstructure):
        total_loss = 0
        for spatial_dim in range(3):
            use_loss = loss_function[spatial_dim] if anisotropic else loss_function
            for indices in [ms.swapped_index_1, ms.swapped_index_2]:
                n_slice = indices[spatial_dim]
                ms_slice = ms.get_slice(spatial_dim, n_slice)
                total_loss = total_loss + use_loss(ms_slice)
        return total_loss

    return loss_accumulation


def make_3d_nograds(loss_function: Union[callable, List[callable], Tuple[callable]], shape_3d: Tuple[int]) -> callable:
    """Same as make_3d_star, but without gradients."""
    anisotropic = isinstance(loss_function, (tuple, list))

    def loss_accumulation(ms: Microstructure):
        total_loss = 0
        for spatial_dim in range(3):
            use_loss = loss_function[spatial_dim] if anisotropic else loss_function
            for ms_slice in ms.get_slice_iterator(spatial_dim):
                total_loss = total_loss + use_loss(ms_slice)
        return total_loss

    return loss_accumulation


def make_call_directly(loss_function):
    def call_directly(ms: Microstructure):
        return loss_function(ms.x)

    return call_directly


def make_call_loss(
    loss_function: Union[callable, List[callable], Tuple[callable]],
    ms: Microstructure,
    is_gradient_based: bool,
    sparse: bool = False,
    greedy: bool = False,
    batch_size: int = 1,
    full_3d: bool = False,
    jit_compile: bool = False,
    slice_batch_pixels: int = 1 * 128 * 128,
) -> callable:  # sourcery skip: remove-redundant-if
    """Make and return a function that computes the loss_function and
    possibly the gradient given a Microstructure.
    """
    ori_repr = ms.ori_repr if ms.has_orientations else None
    ms_is_3d = ms.is_3D
    ms_is_2d = not ms_is_3d
    if full_3d:
        assert ms_is_3d
        assert not is_gradient_based
        return make_call_directly(loss_function)
    if ms_is_2d and not is_gradient_based:
        return make_2d_nograds(loss_function)
    if ms_is_2d and is_gradient_based:
        if jit_compile:
            return make_2d_gradients_compiled(loss_function, ori_repr)
        return make_2d_gradients(loss_function)
    elif ms_is_3d and not is_gradient_based:
        if sparse:
            return make_3d_star(loss_function)
        else:
            return make_3d_nograds(loss_function, ms.shape)
    elif ms_is_3d and is_gradient_based:
        if greedy:
            return make_3d_gradients_greedy(loss_function, ms.shape, batch_size=batch_size)
        else:
            return make_3d_gradients_in_graph(loss_function, ori_repr, jit_compile, slice_batch_pixels)
    else:
        raise ValueError("Desired shape must be 2D or 3D")
