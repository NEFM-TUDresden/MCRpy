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

from typing import Iterator, Tuple

import numpy as np
import tensorflow as tf
from scipy.optimize._dcsrch import DCSRCH  # SciPy >= 1.12

from mcrpy.optimizers.Optimizer import Optimizer
from mcrpy.src import optimizer_factory
from mcrpy.src.Microstructure import Microstructure

EPS = np.finfo(np.float64).eps
MAX_TRIALS = 20  # evaluations per line search, as in SciPy
MAX_STEP = 1e10  # of the line search, as in SciPy
CHUNK = 1024  # breakpoints copied to the CPU together


def dot(a: tf.Tensor, b: tf.Tensor) -> float:
    return float(tf.reduce_sum(a * b))


class LBFGSGPU(Optimizer):
    """L-BFGS-B as in SciPy (LBFGSB), but with all vectors on the GPU. Both give the same losses up to rounding.

    Every iteration approximates the loss around x by the quadratic model g.d + d.B.d / 2 with B = theta I - W M W^T.
    W = [Y, theta S] contains the last lbfgs_memory changes S of x and Y of the gradient. The line search goes from x
    to the minimum of this model within the bounds, which is found in two steps (Byrd, Lu, Nocedal and Zhu 1995):
    the Cauchy point decides which variables are at a bound, the subspace minimum optimizes the others and is clipped
    to the bounds (Morales and Nocedal 2011).

    max_iter counts the evaluations of the loss, and the result is the last accepted point."""

    is_gradient_based = True
    is_vf_based = False
    is_sparse = False

    def __init__(
        self,
        max_iter: int = 100,
        callback: callable = None,
        use_orientations: bool = False,
        lbfgs_bounds: bool = True,
        lbfgs_memory: int = 10,
        **kwargs,
    ):
        assert callback is not None
        assert lbfgs_memory >= 1
        self.max_iter = max_iter
        self.reconstruction_callback = callback
        self.current_loss = None
        self.memory = lbfgs_memory
        self.bounded = lbfgs_bounds
        self.lower, self.upper = (-1.0 if use_orientations else 0.0, 1.0) if lbfgs_bounds else (-np.inf, np.inf)

    def optimize(self, ms: Microstructure, restart_from_niter: int = None) -> int:
        self.n_iter = 0 if restart_from_niter is None else restart_from_niter
        self.ms = ms
        x = tf.clip_by_value(tf.reshape(ms.x, [-1]), self.lower, self.upper)
        f, g = self._evaluate(x)
        self._reset_history(x)
        first = True
        while self.n_iter < self.max_iter:
            target = self._minimize_model(x, g)
            accepted, x_new, f_new, g_new = self._line_search(x, f, g, target, first)
            if accepted:
                self._update_history(x_new - x, y=g_new - g, g=g)
                x, f, g, first = x_new, f_new, g_new, False
            elif len(self.S):
                self._reset_history(x)  # try again along the gradient
            else:
                break
        ms.x.assign(tf.reshape(x, ms.x.shape))
        self.current_loss = f
        return self.n_iter

    def _evaluate(self, x: tf.Tensor) -> Tuple[float, tf.Tensor]:
        self.ms.x.assign(tf.reshape(x, self.ms.x.shape))
        loss, grads = self.call_loss(self.ms)
        self.current_loss = loss
        self.reconstruction_callback(self.n_iter, loss, self.ms)
        self.n_iter += 1
        return float(loss), tf.reshape(grads[0], [-1])

    def _line_search(self, x: tf.Tensor, f: float, g: tf.Tensor, target: tf.Tensor, first: bool):
        """Search from x towards target (step 1) and beyond, up to the bounds. Returns if a step was accepted, and x,
        the loss and the gradient after it."""
        d = target - x
        slope = dot(g, d)
        if not slope < 0:
            return False, x, f, g
        step, max_step = 1.0, MAX_STEP  # with the same special cases for the first iteration as SciPy
        if self.bounded:
            max_step = 1.0 if first else min(MAX_STEP, float(tf.reduce_min(self._steps_to_bounds(x, d))))
        elif first:
            step = min(1.0 / dot(d, d) ** 0.5, MAX_STEP)
        search = DCSRCH(None, None, ftol=1e-3, gtol=0.9, xtol=0.1, stpmin=0.0, stpmax=max_step)
        x_new, f_new, g_new, task = x, f, g, b"START"
        for trial in range(MAX_TRIALS + 1):
            step, f_new, slope, task = search._iterate(step, f_new, slope, task)
            if task[:4] in (b"CONV", b"WARN"):
                return True, x_new, f_new, g_new
            if task[:2] != b"FG" or not np.isfinite(step) or trial == MAX_TRIALS or self.n_iter >= self.max_iter:
                break
            x_new = target if step == 1.0 else x + step * d
            f_new, g_new = self._evaluate(x_new)
            slope = dot(g_new, d)
        return False, x, f, g

    def _reset_history(self, x: tf.Tensor) -> None:
        """Without history, the model is g.d + d.d / 2."""
        self.S = self.Y = tf.zeros([0, len(x)], tf.float64)
        self.theta = 1.0
        self.M = self.M_inv = np.zeros((0, 0))

    def _update_history(self, s: tf.Tensor, y: tf.Tensor, g: tf.Tensor) -> None:
        """Add the changes s of x and y of the gradient, unless the curvature s.y is not positive."""
        curvature = dot(s, y)
        if curvature <= -EPS * dot(s, g):
            return
        start = max(0, len(self.S) + 1 - self.memory)
        self.S = tf.concat([self.S[start:], s[None]], axis=0)
        self.Y = tf.concat([self.Y[start:], y[None]], axis=0)
        self.theta = dot(y, y) / curvature
        sy = tf.matmul(self.S, self.Y, transpose_b=True).numpy()
        ss = tf.matmul(self.S, self.S, transpose_b=True).numpy()
        below = np.tril(sy, -1)
        self.M_inv = np.block([[-np.diag(np.diag(sy)), below.T], [below, self.theta * ss]])
        self.M = np.linalg.inv(self.M_inv)

    def _w_transposed(self, v: tf.Tensor) -> np.ndarray:
        """W^T v"""
        return np.concatenate([tf.linalg.matvec(self.Y, v), self.theta * tf.linalg.matvec(self.S, v)])

    def _w(self, c: np.ndarray) -> tf.Tensor:
        """W c"""
        c_y, c_s = np.split(c, 2)
        return tf.linalg.matvec(self.Y, c_y, transpose_a=True) + self.theta * tf.linalg.matvec(
            self.S, c_s, transpose_a=True
        )

    def _w_squared(self, mask: tf.Tensor) -> np.ndarray:
        """W^T W of the variables in mask (0 or 1)."""
        masked = self.Y * mask
        yy = tf.matmul(masked, self.Y, transpose_b=True).numpy()
        ys = self.theta * tf.matmul(masked, self.S, transpose_b=True).numpy()
        del masked  # lowers the peak of the GPU memory
        masked = self.S * mask
        ss = self.theta**2 * tf.matmul(masked, self.S, transpose_b=True).numpy()
        return np.block([[yy, ys], [ys.T, ss]])

    def _steps_to_bounds(self, x: tf.Tensor, d: tf.Tensor) -> tf.Tensor:
        """The step t for which x + t d is at a bound, for each variable."""
        steps = tf.where(d < 0, (self.lower - x) / d, tf.where(d > 0, (self.upper - x) / d, np.inf))
        return tf.maximum(steps, 0.0)

    def _bound(self, d: tf.Tensor) -> tf.Tensor:
        """The bound in the direction of d, for each variable."""
        return tf.where(d > 0, tf.constant(self.upper, tf.float64), tf.constant(self.lower, tf.float64))

    def _minimize_model(self, x: tf.Tensor, g: tf.Tensor) -> tf.Tensor:
        cauchy_point, c, free = self._cauchy_point(x, g)
        if len(self.S) == 0 or not tf.reduce_any(free):
            return cauchy_point
        return self._subspace_minimum(x, g, cauchy_point, c, tf.cast(free, tf.float64))

    def _cauchy_point(self, x: tf.Tensor, g: tf.Tensor) -> Tuple[tf.Tensor, np.ndarray, tf.Tensor]:
        """First minimum of the model along -g, where each variable stops at its bound. Returns this point z,
        c = W^T (z - x), and which variables are not at a bound."""
        fixed = ((x <= self.lower) & (g >= 0)) | ((x >= self.upper) & (g <= 0))
        d = tf.where(fixed, tf.zeros_like(g), -g)
        t = self._steps_to_bounds(x, d)
        n_breakpoints = int(tf.math.count_nonzero(tf.math.is_finite(t)))

        # slope f1 and curvature f2 of the model along d, which change whenever a variable stops
        p = self._w_transposed(d)
        c = np.zeros_like(p)
        f1 = -dot(d, d)
        f2 = f2_start = -self.theta * f1
        f2 -= p @ self.M @ p
        dt_min = -f1 / f2 if f2 else 0.0
        t_old, stopped = 0.0, []
        for t_i, i, d_i, x_i, w_i in self._breakpoints(t, d, x, n_breakpoints):
            dt = t_i - t_old
            if dt_min < dt:
                break
            stopped.append(i)
            t_old = t_i
            z_i = (self.upper if d_i > 0 else self.lower) - x_i
            c += dt * p
            m_w = self.M @ w_i
            f1 += dt * f2 + d_i**2 - self.theta * d_i * z_i + d_i * (c @ m_w)
            f2 += -self.theta * d_i**2 + 2 * d_i * (p @ m_w) - d_i**2 * (w_i @ m_w)
            f2 = max(EPS * f2_start, f2)
            p -= d_i * w_i
            dt_min = -f1 / f2 if len(stopped) < n_breakpoints else 0.0

        dt_min = max(dt_min, 0.0)
        indices = tf.constant(np.array(stopped, dtype=np.int64)[:, None])
        at_bound = tf.scatter_nd(indices, tf.ones(len(stopped), tf.int32), tf.shape(x, tf.int64)) > 0
        z = tf.where(at_bound, self._bound(d), x + (t_old + dt_min) * d)
        return z, c + dt_min * p, ~(fixed | at_bound)

    def _breakpoints(self, t: tf.Tensor, d: tf.Tensor, x: tf.Tensor, n: int) -> Iterator[tuple]:
        """The n finite t in ascending order, each with its index i, d_i, x_i and row i of W. Usually only the first
        ones are needed, so they are copied from the GPU in chunks."""
        for start in range(0, n, CHUNK):
            i = tf.math.top_k(-t, k=min(n, start + CHUNK)).indices[start:]
            w = tf.concat([tf.gather(self.Y, i, axis=1), self.theta * tf.gather(self.S, i, axis=1)], axis=0)
            yield from zip(
                *[a.numpy() for a in (tf.gather(t, i), i, tf.gather(d, i), tf.gather(x, i), tf.transpose(w))]
            )

    def _subspace_minimum(
        self, x: tf.Tensor, g: tf.Tensor, cauchy_point: tf.Tensor, c: np.ndarray, free: tf.Tensor
    ) -> tf.Tensor:
        """Minimum of the model over the free variables (0 or 1), starting at the Cauchy point."""
        r = free * (-self.theta * (cauchy_point - x) - g + self._w(self.M @ c))  # negative gradient of the model
        v = np.linalg.solve(self.M_inv - self._w_squared(free) / self.theta, self._w_transposed(r))
        d = free * (r / self.theta + self._w(v) / self.theta**2)
        z = tf.clip_by_value(cauchy_point + d, self.lower, self.upper)
        if dot(z - x, g) <= 0:
            return z
        # the clipped step does not point downhill: stop at the first bound instead
        steps = self._steps_to_bounds(cauchy_point, d)
        step = min(1.0, float(tf.reduce_min(steps)))
        return tf.where(steps <= step, self._bound(d), cauchy_point + step * d)


def register() -> None:
    optimizer_factory.register("LBFGSGPU", LBFGSGPU)
