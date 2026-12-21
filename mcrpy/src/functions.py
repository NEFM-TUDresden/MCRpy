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

tf.function that is switched off when the whole loss is XLA-compiled (jit_compile).

XLA cannot follow shapes across nested tf.functions in the gradient and would recompile for every new
microstructure. Descriptors and losses built inside inline(True) therefore use plain Python functions.
"""

from contextlib import contextmanager

import tensorflow as tf

_inline = False


@contextmanager
def inline(active: bool = True):
    """Within this context, function() returns the undecorated Python function if active."""
    global _inline
    previous, _inline = _inline, active
    try:
        yield
    finally:
        _inline = previous


def function(func=None, **kwargs):
    """Drop-in for tf.function (as @function or @function(...))."""
    if func is None:
        return lambda f: function(f, **kwargs)
    return func if _inline else tf.function(func, **kwargs)
