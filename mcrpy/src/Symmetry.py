from typing import Dict, List, Union, Tuple
import logging

import numpy as np
import tensorflow as tf

from mcrpy.orientation import Axis, Orientation, Quaternion, Rodrigues, Matrix, Euler
from mcrpy.src.translation import translate_2D


class LimitingPlane:  # in rodrigues space
    def __init__(self, normal_vector: np.ndarray, position: float):
        assert normal_vector.size == 3 and len(normal_vector.shape) == 1
        assert 0.9999 < np.linalg.norm(normal_vector) < 1.0001
        self.normal_vector = tf.constant(normal_vector, dtype=tf.float64)
        self.position = tf.constant(position, dtype=tf.float64)
        self.rho_mag = tf.constant(np.tan(2.0 * np.arctan(position)), dtype=tf.float64)

    def to_rodrigues(self) -> Rodrigues:
        return Rodrigues(self.normal_vector * self.rho_mag)


ONE = tf.constant(1.0, dtype=tf.float64)
ZERO = tf.constant(0.0, dtype=tf.float64)
EPS = tf.constant(1.0e-15, dtype=tf.float64)


class Symmetry:
    def __init__(
        self,
        symmetry_operations: List[Orientation],
        rgb_vectors: List[List[int]],
        fz_limiting_planes: List[LimitingPlane],
        expansion_table: Dict[Tuple[int, int], List[Tuple[int, int, int, bool]]] = None,
    ):
        self.symmetry_operations = [so.to_quaternion() for so in symmetry_operations]
        self.standard_triangle = np.linalg.inv(np.array([self._normalize(e_i) for e_i in rgb_vectors]).T)
        self.fz_limiting_planes = fz_limiting_planes
        self.expansion_table = expansion_table

    @staticmethod
    def _normalize(a: np.ndarray):
        a_norm = np.linalg.norm(a)
        if a_norm == 0.0:
            raise ValueError
        return a / a_norm

    @property
    def n_symmetries(self):
        return len(self.symmetry_operations)

    def in_standard_triangle(self, vectors: tf.Tensor):
        tf.assert_equal(tf.shape(vectors)[-1], 3)
        return tf.reduce_all(tf.einsum("ij,...j", self.standard_triangle, vectors) >= -1e-12, axis=-1, keepdims=True)

    def apply_to_orientation(self, ori: Orientation) -> List[Orientation]:
        return [ori.rotate(symmetry) for symmetry in self.symmetry_operations]

    def project_to_fz(self, ori: Orientation) -> Orientation:
        return type(ori)(tf.where(tf.expand_dims(self.in_fz(ori), axis=-1), ori.x, self.project_all_to_fz(ori).x))

    @tf.function
    def get_closest_equivalents_parallel(self, ori: Orientation, ori_ref: Orientation) -> Orientation:
        og_type = type(ori)
        ori_via = ori.to_quaternion()
        ori_ref = ori_ref.to_quaternion()
        q_0 = tf.gather(ori_via.x, 0, axis=-1)
        q_1 = tf.gather(ori_via.x, 1, axis=-1)
        q_2 = tf.gather(ori_via.x, 2, axis=-1)
        q_3 = tf.gather(ori_via.x, 3, axis=-1)
        symmetric_equivalents_q = self.apply_to_orientation(ori_via)
        dot_products = [ori_ref.dot(seq_i) for seq_i in symmetric_equivalents_q]
        symmetric_maxima = tf.math.argmin(tf.stack(dot_products, axis=0), axis=0)
        symmetric_equivalents = tf.concat([tf.expand_dims(i.x, axis=0) for i in symmetric_equivalents_q], axis=0)
        symmetric_q_0 = tf.gather(symmetric_equivalents, 0, axis=-1)
        symmetric_q_1 = tf.gather(symmetric_equivalents, 1, axis=-1)
        symmetric_q_2 = tf.gather(symmetric_equivalents, 2, axis=-1)
        symmetric_q_3 = tf.gather(symmetric_equivalents, 3, axis=-1)
        for update_symmetry_nr in range(self.n_symmetries):
            q_0 = tf.where(symmetric_maxima == update_symmetry_nr, symmetric_q_0[update_symmetry_nr], q_0)
            q_1 = tf.where(symmetric_maxima == update_symmetry_nr, symmetric_q_1[update_symmetry_nr], q_1)
            q_2 = tf.where(symmetric_maxima == update_symmetry_nr, symmetric_q_2[update_symmetry_nr], q_2)
            q_3 = tf.where(symmetric_maxima == update_symmetry_nr, symmetric_q_3[update_symmetry_nr], q_3)
        ori_fz = tf.stack([q_0, q_1, q_2, q_3], axis=-1)  # [0]
        ori_fz = tf.reshape(ori_fz, tf.shape(ori_via.x))
        return Quaternion(ori_fz).astype(og_type)

    def get_closest_equivalents(self, ori: Orientation, ori_ref: Orientation) -> Orientation:
        og_type = type(ori)
        ori_via = ori.to_quaternion()
        ori_via_cp = Quaternion(tf.identity(ori_via.x))
        ori_ref = Quaternion(tf.reshape(ori_ref.to_quaternion().x, tf.shape(ori_via.x)))
        q_0 = ori_via.q_0
        q_1 = ori_via.q_1
        q_2 = ori_via.q_2
        q_3 = ori_via.q_3
        for symmetry in self.symmetry_operations:
            symmetric_equivalent = ori_via_cp.rotate(symmetry)
            smaller_rotation = ori_ref.dot(symmetric_equivalent) > ori_ref.dot(ori_via)
            smaller_rotation = tf.reshape(smaller_rotation, tf.shape(q_0))
            q_0 = tf.where(smaller_rotation, symmetric_equivalent.q_0, q_0)
            q_1 = tf.where(smaller_rotation, symmetric_equivalent.q_1, q_1)
            q_2 = tf.where(smaller_rotation, symmetric_equivalent.q_2, q_2)
            q_3 = tf.where(smaller_rotation, symmetric_equivalent.q_3, q_3)
            ori_via = tf.stack([q_0, q_1, q_2, q_3], axis=-1)
            ori_via = Quaternion(tf.reshape(ori_via, tf.shape(ori_via_cp.x)))
        return ori_via.astype(og_type)

    def compute_grain_boundaries(self, ori: Orientation = None) -> tf.Tensor:  # for 2D field
        gb_list = []
        for translation_x, translation_y in [(1, 0), (0, 1), (1, 1)]:
            q_translated = type(ori)(
                tf.reshape(translate_2D(ori.x, translation_x, translation_y)[0], tf.shape(ori.x))
            ).to_quaternion()
            q_translated = self.get_closest_equivalents_parallel(q_translated, ori)
            ori_delta = ori.to_quaternion().rotate(q_translated.conjugate).to_axis().angle
            gb_list.append(ori_delta / 3.14)
        return tf.concat(gb_list, axis=-1)

    @tf.function
    def compute_misorientation(self, ori_1: Orientation = None, ori: Orientation = None) -> tf.Tensor:
        ori_closest = self.get_closest_equivalents(ori_1, ori).to_quaternion()
        ori_delta = ori_closest.conjugate.rotate(ori)
        ori_delta_fz = self.project_all_to_fz_parallel(ori_delta)
        return ori_delta_fz.to_axis().angle

    def project_all_to_fz_parallel(self, ori: Orientation) -> Orientation:
        og_type = type(ori)
        ori_via = ori.astype(Quaternion)
        q_0 = ori_via.q_0
        q_1 = ori_via.q_1
        q_2 = ori_via.q_2
        q_3 = ori_via.q_3
        symmetric_equivalents = tf.concat(
            [tf.expand_dims(i.x, axis=0) for i in self.apply_to_orientation(ori_via)], axis=0
        )
        symmetric_q_0 = tf.gather(symmetric_equivalents, [0], axis=-1)
        symmetric_q_1 = tf.gather(symmetric_equivalents, [1], axis=-1)
        symmetric_q_2 = tf.gather(symmetric_equivalents, [2], axis=-1)
        symmetric_q_3 = tf.gather(symmetric_equivalents, [3], axis=-1)
        symmetric_maxima = tf.expand_dims(tf.math.argmax(tf.math.abs(symmetric_q_0), axis=0), 0)
        for update_symmetry_nr in range(self.n_symmetries):
            q_0 = tf.where(symmetric_maxima == update_symmetry_nr, symmetric_q_0[update_symmetry_nr], q_0)
            q_1 = tf.where(symmetric_maxima == update_symmetry_nr, symmetric_q_1[update_symmetry_nr], q_1)
            q_2 = tf.where(symmetric_maxima == update_symmetry_nr, symmetric_q_2[update_symmetry_nr], q_2)
            q_3 = tf.where(symmetric_maxima == update_symmetry_nr, symmetric_q_3[update_symmetry_nr], q_3)
        ori_fz = tf.concat([q_0, q_1, q_2, q_3], axis=-1)[0]
        ori_fz = tf.reshape(ori_fz, tf.shape(ori_via.x))
        return Quaternion(ori_fz).astype(og_type)

    def project_all_to_fz_naive(self, ori: Orientation) -> Orientation:
        og_type = type(ori)
        ori_via = ori.astype(Quaternion)
        ori_via_cp = Quaternion(tf.identity(ori_via.x))
        q_0 = ori_via.q_0
        q_1 = ori_via.q_1
        q_2 = ori_via.q_2
        q_3 = ori_via.q_3
        for symmetry in self.symmetry_operations:
            symmetric_equivalent = ori_via_cp.rotate(symmetry).x
            symmetric_q_0 = tf.gather(symmetric_equivalent, [0], axis=-1)
            symmetric_q_1 = tf.gather(symmetric_equivalent, [1], axis=-1)
            symmetric_q_2 = tf.gather(symmetric_equivalent, [2], axis=-1)
            symmetric_q_3 = tf.gather(symmetric_equivalent, [3], axis=-1)
            smaller_rotation = tf.abs(symmetric_q_0) > tf.abs(q_0)
            q_0 = tf.where(smaller_rotation, symmetric_q_0, q_0)
            q_1 = tf.where(smaller_rotation, symmetric_q_1, q_1)
            q_2 = tf.where(smaller_rotation, symmetric_q_2, q_2)
            q_3 = tf.where(smaller_rotation, symmetric_q_3, q_3)
        ori_fz = tf.concat([q_0, q_1, q_2, q_3], axis=-1)
        ori_fz = tf.reshape(ori_fz, tf.shape(ori_via.x))
        return Quaternion(ori_fz).astype(og_type)

    def _project_single_pass(self, ori_via: Rodrigues) -> Rodrigues:
        for fzlp in self.fz_limiting_planes:
            abs_rodrigues = tf.math.abs(ori_via.x)
            plane_beyond_ori = fzlp.position >= tf.math.reduce_sum(fzlp.normal_vector * abs_rodrigues, axis=-1)
            if tf.reduce_all(plane_beyond_ori):
                continue
            r_fzlp = Rodrigues(-1.0 * fzlp.rho_mag * fzlp.normal_vector * tf.sign(ori_via.x))
            ori_via_x = tf.where(
                tf.broadcast_to(tf.expand_dims(plane_beyond_ori, -1), tf.shape(ori_via.x)),
                ori_via.x,
                tf.reshape(ori_via.rotate(r_fzlp).x, tf.shape(ori_via.x)),
            )
            ori_via = Rodrigues(ori_via_x)
        return ori_via

    def project_all_to_fz(self, ori: Orientation) -> Orientation:
        og_type = type(ori)
        ori_via = ori.astype(Rodrigues)
        while not self.all_in_fz(ori_via):
            ori_via = self._project_single_pass(ori_via)
        return ori_via.astype(og_type)

    def all_in_fz(self, ori: Orientation, EPS: float = 0.0) -> bool:
        return tf.reduce_all(self.in_fz(ori, EPS=EPS))

    def project_to_standard_triangle_parallel(
        self,
        ori: Orientation,  # orientations to rotate vector
        vector: tf.Tensor = tf.constant([0, 0, 1], dtype=tf.float64),  # vector to align with
    ):
        symmetric_equivalents = self.apply_to_orientation(ori)
        equivalent_vectors = [se.rotate_vector(vector) for se in symmetric_equivalents]
        equivalent_vectors = [
            equivalent_vector / tf.sqrt(tf.reduce_sum(tf.square(equivalent_vector)))
            for equivalent_vector in equivalent_vectors
        ]
        equivalent_vectors = tf.stack(equivalent_vectors, axis=0)
        in_st = self.in_standard_triangle(equivalent_vectors)
        equivalent_vectors = tf.where(in_st, equivalent_vectors, -equivalent_vectors)
        in_st = self.in_standard_triangle(equivalent_vectors)
        tf.assert_greater(tf.reduce_min(tf.reduce_sum(tf.cast(in_st, tf.int32), axis=0)), 0)
        vectors_in_triangle = tf.zeros(tf.shape(equivalent_vectors)[1:], dtype=tf.float64)
        for update_symmetry_nr in range(self.n_symmetries):
            vectors_in_triangle = tf.where(
                in_st[update_symmetry_nr], equivalent_vectors[update_symmetry_nr], vectors_in_triangle
            )
        return vectors_in_triangle

    def project_to_standard_triangle(
        self,
        ori: Orientation,  # orientations to rotate vector
        vector: tf.Tensor = tf.constant([0, 0, 1], dtype=tf.float64),  # vector to align with
    ):
        vectors_in_triangle = None
        ori_via = ori.to_quaternion()
        for symmetry in self.symmetry_operations:
            symmetric_equivalent = ori_via.rotate(symmetry)
            equivalent_vectors = symmetric_equivalent.rotate_vector(vector)
            equivalent_vectors = equivalent_vectors / tf.sqrt(
                tf.reduce_sum(tf.square(equivalent_vectors), axis=-1, keepdims=True)
            )
            in_st = self.in_standard_triangle(equivalent_vectors)
            equivalent_vectors = tf.where(in_st, equivalent_vectors, -equivalent_vectors)
            in_st = self.in_standard_triangle(equivalent_vectors)
            if vectors_in_triangle is not None:
                vectors_in_triangle = tf.where(in_st, equivalent_vectors, vectors_in_triangle)
            else:
                vectors_in_triangle = equivalent_vectors
        tf.assert_equal(tf.reduce_all(self.in_standard_triangle(vectors_in_triangle)), True)
        return vectors_in_triangle

    def to_ipf(self, ori: Orientation, vector: tf.Tensor = tf.constant([0, 0, 1], dtype=tf.float64)) -> tf.Tensor:
        vs = self.project_to_standard_triangle(ori, vector)
        rgb = tf.einsum("ij,...j", self.standard_triangle, vs)
        rgb = tf.math.sqrt(rgb)
        rgb_norm = tf.reduce_max(rgb, axis=-1, keepdims=True)
        rgb = tf.where(rgb_norm < 1e-9, ONE, rgb / rgb_norm)
        return rgb

    def in_fz(self, ori: Orientation, EPS: float = 0.0) -> bool:
        ori_rodrigues = ori.astype(Rodrigues)
        abs_rodrigues = tf.math.abs(ori_rodrigues.x)
        conditions = [
            fzlp.position + EPS >= tf.math.reduce_sum(fzlp.normal_vector * abs_rodrigues, axis=-1)
            for fzlp in self.fz_limiting_planes
        ]
        return tf.reduce_all(tf.stack(conditions, axis=0), axis=0)


Cubic = Symmetry(
    [
        Quaternion(np.array(q, dtype=np.float64))
        for q in [
            [1.0, 0.0, 0.0, 0.0],  # angle axis 0 0 0 0
            [0.0, 1.0, 0.0, 0.0],  # angle axis 180 1 0 0
            [0.0, 0.0, 1.0, 0.0],  # angle axis 180 0 1 0
            [0.0, 0.0, 0.0, 1.0],  # angle axis 180 0 0 1
            [0.0, 0.0, 0.5 * np.sqrt(2), 0.5 * np.sqrt(2)],  # angle axis 180 0 1 1 norm
            [0.0, 0.0, 0.5 * np.sqrt(2), -0.5 * np.sqrt(2)],  # angle axis 180 0 1 -1 norm
            [0.0, 0.5 * np.sqrt(2), 0.0, 0.5 * np.sqrt(2)],  # angle axis 180 1 0 1 norm
            [0.0, 0.5 * np.sqrt(2), 0.0, -0.5 * np.sqrt(2)],  # angle axis 180 1 0 -1 norm
            [0.0, 0.5 * np.sqrt(2), -0.5 * np.sqrt(2), 0.0],  # angle axis 180 1 -1 0 norm
            [0.0, -0.5 * np.sqrt(2), -0.5 * np.sqrt(2), 0.0],  # angle axis 180 -1 -1 0 norm
            [0.5, 0.5, 0.5, 0.5],  # angle axis 120 1 1 1 n
            [-0.5, 0.5, 0.5, 0.5],  # angle axis -120 1 1 1 n
            [-0.5, 0.5, 0.5, -0.5],  # angle axis -120 1 1 -1 n
            [-0.5, 0.5, -0.5, 0.5],  # angle axis -120 1 -1 1 n
            [-0.5, -0.5, 0.5, 0.5],  # angle axis -120 -1 1 1 n
            [-0.5, -0.5, 0.5, -0.5],  # angle axis -120 -1 1 -1 n
            [-0.5, -0.5, -0.5, 0.5],  # angle axis -120 -1 -1 1 n
            [-0.5, 0.5, -0.5, -0.5],  # angle axis -120 1 -1 -1 n
            [-0.5 * np.sqrt(2), 0.0, 0.0, 0.5 * np.sqrt(2)],  # angle axis -90 0 0 1
            [0.5 * np.sqrt(2), 0.0, 0.0, 0.5 * np.sqrt(2)],  # angle axis 90 0 0 1
            [-0.5 * np.sqrt(2), 0.0, 0.5 * np.sqrt(2), 0.0],  # angle axis -90 0 1 0
            [-0.5 * np.sqrt(2), 0.0, -0.5 * np.sqrt(2), 0.0],  # angle axis -90 0 1 0
            [-0.5 * np.sqrt(2), 0.5 * np.sqrt(2), 0.0, 0.0],  # angle axis -90 1 0 0
            [-0.5 * np.sqrt(2), -0.5 * np.sqrt(2), 0.0, 0.0],  # angle axis -90 1 0 0
        ]
    ],
    rgb_vectors=[
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
    ],
    fz_limiting_planes=[
        LimitingPlane(n, p)
        for n, p in [
            (np.array([0, 0, 1]), np.tan(np.pi / 8)),
            (np.array([0, 1, 0]), np.tan(np.pi / 8)),
            (np.array([1, 0, 0]), np.tan(np.pi / 8)),
            (np.array([1, 1, 1]) / np.sqrt(3), np.tan(np.pi / 6)),
        ]
    ],
    expansion_table={
        (8, 1): [
            (0.333333333333, 0, 0, False),
            (0.308516766453, 4, 4, False),
            (0.365041960952, 4, 0, False),
            (-0.594588390011, 6, 4, False),
            (0.224733287488, 6, 0, False),
            (0.294627825494, 8, 8, False),
            (0.193373117038, 8, 4, False),
            (0.363609046177, 8, 0, False),
        ],
        (8, 2): [
            (0.333333333333, 1, 0, False),
            (-0.287213478952, 3, 0, False),
            (0.238976059700, 4, 4, True),
            (0.423659272868, 5, 4, False),
            (0.119352479007, 5, 0, False),
            (-0.460566186472, 6, 4, True),
            (-0.334932063529, 7, 4, False),
            (-0.022036911889, 7, 0, False),
            (0.456435464588, 8, 8, True),
            (0.149786172379, 8, 4, True),
        ],
        (8, 3): [
            (0.333333333333, 1, 1, False),
            (-0.227062192047, 3, 3, False),
            (0.175881617670, 3, 1, False),
            (-0.084490796177, 4, 3, True),
            (-0.223541634759, 4, 1, True),
            (0.167466031764, 5, 5, False),
            (0.274607982695, 5, 3, False),
            (0.300462606289, 5, 1, False),
            (0.270030862434, 6, 5, True),
            (0.315328111943, 6, 3, True),
            (-0.199431008804, 6, 1, True),
            (-0.114108866147, 7, 7, False),
            (-0.251199047646, 7, 5, False),
            (0.025246454204, 7, 3, False),
            (0.189488612701, 7, 1, False),
            (-0.114108866147, 8, 7, True),
            (-0.135015431217, 8, 5, True),
            (-0.145029837779, 8, 3, True),
            (-0.422475534112, 8, 1, True),
        ],
        (8, 4): [
            (0.333333333333, 1, 1, True),
            (0.227062192047, 3, 3, True),
            (0.175881617670, 3, 1, True),
            (-0.084490796177, 4, 3, False),
            (0.223541634759, 4, 1, False),
            (0.167466031764, 5, 5, True),
            (-0.274607982695, 5, 3, True),
            (0.300462606289, 5, 1, True),
            (-0.270030862434, 6, 5, False),
            (0.315328111943, 6, 3, False),
            (0.199431008804, 6, 1, False),
            (0.114108866147, 7, 7, True),
            (-0.251199047646, 7, 5, True),
            (-0.025246454204, 7, 3, True),
            (0.189488612701, 7, 1, True),
            (-0.114108866147, 8, 7, False),
            (0.135015431217, 8, 5, False),
            (-0.145029837779, 8, 3, False),
            (0.422475534112, 8, 1, False),
        ],
        (8, 5): [
            (0.449466574975, 2, 0, False),
            (-0.052148851565, 4, 4, False),
            (0.044073823779, 4, 0, False),
            (0.554700196225, 5, 4, True),
            (0.100503781526, 6, 4, False),
            (0.265908011739, 6, 0, False),
            (-0.438529009654, 7, 4, True),
            (-0.348608344389, 8, 8, False),
            (-0.032686022523, 8, 4, False),
            (0.299855896496, 8, 0, False),
        ],
        (8, 6): [
            (0.224733287488, 2, 1, False),
            (-0.257464325272, 3, 3, True),
            (0.332385014674, 3, 1, True),
            (-0.415148750267, 4, 3, False),
            (-0.156911478615, 4, 1, False),
            (0.063296210443, 5, 5, True),
            (-0.028306925854, 5, 3, True),
            (-0.061149948809, 5, 1, True),
            (-0.102062072616, 6, 5, False),
            (-0.198638039426, 6, 3, False),
            (0.175881617670, 6, 1, False),
            (-0.301903682212, 7, 7, True),
            (-0.094944315664, 7, 5, True),
            (0.448486349656, 7, 3, True),
            (0.115693787420, 7, 1, True),
            (0.301903682212, 8, 7, False),
            (0.051031036308, 8, 5, False),
            (0.237536546896, 8, 3, False),
            (0.146777248258, 8, 1, False),
        ],
        (8, 7): [
            (0.224733287488, 2, 1, True),
            (-0.257464325272, 3, 3, False),
            (-0.332385014674, 3, 1, False),
            (0.415148750267, 4, 3, True),
            (-0.156911478615, 4, 1, True),
            (-0.063296210443, 5, 5, False),
            (-0.028306925854, 5, 3, False),
            (0.061149948809, 5, 1, False),
            (-0.102062072616, 6, 5, True),
            (0.198638039426, 6, 3, True),
            (0.175881617670, 6, 1, True),
            (-0.301903682212, 7, 7, False),
            (0.094944315664, 7, 5, False),
            (0.448486349656, 7, 3, False),
            (-0.115693787420, 7, 1, False),
            (-0.301903682212, 8, 7, True),
            (0.051031036308, 8, 5, True),
            (-0.237536546896, 8, 3, True),
            (0.146777248258, 8, 1, True),
        ],
        (8, 8): [
            (0.449466574975, 2, 2, False),
            (-0.068278874200, 4, 2, False),
            (-0.554700196225, 5, 2, True),
            (0.235702260396, 6, 6, False),
            (0.158910431541, 6, 2, False),
            (0.322748612184, 7, 6, True),
            (-0.296885542998, 7, 2, True),
            (-0.220479275922, 8, 6, False),
            (-0.404843922270, 8, 2, False),
        ],
        (8, 9): [
            (0.224733287488, 2, 2, True),
            (0.420437482591, 3, 2, False),
            (0.443812682299, 4, 2, True),
            (0.092450032704, 5, 2, False),
            (0.235702260396, 6, 6, True),
            (-0.158910431541, 6, 2, True),
            (-0.322748612184, 7, 6, False),
            (0.458823111906, 7, 2, False),
            (-0.220479275922, 8, 6, True),
            (-0.350864732634, 8, 2, True),
        ],
        (12, 1): [
            (0.277350098113, 0, 0, False),
            (-0.238095850227, 4, 4, False),
            (-0.281718809194, 4, 0, False),
            (0.044386552658, 6, 4, False),
            (-0.016776539984, 6, 0, False),
            (0.359893076227, 8, 8, False),
            (0.236208667100, 8, 4, False),
            (0.444154851813, 8, 0, False),
            (0.310419274302, 10, 8, False),
            (0.260804356502, 10, 4, False),
            (-0.183014101628, 10, 0, False),
            (0.396143090090, 12, 8, False),
            (-0.190464572202, 12, 4, False),
            (0.105355538754, 12, 0, False),
        ],
        (12, 2): [
            (0.277350098113, 1, 0, False),
            (0.234669832041, 3, 0, False),
            (-0.127267585252, 4, 4, True),
            (-0.140699609418, 5, 4, False),
            (-0.214043172370, 5, 0, False),
            (0.023725610375, 6, 4, True),
            (-0.113599552374, 7, 4, False),
            (-0.316998329415, 7, 0, False),
            (0.384741882032, 8, 8, True),
            (0.126258843439, 8, 4, True),
            (0.380521195324, 9, 0, False),
            (0.331852163054, 10, 8, True),
            (0.139405792430, 10, 4, True),
            (0.172623178078, 11, 4, False),
            (-0.120034130258, 11, 0, False),
            (0.423494776930, 12, 8, True),
            (-0.101807596214, 12, 4, True),
        ],
        (12, 3): [
            (0.277350098113, 1, 1, False),
            (0.185522791844, 3, 3, False),
            (-0.143705336631, 3, 1, False),
            (0.044995886278, 4, 3, True),
            (0.119047925114, 4, 1, True),
            (-0.177972492663, 5, 5, False),
            (-0.184219031546, 5, 1, False),
            (-0.013910372102, 6, 5, True),
            (-0.016243814991, 6, 3, True),
            (0.010273490653, 6, 1, True),
            (-0.239044999132, 7, 7, False),
            (0.061811521145, 7, 5, False),
            (-0.124413732112, 7, 3, False),
            (0.192226030124, 7, 1, False),
            (-0.096185470508, 8, 7, True),
            (-0.113808183500, 8, 5, True),
            (-0.122249599488, 8, 3, True),
            (-0.356116131891, 8, 1, True),
            (0.231756202722, 9, 9, False),
            (-0.168627406449, 9, 7, False),
            (0.150824937476, 9, 5, False),
            (-0.142881128804, 9, 3, False),
            (0.139596066032, 9, 1, False),
            (-0.127854632553, 10, 9, True),
            (-0.152412838035, 10, 7, True),
            (-0.165314933662, 10, 5, True),
            (-0.172505867037, 10, 3, True),
            (0.181372686394, 10, 1, True),
            (0.146575492494, 11, 9, False),
            (-0.130235742729, 11, 7, False),
            (0.065245428532, 11, 5, False),
            (-0.038784847662, 11, 1, False),
            (-0.242587108962, 12, 9, True),
            (-0.264684235581, 12, 7, True),
            (0.148408799014, 12, 5, True),
            (0.152711394321, 12, 3, True),
            (-0.124339941908, 12, 1, True),
        ],
        (12, 4): [
            (0.277350098113, 1, 1, True),
            (-0.185522791844, 3, 3, True),
            (-0.143705336631, 3, 1, True),
            (0.044995886278, 4, 3, False),
            (-0.119047925114, 4, 1, False),
            (-0.177972492663, 5, 5, True),
            (-0.184219031546, 5, 1, True),
            (0.013910372102, 6, 5, False),
            (-0.016243814991, 6, 3, False),
            (-0.010273490653, 6, 1, False),
            (0.239044999132, 7, 7, True),
            (0.061811521145, 7, 5, True),
            (0.124413732112, 7, 3, True),
            (0.192226030124, 7, 1, True),
            (-0.096185470508, 8, 7, False),
            (0.113808183500, 8, 5, False),
            (-0.122249599488, 8, 3, False),
            (0.356116131891, 8, 1, False),
            (0.231756202722, 9, 9, True),
            (0.168627406449, 9, 7, True),
            (0.150824937476, 9, 5, True),
            (0.142881128804, 9, 3, True),
            (0.139596066032, 9, 1, True),
            (0.127854632553, 10, 9, False),
            (-0.152412838035, 10, 7, False),
            (0.165314933662, 10, 5, False),
            (-0.172505867037, 10, 3, False),
            (-0.181372686394, 10, 1, False),
            (0.146575492494, 11, 9, True),
            (0.130235742729, 11, 7, True),
            (0.065245428532, 11, 5, True),
            (-0.038784847662, 11, 1, True),
            (0.242587108962, 12, 9, False),
            (-0.264684235581, 12, 7, False),
            (-0.148408799014, 12, 5, False),
            (0.152711394321, 12, 3, False),
            (0.124339941908, 12, 1, False),
        ],
        (12, 5): [
            (0.118262479198, 2, 0, False),
            (-0.269975317671, 4, 4, False),
            (0.228170788401, 4, 0, False),
            (-0.397958591720, 5, 4, True),
            (0.050329619952, 6, 4, False),
            (0.133159657974, 6, 0, False),
            (-0.321308055294, 7, 4, True),
            (-0.136026796896, 8, 8, False),
            (0.267835453142, 8, 4, False),
            (-0.032218387227, 8, 0, False),
            (-0.117327457423, 10, 8, False),
            (0.295724343491, 10, 4, False),
            (0.222417248481, 10, 0, False),
            (0.488252079237, 11, 4, True),
            (-0.149728014282, 12, 8, False),
            (-0.215966524978, 12, 4, False),
            (0.172556152963, 12, 0, False),
        ],
        (12, 6): [
            (0.344791413584, 2, 1, False),
            (0.077935161166, 3, 3, True),
            (-0.100613860426, 3, 1, True),
            (0.081908896445, 4, 3, False),
            (0.030958652879, 4, 1, False),
            (-0.093454251368, 5, 5, True),
            (0.041794011769, 5, 3, True),
            (0.090285384340, 5, 1, True),
            (-0.105183451885, 6, 5, False),
            (0.095532740608, 6, 3, False),
            (-0.293469592827, 6, 1, False),
            (-0.234310966029, 7, 7, True),
            (0.090998078234, 7, 5, True),
            (0.000493724089, 7, 3, True),
            (0.261799658169, 7, 1, True),
            (0.094280619108, 8, 7, False),
            (0.015936333275, 8, 5, False),
            (0.074179594425, 8, 3, False),
            (0.045836638146, 8, 1, False),
            (0.292071235519, 9, 9, True),
            (-0.165287919211, 9, 7, True),
            (0.105598578061, 9, 5, True),
            (-0.060022079714, 9, 3, True),
            (-0.337890064569, 9, 1, True),
            (0.161129066053, 10, 9, False),
            (0.149394463156, 10, 7, False),
            (0.140435573581, 10, 5, False),
            (0.017254037856, 10, 3, False),
            (0.099635389136, 10, 1, False),
            (0.184722068652, 11, 9, True),
            (-0.127656561741, 11, 7, True),
            (-0.082225686732, 11, 5, True),
            (-0.132395933850, 11, 3, True),
            (0.131119011524, 11, 1, True),
            (0.305720907590, 12, 9, False),
            (0.259442444548, 12, 7, False),
            (-0.062344165666, 12, 5, False),
            (-0.085535489629, 12, 3, False),
            (-0.013541946779, 12, 1, False),
        ],
        (12, 7): [
            (0.344791413584, 2, 1, True),
            (0.077935161166, 3, 3, False),
            (0.100613860426, 3, 1, False),
            (-0.081908896445, 4, 3, True),
            (0.030958652879, 4, 1, True),
            (0.093454251368, 5, 5, False),
            (0.041794011769, 5, 3, False),
            (-0.090285384340, 5, 1, False),
            (-0.105183451885, 6, 5, True),
            (-0.095532740608, 6, 3, True),
            (-0.293469592827, 6, 1, True),
            (-0.234310966029, 7, 7, False),
            (-0.090998078234, 7, 5, False),
            (0.000493724089, 7, 3, False),
            (-0.261799658169, 7, 1, False),
            (-0.094280619108, 8, 7, True),
            (0.015936333275, 8, 5, True),
            (-0.074179594425, 8, 3, True),
            (0.045836638146, 8, 1, True),
            (-0.292071235519, 9, 9, False),
            (-0.165287919211, 9, 7, False),
            (-0.105598578061, 9, 5, False),
            (-0.060022079714, 9, 3, False),
            (0.337890064569, 9, 1, False),
            (0.161129066053, 10, 9, True),
            (-0.149394463156, 10, 7, True),
            (0.140435573581, 10, 5, True),
            (-0.017254037856, 10, 3, True),
            (0.099635389136, 10, 1, True),
            (-0.184722068652, 11, 9, False),
            (-0.127656561741, 11, 7, False),
            (0.082225686732, 11, 5, False),
            (-0.132395933850, 11, 3, False),
            (-0.131119011524, 11, 1, False),
            (0.305720907590, 12, 9, True),
            (-0.259442444548, 12, 7, True),
            (-0.062344165666, 12, 5, True),
            (0.085535489629, 12, 3, True),
            (-0.013541946779, 12, 1, True),
        ],
        (12, 8): [
            (0.118262479198, 2, 2, False),
            (-0.353480665427, 4, 2, False),
            (0.397958591720, 5, 2, True),
            (0.118033421305, 6, 6, False),
            (0.079578116410, 6, 2, False),
            (0.236476325732, 7, 6, True),
            (-0.217526581744, 7, 2, True),
            (0.229415733871, 8, 6, False),
            (-0.196584752617, 8, 2, False),
            (0.280115465323, 10, 10, False),
            (-0.140850450625, 10, 6, False),
            (0.228876666933, 10, 2, False),
            (-0.387802301437, 11, 10, True),
            (0.235387069246, 11, 6, True),
            (0.180533640939, 11, 2, True),
            (-0.268190139802, 12, 10, False),
            (-0.157879093190, 12, 6, False),
            (0.044540823344, 12, 2, False),
        ],
        (12, 9): [
            (0.344791413584, 2, 2, True),
            (-0.127267585252, 3, 2, False),
            (-0.087564293550, 4, 2, True),
            (-0.136498670851, 5, 2, False),
            (-0.313759753676, 6, 6, True),
            (-0.088708973422, 6, 2, True),
            (0.169378248534, 7, 6, False),
            (0.320986904326, 7, 2, False),
            (-0.068852829094, 8, 6, True),
            (-0.109570522537, 8, 2, True),
            (0.327185227372, 9, 6, False),
            (0.366740964879, 9, 2, False),
            (0.096078811959, 10, 10, True),
            (-0.006901615143, 10, 6, True),
            (0.262582509066, 10, 2, True),
            (0.133015092023, 11, 10, False),
            (0.265279038498, 11, 6, False),
            (-0.061922527983, 11, 2, False),
            (-0.091988459050, 12, 10, True),
            (0.320746948482, 12, 6, True),
            (-0.246620504243, 12, 2, True),
        ],
        (12, 10): [
            (0.154128699821, 3, 3, False),
            (0.198979295860, 3, 1, False),
            (0.261671903830, 4, 3, True),
            (-0.098902683233, 4, 1, True),
            (-0.207922583282, 5, 5, False),
            (-0.092985806055, 5, 3, False),
            (0.200872299226, 5, 1, False),
            (-0.281688823265, 6, 5, True),
            (0.183869963176, 6, 3, True),
            (-0.090684531264, 6, 1, True),
            (0.099296950387, 7, 7, False),
            (-0.065924608702, 7, 5, False),
            (-0.220739509137, 7, 3, False),
            (0.001812000214, 7, 1, False),
            (0.039954501988, 8, 7, True),
            (-0.236374021455, 8, 5, True),
            (-0.050781285780, 8, 3, True),
            (0.082181751016, 8, 1, True),
            (-0.131276257878, 9, 9, False),
            (0.070046172365, 9, 7, False),
            (0.113911274888, 9, 5, False),
            (-0.118702841805, 9, 3, False),
            (0.057986838015, 9, 1, False),
            (0.072422129448, 10, 9, True),
            (0.063310799522, 10, 7, True),
            (-0.066589288364, 10, 5, True),
            (-0.266155488449, 10, 3, True),
            (-0.209583396835, 10, 1, True),
            (-0.083026395519, 11, 9, False),
            (0.054098651431, 11, 7, False),
            (0.351098129009, 11, 5, False),
            (0.294562357294, 11, 3, False),
            (0.095200451808, 11, 1, False),
            (0.137411329233, 12, 9, True),
            (0.109947237986, 12, 7, True),
            (0.210162139587, 12, 5, True),
            (0.079293521097, 12, 3, True),
            (-0.153905354486, 12, 1, True),
        ],
        (12, 11): [
            (-0.154128699821, 3, 3, True),
            (0.198979295860, 3, 1, True),
            (0.261671903830, 4, 3, False),
            (0.098902683233, 4, 1, False),
            (-0.207922583282, 5, 5, True),
            (0.092985806055, 5, 3, True),
            (0.200872299226, 5, 1, True),
            (0.281688823265, 6, 5, False),
            (0.183869963176, 6, 3, False),
            (0.090684531264, 6, 1, False),
            (-0.099296950387, 7, 7, True),
            (-0.065924608702, 7, 5, True),
            (0.220739509137, 7, 3, True),
            (0.001812000214, 7, 1, True),
            (0.039954501988, 8, 7, False),
            (0.236374021455, 8, 5, False),
            (-0.050781285780, 8, 3, False),
            (-0.082181751016, 8, 1, False),
            (-0.131276257878, 9, 9, True),
            (-0.070046172365, 9, 7, True),
            (0.113911274888, 9, 5, True),
            (0.118702841805, 9, 3, True),
            (0.057986838015, 9, 1, True),
            (-0.072422129448, 10, 9, False),
            (0.063310799522, 10, 7, False),
            (0.066589288364, 10, 5, False),
            (-0.266155488449, 10, 3, False),
            (0.209583396835, 10, 1, False),
            (-0.083026395519, 11, 9, True),
            (-0.054098651431, 11, 7, True),
            (0.351098129009, 11, 5, True),
            (-0.294562357294, 11, 3, True),
            (0.095200451808, 11, 1, True),
            (-0.137411329233, 12, 9, False),
            (0.109947237986, 12, 7, False),
            (-0.210162139587, 12, 5, False),
            (0.079293521097, 12, 3, False),
            (0.153905354486, 12, 1, False),
        ],
        (12, 12): [
            (0.251691112854, 3, 2, False),
            (-0.279739031965, 4, 2, True),
            (-0.303690370876, 5, 2, False),
            (0.025020479683, 6, 6, True),
            (0.347497361598, 6, 2, True),
            (-0.194613659377, 7, 6, False),
            (0.158305641755, 7, 2, False),
            (0.218839820127, 8, 6, True),
            (-0.137516371971, 8, 2, True),
            (0.102941176471, 9, 6, False),
            (-0.204869843839, 9, 2, False),
            (0.323881609041, 10, 10, True),
            (-0.149828788952, 10, 6, True),
            (-0.033216518199, 10, 2, True),
            (0.448393783737, 11, 10, False),
            (-0.163298822463, 11, 6, False),
            (0.034591332447, 11, 2, False),
            (-0.310093032200, 12, 10, True),
            (-0.064593423593, 12, 6, True),
            (0.069157176743, 12, 2, True),
        ],
        (12, 13): [
            (0.366899692853, 3, 2, True),
            (0.291786426836, 6, 6, False),
            (-0.432789211451, 6, 2, False),
            (0.103162080537, 7, 6, True),
            (0.112149005260, 7, 2, True),
            (0.342997170285, 9, 6, True),
            (-0.164770510914, 9, 2, True),
            (-0.188853808195, 10, 10, False),
            (0.051550449553, 10, 6, False),
            (0.262856748205, 10, 2, False),
            (0.261456258292, 11, 10, True),
            (0.204040195343, 11, 6, True),
            (0.295595407165, 11, 2, True),
            (0.180813755368, 12, 10, False),
            (-0.286574784769, 12, 6, False),
            (0.072928584076, 12, 2, False),
        ],
    }
)

# SHSH coefficients of the hexagonal and tetragonal symmetry: computed with the MATLAB code of J. K. Mason, "Analysis of
# crystallographic texture information by the hyperspherical harmonic expansion", PhD thesis, MIT, 2009
Hexagonal = Symmetry(
    [
        Quaternion(np.array(q, dtype=np.float64))
        for q in [
            [1.0, 0.0, 0.0, 0.0],
            [-0.5 * np.sqrt(3), 0.0, 0.0, -0.5],
            [0.5, 0.0, 0.0, 0.5 * np.sqrt(3)],
            [0.0, 0.0, 0.0, 1.0],
            [-0.5, 0.0, 0.0, 0.5 * np.sqrt(3)],
            [-0.5 * np.sqrt(3), 0.0, 0.0, 0.5],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, -0.5 * np.sqrt(3), 0.5, 0.0],
            [0.0, 0.5, -0.5 * np.sqrt(3), 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -0.5, -0.5 * np.sqrt(3), 0.0],
            [0.0, 0.5 * np.sqrt(3), 0.5, 0.0],
        ]
    ],
    rgb_vectors=[
        [0, 0, 1],
        [1, 0, 0],
        [np.sqrt(3), 1, 0],
    ],
    fz_limiting_planes=[
        LimitingPlane(n, p)
        for n, p in [
            (np.array([0, 0, 1]), np.tan(np.pi / 12)),
            (np.array([0, 1, 0]), 1.0),
            (np.array([1, 0, 0]), 1.0),
            (np.array([np.sqrt(3) / 2.0, 0.5, 0]), 1.0),
            (np.array([0.5, np.sqrt(3) / 2.0, 0]), 1.0),
        ]
    ],
    expansion_table={
        (4, 1): [
            (0.447213595500, 0, 0, False),
            (0.534522483825, 2, 0, False),
            (0.717137165601, 4, 0, False),
        ],
        (4, 2): [
            (0.547722557505, 1, 1, False),
            (-0.267261241912, 2, 1, True),
            (0.447213595500, 3, 1, False),
            (-0.654653670708, 4, 1, True),
        ],
        (4, 3): [
            (0.547722557505, 1, 1, True),
            (0.267261241912, 2, 1, False),
            (0.447213595500, 3, 1, True),
            (0.654653670708, 4, 1, False),
        ],
        (4, 4): [
            (0.534522483825, 2, 2, False),
            (-0.707106781187, 3, 2, True),
            (-0.462910049886, 4, 2, False),
        ],
        (4, 5): [
            (0.534522483825, 2, 2, True),
            (0.707106781187, 3, 2, False),
            (-0.462910049886, 4, 2, True),
        ],
        (8, 1): [
            (0.333333333333, 0, 0, False),
            (0.379868588199, 2, 0, False),
            (0.402291140641, 4, 0, False),
            (0.449466574975, 6, 0, False),
            (0.617033532906, 8, 0, False),
        ],
        (8, 2): [
            (0.408248290464, 1, 1, False),
            (-0.104031297322, 2, 1, True),
            (0.369274472938, 3, 1, False),
            (-0.201145570320, 4, 1, True),
            (0.339683110243, 5, 1, False),
            (-0.325669473639, 6, 1, True),
            (0.285631023499, 7, 1, False),
            (-0.585369407005, 8, 1, True),
        ],
        (8, 3): [
            (0.408248290464, 1, 1, True),
            (0.104031297322, 2, 1, False),
            (0.369274472938, 3, 1, True),
            (0.201145570320, 4, 1, False),
            (0.339683110243, 5, 1, True),
            (0.325669473639, 6, 1, False),
            (0.285631023499, 7, 1, True),
            (0.585369407005, 8, 1, False),
        ],
        (8, 4): [
            (0.441367414752, 2, 2, False),
            (-0.275240941282, 3, 2, True),
            (0.245844585947, 4, 2, False),
            (-0.423659272868, 5, 2, True),
            (-0.494727444918, 7, 2, True),
            (-0.494727444918, 8, 2, False),
        ],
        (8, 5): [
            (0.441367414752, 2, 2, True),
            (0.275240941282, 3, 2, False),
            (0.245844585947, 4, 2, True),
            (0.423659272868, 5, 2, False),
            (0.494727444918, 7, 2, False),
            (-0.494727444918, 8, 2, True),
        ],
        (8, 6): [
            (0.420437482591, 3, 3, False),
            (-0.469339664081, 4, 3, True),
            (-0.092450032704, 5, 3, False),
            (-0.389249472081, 6, 3, True),
            (-0.560968194005, 7, 3, False),
            (0.358057437020, 8, 3, True),
        ],
        (8, 7): [
            (0.420437482591, 3, 3, True),
            (0.469339664081, 4, 3, False),
            (-0.092450032704, 5, 3, True),
            (0.389249472081, 6, 3, False),
            (-0.560968194005, 7, 3, True),
            (-0.358057437020, 8, 3, False),
        ],
        (8, 8): [
            (0.312893109387, 4, 4, False),
            (-0.554700196225, 5, 4, True),
            (-0.603022689156, 6, 4, False),
            (0.438529009654, 7, 4, True),
            (0.196116135138, 8, 4, False),
        ],
        (8, 9): [
            (0.312893109387, 4, 4, True),
            (0.554700196225, 5, 4, False),
            (-0.603022689156, 6, 4, True),
            (-0.438529009654, 7, 4, False),
            (0.196116135138, 8, 4, True),
        ],
        (12, 1): [
            (0.392232270276, 0, 0, False),
            (-0.126427908248, 2, 0, False),
            (0.495980493980, 4, 0, False),
            (0.106765246688, 6, 0, False),
            (0.293671082444, 8, 0, False),
            (0.279868009047, 10, 0, False),
            (0.500000000000, 12, 12, False),
            (0.397750618741, 12, 0, False),
        ],
        (12, 2): [
            (0.444749589997, 1, 0, False),
            (-0.459933105504, 3, 0, False),
            (0.279671059900, 5, 0, False),
            (-0.108574956028, 7, 0, False),
            (0.025424641809, 9, 0, False),
            (-0.002916406430, 11, 0, False),
            (0.707106781187, 12, 12, True),
        ],
        (12, 3): [
            (0.363136519601, 1, 1, False),
            (0.031606977062, 2, 1, True),
            (0.177701427127, 3, 1, False),
            (-0.226383087196, 4, 1, True),
            (0.391948911951, 5, 1, False),
            (-0.070618572850, 6, 1, True),
            (0.207895449378, 7, 1, False),
            (-0.254326617753, 8, 1, True),
            (0.261105934412, 9, 1, False),
            (-0.299580805629, 10, 1, True),
            (-0.176776695297, 11, 11, False),
            (0.200706986654, 11, 1, False),
            (-0.176776695297, 12, 11, True),
            (-0.507034541626, 12, 1, True),
        ],
        (12, 4): [
            (0.363136519601, 1, 1, True),
            (-0.031606977062, 2, 1, False),
            (0.177701427127, 3, 1, True),
            (0.226383087196, 4, 1, False),
            (0.391948911951, 5, 1, True),
            (0.070618572850, 6, 1, False),
            (0.207895449378, 7, 1, True),
            (0.254326617753, 8, 1, False),
            (0.261105934412, 9, 1, True),
            (0.299580805629, 10, 1, False),
            (0.176776695297, 11, 11, True),
            (0.200706986654, 11, 1, True),
            (-0.176776695297, 12, 11, False),
            (0.507034541626, 12, 1, False),
        ],
        (12, 5): [
            (0.568925587117, 2, 0, False),
            (-0.040654138851, 4, 0, False),
            (0.367746960814, 6, 0, False),
            (0.213908566225, 8, 0, False),
            (0.293520107050, 10, 0, False),
            (-0.500000000000, 12, 12, False),
            (0.396890617404, 12, 0, False),
        ],
        (12, 6): [
            (0.250872603002, 2, 1, False),
            (0.414841573939, 3, 1, True),
            (-0.284748313816, 4, 1, False),
            (-0.186128088043, 5, 1, True),
            (0.287673025798, 6, 1, False),
            (0.255879254708, 7, 1, True),
            (-0.008307222004, 8, 1, False),
            (0.046054757886, 9, 1, True),
            (0.135324735728, 10, 1, False),
            (-0.467707173347, 11, 11, True),
            (0.083171928314, 11, 1, True),
            (0.467707173347, 12, 11, False),
            (0.189983607273, 12, 1, False),
        ],
        (12, 7): [
            (0.250872603002, 2, 1, True),
            (-0.414841573939, 3, 1, False),
            (-0.284748313816, 4, 1, True),
            (0.186128088043, 5, 1, False),
            (0.287673025798, 6, 1, True),
            (-0.255879254708, 7, 1, False),
            (-0.008307222004, 8, 1, True),
            (-0.046054757886, 9, 1, False),
            (0.135324735728, 10, 1, True),
            (-0.467707173347, 11, 11, False),
            (-0.083171928314, 11, 1, False),
            (-0.467707173347, 12, 11, True),
            (0.189983607273, 12, 1, True),
        ],
        (12, 8): [
            (0.388393036561, 2, 2, False),
            (-0.091460261269, 3, 2, True),
            (0.178532361296, 4, 2, False),
            (-0.337559240353, 5, 2, True),
            (0.266539687782, 6, 2, False),
            (-0.248647092400, 7, 2, True),
            (0.012826807987, 8, 2, False),
            (-0.398657189475, 9, 2, True),
            (0.097477543982, 10, 10, False),
            (-0.102991712944, 10, 2, False),
            (0.134951548823, 11, 10, True),
            (-0.372456612307, 11, 2, True),
            (-0.093327643006, 12, 10, False),
            (-0.466100739637, 12, 2, False),
        ],
        (12, 9): [
            (0.388393036561, 2, 2, True),
            (0.091460261269, 3, 2, False),
            (0.178532361296, 4, 2, True),
            (0.337559240353, 5, 2, False),
            (0.266539687782, 6, 2, True),
            (0.248647092400, 7, 2, False),
            (0.012826807987, 8, 2, True),
            (0.398657189475, 9, 2, False),
            (-0.097477543982, 10, 10, True),
            (-0.102991712944, 10, 2, True),
            (0.134951548823, 11, 10, False),
            (0.372456612307, 11, 2, False),
            (0.093327643006, 12, 10, True),
            (-0.466100739637, 12, 2, True),
        ],
        (12, 10): [
            (0.253352458368, 3, 2, False),
            (0.375447352358, 4, 2, True),
            (-0.271728844037, 5, 2, False),
            (-0.267154366460, 6, 2, True),
            (0.339550757575, 7, 2, False),
            (0.184565440868, 8, 2, True),
            (0.009481477458, 9, 2, False),
            (0.347754095631, 10, 10, True),
            (-0.076424620626, 10, 2, True),
            (-0.481443744866, 11, 10, False),
            (0.121668698942, 11, 2, False),
            (-0.332949197990, 12, 10, True),
            (-0.126390767140, 12, 2, True),
        ],
        (12, 11): [
            (0.253352458368, 3, 2, True),
            (-0.375447352358, 4, 2, False),
            (-0.271728844037, 5, 2, True),
            (0.267154366460, 6, 2, False),
            (0.339550757575, 7, 2, True),
            (-0.184565440868, 8, 2, False),
            (0.009481477458, 9, 2, True),
            (0.347754095631, 10, 10, False),
            (0.076424620626, 10, 2, False),
            (0.481443744866, 11, 10, True),
            (0.121668698942, 11, 2, True),
            (-0.332949197990, 12, 10, False),
            (0.126390767140, 12, 2, False),
        ],
        (12, 12): [
            (0.395561033810, 3, 3, False),
            (-0.217065615882, 4, 3, True),
            (0.071103723730, 5, 3, False),
            (-0.438827954801, 6, 3, True),
            (0.022679128710, 7, 3, False),
            (-0.262109734901, 8, 3, True),
            (-0.066253039804, 9, 9, False),
            (-0.326767836296, 9, 3, False),
            (-0.109650891241, 10, 9, True),
            (-0.169079718000, 10, 3, True),
            (0.104755253846, 11, 9, False),
            (-0.464565430047, 11, 3, False),
            (0.057791093965, 12, 9, True),
            (0.384265470511, 12, 3, True),
        ],
        (12, 13): [
            (0.395561033810, 3, 3, True),
            (0.217065615882, 4, 3, False),
            (0.071103723730, 5, 3, True),
            (0.438827954801, 6, 3, False),
            (0.022679128710, 7, 3, True),
            (0.262109734901, 8, 3, False),
            (0.066253039804, 9, 9, True),
            (-0.326767836296, 9, 3, True),
            (-0.109650891241, 10, 9, False),
            (0.169079718000, 10, 3, False),
            (-0.104755253846, 11, 9, True),
            (-0.464565430047, 11, 3, True),
            (0.057791093965, 12, 9, False),
            (-0.384265470511, 12, 3, False),
        ],
        (12, 14): [
            (0.276482877712, 4, 3, False),
            (0.343871237373, 5, 3, True),
            (-0.259927506554, 6, 3, False),
            (-0.340454814880, 7, 3, True),
            (0.333856900768, 8, 3, False),
            (-0.258919111201, 9, 9, True),
            (0.086464876265, 9, 3, True),
            (0.428519376415, 10, 9, False),
            (-0.044739583496, 10, 3, False),
            (0.409387060571, 11, 9, True),
            (-0.154045593240, 11, 3, True),
            (-0.225849541831, 12, 9, False),
            (-0.088859313741, 12, 3, False),
        ],
        (12, 15): [
            (0.276482877712, 4, 3, True),
            (-0.343871237373, 5, 3, False),
            (-0.259927506554, 6, 3, True),
            (0.340454814880, 7, 3, False),
            (0.333856900768, 8, 3, True),
            (-0.258919111201, 9, 9, False),
            (-0.086464876265, 9, 3, False),
            (-0.428519376415, 10, 9, True),
            (-0.044739583496, 10, 3, True),
            (0.409387060571, 11, 9, False),
            (0.154045593240, 11, 3, False),
            (0.225849541831, 12, 9, True),
            (-0.088859313741, 12, 3, True),
        ],
        (12, 16): [
            (0.373841278515, 4, 4, False),
            (-0.322973880207, 5, 4, True),
            (-0.153462244480, 6, 4, False),
            (-0.409478170755, 7, 4, True),
            (0.054886228990, 8, 8, False),
            (-0.253801829245, 8, 4, False),
            (0.102013782066, 9, 8, True),
            (0.065461116487, 9, 4, True),
            (-0.116200944982, 10, 8, False),
            (-0.417632263777, 10, 4, False),
            (-0.088346526805, 11, 8, True),
            (0.453341396828, 11, 4, True),
            (0.041191780518, 12, 8, False),
            (0.282219845496, 12, 4, False),
        ],
        (12, 17): [
            (0.373841278515, 4, 4, True),
            (0.322973880207, 5, 4, False),
            (-0.153462244480, 6, 4, True),
            (0.409478170755, 7, 4, False),
            (-0.054886228990, 8, 8, True),
            (-0.253801829245, 8, 4, True),
            (0.102013782066, 9, 8, False),
            (-0.065461116487, 9, 4, False),
            (0.116200944982, 10, 8, True),
            (-0.417632263777, 10, 4, True),
            (-0.088346526805, 11, 8, False),
            (-0.453341396828, 11, 4, False),
            (-0.041191780518, 12, 8, True),
            (0.282219845496, 12, 4, True),
        ],
        (12, 18): [
            (0.322230769921, 5, 4, False),
            (0.298850647226, 6, 4, True),
            (-0.270368711141, 7, 4, False),
            (0.195808287174, 8, 8, True),
            (-0.417673351116, 8, 4, True),
            (-0.363937262623, 9, 8, False),
            (0.233534519162, 9, 4, False),
            (-0.414550396768, 10, 8, True),
            (0.029024333221, 10, 4, True),
            (0.315178914816, 11, 8, False),
            (-0.191681088900, 11, 4, False),
            (0.146952926761, 12, 8, True),
            (0.060056398749, 12, 4, True),
        ],
        (12, 19): [
            (0.322230769921, 5, 4, True),
            (-0.298850647226, 6, 4, False),
            (-0.270368711141, 7, 4, True),
            (0.195808287174, 8, 8, False),
            (0.417673351116, 8, 4, False),
            (0.363937262623, 9, 8, True),
            (0.233534519162, 9, 4, True),
            (-0.414550396768, 10, 8, False),
            (-0.029024333221, 10, 4, False),
            (-0.315178914816, 11, 8, True),
            (-0.191681088900, 11, 4, True),
            (0.146952926761, 12, 8, False),
            (-0.060056398749, 12, 4, False),
        ],
        (12, 20): [
            (0.315511507416, 5, 5, False),
            (-0.345246356157, 6, 5, True),
            (-0.056504198589, 7, 7, False),
            (-0.456090208360, 7, 5, False),
            (-0.113679076047, 8, 7, True),
            (-0.134506896712, 8, 5, True),
            (0.144942758913, 9, 7, False),
            (-0.226871303243, 9, 5, False),
            (0.131005615894, 10, 7, True),
            (0.547067833481, 10, 5, True),
            (-0.083957561782, 11, 7, False),
            (0.331230467033, 11, 5, False),
            (-0.034126181639, 12, 7, True),
            (-0.179386827463, 12, 5, True),
        ],
        (12, 21): [
            (0.315511507416, 5, 5, True),
            (0.345246356157, 6, 5, False),
            (0.056504198589, 7, 7, True),
            (-0.456090208360, 7, 5, True),
            (-0.113679076047, 8, 7, False),
            (0.134506896712, 8, 5, False),
            (-0.144942758913, 9, 7, True),
            (-0.226871303243, 9, 5, True),
            (0.131005615894, 10, 7, False),
            (-0.547067833481, 10, 5, False),
            (0.083957561782, 11, 7, True),
            (0.331230467033, 11, 5, True),
            (-0.034126181639, 12, 7, False),
            (0.179386827463, 12, 5, False),
        ],
        (12, 22): [
            (0.391472571190, 6, 5, False),
            (-0.149496057498, 7, 7, True),
            (0.203728785292, 7, 5, True),
            (0.300766564491, 8, 7, False),
            (-0.355871798324, 8, 5, False),
            (0.383482494424, 9, 7, True),
            (-0.428746462856, 9, 5, True),
            (-0.346608280010, 10, 7, False),
            (0.018797473217, 10, 5, False),
            (-0.222130829160, 11, 7, True),
            (0.236476325732, 11, 5, True),
            (0.090289389814, 12, 7, False),
            (0.031640862263, 12, 5, False),
        ],
        (12, 23): [
            (0.391472571190, 6, 5, True),
            (-0.149496057498, 7, 7, False),
            (-0.203728785292, 7, 5, False),
            (-0.300766564491, 8, 7, True),
            (-0.355871798324, 8, 5, True),
            (0.383482494424, 9, 7, False),
            (0.428746462856, 9, 5, False),
            (0.346608280010, 10, 7, True),
            (0.018797473217, 10, 5, True),
            (-0.222130829160, 11, 7, False),
            (-0.236476325732, 11, 5, False),
            (-0.090289389814, 12, 7, True),
            (0.031640862263, 12, 5, True),
        ],
        (12, 24): [
            (0.260981714126, 6, 6, False),
            (-0.760885910253, 8, 6, False),
            (0.582418405748, 10, 6, False),
            (-0.117174985030, 12, 6, False),
        ],
        (12, 25): [
            (0.184541939824, 6, 6, True),
            (0.391472571190, 7, 6, False),
            (-0.538027586849, 8, 6, True),
            (-0.542326144547, 9, 6, False),
            (0.411832004192, 10, 6, True),
            (0.229415733871, 11, 6, False),
            (-0.082855226500, 12, 6, True),
        ],
        (12, 26): [
            (0.553625819473, 7, 6, True),
            (-0.766964988847, 9, 6, True),
            (0.324442842262, 11, 6, True),
        ],
    },
)

Tetragonal = Symmetry(
    [
        Quaternion(np.array(q, dtype=np.float64))
        for q in [
            [1.0, 0.0, 0.0, 0.0],  # identity
            [0.5 * np.sqrt(2), 0.0, 0.0, 0.5 * np.sqrt(2)],  # angle axis 90 0 0 1
            [0.5 * np.sqrt(2), 0.0, 0.0, -0.5 * np.sqrt(2)],  # angle axis -90 0 0 1
            [0.0, 0.0, 0.0, 1.0],  # angle axis 180 0 0 1
            [0.0, 1.0, 0.0, 0.0],  # angle axis 180 1 0 0
            [0.0, 0.0, 1.0, 0.0],  # angle axis 180 0 1 0
            [0.0, 0.5 * np.sqrt(2), 0.5 * np.sqrt(2), 0.0],  # angle axis 180 1 1 0 norm
            [0.0, 0.5 * np.sqrt(2), -0.5 * np.sqrt(2), 0.0],  # angle axis 180 1 -1 0 norm
        ]
    ],
    rgb_vectors=[
        [0, 0, 1],
        [1, 0, 0],
        [1, 1, 0],
    ],
    fz_limiting_planes=[
        LimitingPlane(n, p)
        for n, p in [
            (np.array([0, 0, 1]), np.tan(np.pi / 8)),
            (np.array([0, 1, 0]), 1.0),
            (np.array([1, 0, 0]), 1.0),
            (np.array([1, 1, 0]) / np.sqrt(2), 1.0),
        ]
    ],
    expansion_table={
        (4, 1): [
            (0.447213595500, 0, 0, False),
            (0.534522483825, 2, 0, False),
            (0.717137165601, 4, 0, False),
        ],
        (4, 2): [
            (0.547722557505, 1, 1, False),
            (-0.267261241912, 2, 1, True),
            (0.447213595500, 3, 1, False),
            (-0.654653670708, 4, 1, True),
        ],
        (4, 3): [
            (0.547722557505, 1, 1, True),
            (0.267261241912, 2, 1, False),
            (0.447213595500, 3, 1, True),
            (0.654653670708, 4, 1, False),
        ],
        (4, 4): [
            (0.534522483825, 2, 2, False),
            (-0.707106781187, 3, 2, True),
            (-0.462910049886, 4, 2, False),
        ],
        (4, 5): [
            (0.534522483825, 2, 2, True),
            (0.707106781187, 3, 2, False),
            (-0.462910049886, 4, 2, True),
        ],
        (8, 1): [
            (0.471404520791, 0, 0, False),
            (-0.107443061870, 2, 0, False),
            (0.505711632993, 4, 0, False),
            (0.254256690465, 6, 0, False),
            (0.500000000000, 8, 8, False),
            (0.442541575271, 8, 0, False),
        ],
        (8, 2): [
            (0.516397779494, 1, 0, False),
            (-0.444949208315, 3, 0, False),
            (0.184900065408, 5, 0, False),
            (-0.034139437100, 7, 0, False),
            (0.707106781187, 8, 8, True),
        ],
        (8, 3): [
            (0.447213595500, 1, 1, False),
            (0.037986858820, 2, 1, True),
            (0.179786629990, 3, 1, False),
            (-0.326435455427, 4, 1, True),
            (0.413449115297, 5, 1, False),
            (-0.237835356004, 6, 1, True),
            (-0.204124145232, 7, 7, False),
            (0.234669832041, 7, 1, False),
            (-0.204124145232, 8, 7, True),
            (-0.542000524690, 8, 1, True),
        ],
        (8, 4): [
            (0.447213595500, 1, 1, True),
            (-0.037986858820, 2, 1, False),
            (0.179786629990, 3, 1, True),
            (0.326435455427, 4, 1, False),
            (0.413449115297, 5, 1, True),
            (0.237835356004, 6, 1, False),
            (0.204124145232, 7, 7, True),
            (0.234669832041, 7, 1, True),
            (-0.204124145232, 8, 7, False),
            (0.542000524690, 8, 1, False),
        ],
        (8, 5): [
            (0.644658371220, 2, 0, False),
            (0.063213954124, 4, 0, False),
            (0.381385035698, 6, 0, False),
            (-0.500000000000, 8, 8, False),
            (0.430075615404, 8, 0, False),
        ],
        (8, 6): [
            (0.339764794292, 2, 1, False),
            (0.502518907630, 3, 1, True),
            (-0.237227857296, 4, 1, False),
            (-0.092450032704, 5, 1, True),
            (0.265908011739, 6, 1, False),
            (-0.456435464588, 7, 7, True),
            (0.174912565570, 7, 1, True),
            (0.456435464588, 8, 7, False),
            (0.221906341150, 8, 1, False),
        ],
        (8, 7): [
            (0.339764794292, 2, 1, True),
            (-0.502518907630, 3, 1, False),
            (-0.237227857296, 4, 1, True),
            (0.092450032704, 5, 1, False),
            (0.265908011739, 6, 1, True),
            (-0.456435464588, 7, 7, False),
            (-0.174912565570, 7, 1, False),
            (-0.456435464588, 8, 7, True),
            (0.221906341150, 8, 1, True),
        ],
        (8, 8): [
            (0.474455714591, 2, 2, False),
            (-0.136557748400, 3, 2, True),
            (0.083163458095, 4, 2, False),
            (-0.525484654665, 5, 2, True),
            (0.133972825411, 6, 6, False),
            (0.090324460466, 6, 2, False),
            (0.183449846426, 7, 6, True),
            (-0.414202864440, 7, 2, True),
            (-0.125320102957, 8, 6, False),
            (-0.475566251764, 8, 2, False),
        ],
        (8, 9): [
            (0.474455714591, 2, 2, True),
            (0.136557748400, 3, 2, False),
            (0.083163458095, 4, 2, True),
            (0.525484654665, 5, 2, False),
            (-0.133972825411, 6, 6, True),
            (0.090324460466, 6, 2, True),
            (0.183449846426, 7, 6, False),
            (0.414202864440, 7, 2, False),
            (0.125320102957, 8, 6, True),
            (-0.475566251764, 8, 2, True),
        ],
        (8, 10): [
            (0.403943267267, 3, 2, False),
            (0.459201542920, 4, 2, True),
            (-0.177646236674, 5, 2, False),
            (0.339683110243, 6, 6, True),
            (-0.229014306207, 6, 2, True),
            (-0.465130254710, 7, 6, False),
            (0.298203785320, 7, 2, False),
            (-0.317744454651, 8, 6, True),
            (-0.142619201675, 8, 2, True),
        ],
        (8, 11): [
            (0.403943267267, 3, 2, True),
            (-0.459201542920, 4, 2, False),
            (-0.177646236674, 5, 2, True),
            (0.339683110243, 6, 6, False),
            (0.229014306207, 6, 2, False),
            (0.465130254710, 7, 6, True),
            (0.298203785320, 7, 2, True),
            (-0.317744454651, 8, 6, False),
            (0.142619201675, 8, 2, False),
        ],
        (8, 12): [
            (0.460566186472, 3, 3, False),
            (-0.285631023499, 4, 3, True),
            (-0.113227703414, 5, 5, False),
            (-0.253184841771, 5, 3, False),
            (-0.182574185835, 6, 5, True),
            (-0.497468338163, 6, 3, True),
            (0.169841555122, 7, 5, False),
            (-0.426742963749, 7, 3, False),
            (0.091287092918, 8, 5, True),
            (0.359546247753, 8, 3, True),
        ],
        (8, 13): [
            (0.460566186472, 3, 3, True),
            (0.285631023499, 4, 3, False),
            (0.113227703414, 5, 5, True),
            (-0.253184841771, 5, 3, True),
            (-0.182574185835, 6, 5, False),
            (0.497468338163, 6, 3, False),
            (-0.169841555122, 7, 5, True),
            (-0.426742963749, 7, 3, True),
            (0.091287092918, 8, 5, False),
            (-0.359546247753, 8, 3, False),
        ],
        (8, 14): [
            (0.510952308021, 4, 3, False),
            (-0.253184841771, 5, 5, True),
            (0.339683110243, 5, 3, True),
            (0.408248290464, 6, 5, False),
            (-0.158910431541, 6, 3, False),
            (0.379777262656, 7, 5, True),
            (-0.419859561380, 7, 3, True),
            (-0.204124145232, 8, 5, False),
            (-0.073088168276, 8, 3, False),
        ],
        (8, 15): [
            (0.510952308021, 4, 3, True),
            (-0.253184841771, 5, 5, False),
            (-0.339683110243, 5, 3, False),
            (-0.408248290464, 6, 5, True),
            (-0.158910431541, 6, 3, True),
            (0.379777262656, 7, 5, False),
            (0.419859561380, 7, 3, False),
            (0.204124145232, 8, 5, True),
            (-0.073088168276, 8, 3, True),
        ],
        (8, 16): [
            (0.442497678869, 4, 4, False),
            (-0.852802865422, 6, 4, False),
            (0.277350098113, 8, 4, False),
        ],
        (8, 17): [
            (0.312893109387, 4, 4, True),
            (0.554700196225, 5, 4, False),
            (-0.603022689156, 6, 4, True),
            (-0.438529009654, 7, 4, False),
            (0.196116135138, 8, 4, True),
        ],
        (8, 18): [
            (0.784464540553, 5, 4, True),
            (-0.620173672946, 7, 4, True),
        ],
        (10, 1): [
            (0.301511344578, 0, 0, False),
            (-0.204836622600, 2, 0, False),
            (-0.354787437593, 4, 0, False),
            (0.453152947230, 6, 0, False),
            (-0.486664263392, 8, 8, False),
            (-0.188068852457, 8, 0, False),
            (-0.512989176043, 10, 8, False),
            (0.023264875053, 10, 0, False),
        ],
        (10, 2): [
            (0.381385035698, 1, 0, False),
            (0.091605722483, 3, 0, False),
            (-0.480384461415, 5, 0, False),
            (0.329852939572, 7, 0, False),
            (-0.486664263392, 8, 8, True),
            (-0.081127391431, 9, 0, False),
            (-0.512989176043, 10, 8, True),
        ],
        (10, 3): [
            (0.252262489555, 1, 1, False),
            (0.067048523440, 2, 1, True),
            (-0.381646886080, 3, 1, False),
            (0.212026047822, 4, 1, True),
            (-0.392441964101, 6, 1, True),
            (0.336816534854, 7, 7, False),
            (0.186438618019, 7, 1, False),
            (0.183941801845, 8, 7, True),
            (0.213250034125, 8, 1, True),
            (-0.298807152334, 9, 9, False),
            (0.217414138370, 9, 7, False),
            (-0.077135805049, 9, 1, False),
            (0.298807152334, 10, 9, True),
            (0.356201767609, 10, 7, True),
            (-0.032606415132, 10, 1, True),
        ],
        (10, 4): [
            (0.252262489555, 1, 1, True),
            (-0.067048523440, 2, 1, False),
            (-0.381646886080, 3, 1, True),
            (-0.212026047822, 4, 1, False),
            (0.392441964101, 6, 1, False),
            (-0.336816534854, 7, 7, True),
            (0.186438618019, 7, 1, True),
            (0.183941801845, 8, 7, False),
            (-0.213250034125, 8, 1, False),
            (-0.298807152334, 9, 9, True),
            (-0.217414138370, 9, 7, True),
            (-0.077135805049, 9, 1, True),
            (-0.298807152334, 10, 9, False),
            (0.356201767609, 10, 7, False),
            (0.032606415132, 10, 1, False),
        ],
        (10, 5): [
            (0.399800149875, 2, 1, False),
            (-0.158034885310, 3, 1, True),
            (-0.284462793558, 4, 1, False),
            (0.366899692853, 5, 1, True),
            (-0.036563621206, 6, 1, False),
            (0.251048222627, 7, 7, True),
            (-0.288615754745, 7, 1, True),
            (-0.137102124277, 8, 7, False),
            (0.087164588523, 8, 1, False),
            (-0.400891862869, 9, 9, True),
            (0.162050930888, 9, 7, True),
            (0.084323997310, 9, 1, True),
            (-0.400891862869, 10, 9, False),
            (-0.265497122027, 10, 7, False),
            (-0.017498438577, 10, 1, False),
        ],
        (10, 6): [
            (0.399800149875, 2, 1, True),
            (0.158034885310, 3, 1, False),
            (-0.284462793558, 4, 1, True),
            (-0.366899692853, 5, 1, False),
            (-0.036563621206, 6, 1, True),
            (0.251048222627, 7, 7, False),
            (0.288615754745, 7, 1, False),
            (0.137102124277, 8, 7, True),
            (0.087164588523, 8, 1, True),
            (0.400891862869, 9, 9, False),
            (0.162050930888, 9, 7, False),
            (-0.084323997310, 9, 1, False),
            (-0.400891862869, 10, 9, True),
            (0.265497122027, 10, 7, True),
            (-0.017498438577, 10, 1, True),
        ],
        (10, 7): [
            (0.204836622600, 2, 2, False),
            (0.307254933900, 3, 2, True),
            (-0.229014306207, 4, 2, False),
            (-0.351467511677, 6, 6, False),
            (-0.236959348033, 6, 2, False),
            (-0.320844473960, 7, 6, True),
            (-0.348794716145, 7, 2, True),
            (-0.051298917604, 8, 6, False),
            (0.307703809134, 8, 2, False),
            (-0.383482494424, 9, 6, True),
            (0.184219031546, 9, 2, True),
            (0.351907671539, 10, 6, False),
            (-0.069014772468, 10, 2, False),
        ],
        (10, 8): [
            (0.204836622600, 2, 2, True),
            (-0.307254933900, 3, 2, False),
            (-0.229014306207, 4, 2, True),
            (0.351467511677, 6, 6, True),
            (-0.236959348033, 6, 2, True),
            (-0.320844473960, 7, 6, False),
            (0.348794716145, 7, 2, False),
            (0.051298917604, 8, 6, True),
            (0.307703809134, 8, 2, True),
            (-0.383482494424, 9, 6, False),
            (-0.184219031546, 9, 2, False),
            (-0.351907671539, 10, 6, True),
            (-0.069014772468, 10, 2, True),
        ],
        (10, 9): [
            (0.221248839434, 3, 3, False),
            (0.323875137816, 4, 3, True),
            (0.294174202707, 5, 5, False),
            (-0.219264504827, 5, 3, False),
            (0.345134244981, 6, 5, True),
            (0.044781107552, 6, 3, True),
            (-0.095130298831, 7, 5, False),
            (-0.286828643106, 7, 3, False),
            (0.251312344975, 8, 5, True),
            (-0.359937016533, 8, 3, True),
            (-0.392952623997, 9, 5, False),
            (0.265897268632, 9, 3, False),
            (-0.260239232639, 10, 5, True),
            (0.116382522918, 10, 3, True),
        ],
        (10, 10): [
            (0.221248839434, 3, 3, True),
            (-0.323875137816, 4, 3, False),
            (-0.294174202707, 5, 5, True),
            (-0.219264504827, 5, 3, True),
            (0.345134244981, 6, 5, False),
            (-0.044781107552, 6, 3, False),
            (0.095130298831, 7, 5, True),
            (-0.286828643106, 7, 3, True),
            (0.251312344975, 8, 5, False),
            (0.359937016533, 8, 3, False),
            (0.392952623997, 9, 5, True),
            (0.265897268632, 9, 3, True),
            (-0.260239232639, 10, 5, False),
            (-0.116382522918, 10, 3, False),
        ],
        (10, 11): [
            (0.354787437593, 4, 4, True),
            (-0.480384461415, 5, 4, False),
            (-0.253320198552, 6, 4, True),
            (-0.184219031546, 7, 4, False),
            (-0.494913397732, 8, 4, True),
            (0.485071250073, 9, 4, False),
            (0.254981332407, 10, 4, True),
        ],
        (12, 1): [
            (0.392232270276, 0, 0, False),
            (0.189641862372, 2, 0, False),
            (-0.032523311081, 4, 0, False),
            (0.189804883001, 6, 0, False),
            (0.290837525374, 8, 8, False),
            (0.576465458131, 8, 0, False),
            (0.250856655851, 10, 8, False),
            (0.097840035683, 10, 0, False),
            (0.320131960369, 12, 8, False),
            (0.425700662220, 12, 0, False),
        ],
        (12, 2): [
            (0.296499726664, 1, 0, False),
            (0.250872603002, 3, 0, False),
            (-0.228821776281, 5, 0, False),
            (-0.338885468814, 7, 0, False),
            (0.411306372830, 8, 8, True),
            (0.406794268945, 9, 0, False),
            (0.354764884916, 10, 8, True),
            (-0.128321882898, 11, 0, False),
            (0.452734960103, 12, 8, True),
        ],
        (12, 3): [
            (0.432218910754, 1, 1, False),
            (-0.039832758447, 2, 1, True),
            (0.105387572884, 3, 1, False),
            (0.012472120460, 4, 1, True),
            (0.067549323737, 5, 1, False),
            (-0.105478166533, 6, 1, True),
            (-0.175305753141, 7, 7, False),
            (0.332912534274, 7, 1, False),
            (-0.070538461000, 8, 7, True),
            (-0.419440230599, 8, 1, True),
            (0.169960450170, 9, 9, False),
            (-0.123664392040, 9, 7, False),
            (0.277872294232, 9, 1, False),
            (-0.093763319599, 10, 9, True),
            (-0.111773295644, 10, 7, True),
            (-0.087992061142, 10, 1, True),
            (0.107492426937, 11, 9, False),
            (-0.095509527695, 11, 7, False),
            (0.117836152597, 11, 1, False),
            (-0.177903390547, 12, 9, True),
            (-0.194108512755, 12, 7, True),
            (-0.455928951469, 12, 1, True),
        ],
        (12, 4): [
            (0.432218910754, 1, 1, True),
            (0.039832758447, 2, 1, False),
            (0.105387572884, 3, 1, True),
            (-0.012472120460, 4, 1, False),
            (0.067549323737, 5, 1, True),
            (0.105478166533, 6, 1, False),
            (0.175305753141, 7, 7, True),
            (0.332912534274, 7, 1, True),
            (-0.070538461000, 8, 7, False),
            (0.419440230599, 8, 1, False),
            (0.169960450170, 9, 9, True),
            (0.123664392040, 9, 7, True),
            (0.277872294232, 9, 1, True),
            (0.093763319599, 10, 9, False),
            (-0.111773295644, 10, 7, False),
            (0.087992061142, 10, 1, False),
            (0.107492426937, 11, 9, True),
            (0.095509527695, 11, 7, True),
            (0.117836152597, 11, 1, True),
            (0.177903390547, 12, 9, False),
            (-0.194108512755, 12, 7, False),
            (0.455928951469, 12, 1, False),
        ],
        (12, 5): [
            (0.252855816496, 2, 0, False),
            (0.487849666210, 4, 0, False),
            (0.284707324502, 6, 0, False),
            (-0.290837525374, 8, 8, False),
            (-0.068885809462, 8, 0, False),
            (-0.250856655851, 10, 8, False),
            (0.475548080414, 10, 0, False),
            (-0.320131960369, 12, 8, False),
            (0.368940573924, 12, 0, False),
        ],
        (12, 6): [
            (0.370505722244, 2, 1, False),
            (-0.075534195235, 3, 1, True),
            (0.049463100283, 4, 1, False),
            (0.129912169350, 5, 1, True),
            (-0.300506526706, 6, 1, False),
            (-0.268045852644, 7, 7, True),
            (0.281621218025, 7, 1, True),
            (0.107854657273, 8, 7, False),
            (0.035797627448, 8, 1, False),
            (0.292356879827, 9, 9, True),
            (-0.189085222887, 9, 7, True),
            (-0.353594179455, 9, 1, True),
            (0.161286649529, 10, 9, False),
            (0.170903508851, 10, 7, False),
            (0.141385956071, 10, 1, False),
            (0.184902725975, 11, 9, True),
            (-0.146035896301, 11, 7, True),
            (0.156487100173, 11, 1, True),
            (0.306019901214, 12, 9, False),
            (0.296795632058, 12, 7, False),
            (0.010650507010, 12, 1, False),
        ],
        (12, 7): [
            (0.370505722244, 2, 1, True),
            (0.075534195235, 3, 1, False),
            (0.049463100283, 4, 1, True),
            (-0.129912169350, 5, 1, False),
            (-0.300506526706, 6, 1, True),
            (-0.268045852644, 7, 7, False),
            (-0.281621218025, 7, 1, False),
            (-0.107854657273, 8, 7, True),
            (0.035797627448, 8, 1, True),
            (-0.292356879827, 9, 9, False),
            (-0.189085222887, 9, 7, False),
            (0.353594179455, 9, 1, False),
            (0.161286649529, 10, 9, True),
            (-0.170903508851, 10, 7, True),
            (0.141385956071, 10, 1, True),
            (-0.184902725975, 11, 9, False),
            (-0.146035896301, 11, 7, False),
            (-0.156487100173, 11, 1, False),
            (0.306019901214, 12, 9, True),
            (-0.296795632058, 12, 7, True),
            (0.010650507010, 12, 1, True),
        ],
        (12, 8): [
            (0.442497678869, 2, 2, False),
            (-0.056666344859, 3, 2, True),
            (0.104968535149, 4, 2, False),
            (-0.060776518545, 5, 2, True),
            (0.157728793825, 6, 6, False),
            (0.106340731104, 6, 2, False),
            (0.111531099702, 7, 6, True),
            (-0.415970779830, 7, 2, True),
            (0.065693500659, 8, 6, False),
            (-0.033775383295, 8, 2, False),
            (0.145680385860, 9, 6, True),
            (-0.443223093433, 9, 2, True),
            (0.085558865304, 10, 10, False),
            (-0.018437812094, 10, 6, False),
            (0.065087144068, 10, 2, False),
            (-0.118450885370, 11, 10, True),
            (0.154064915405, 11, 6, True),
            (-0.228447299175, 11, 2, True),
            (-0.081916376951, 12, 10, False),
            (-0.166925126444, 12, 6, False),
            (-0.452839237991, 12, 2, False),
        ],
        (12, 9): [
            (0.442497678869, 2, 2, True),
            (0.056666344859, 3, 2, False),
            (0.104968535149, 4, 2, True),
            (0.060776518545, 5, 2, False),
            (-0.157728793825, 6, 6, True),
            (0.106340731104, 6, 2, True),
            (0.111531099702, 7, 6, False),
            (0.415970779830, 7, 2, False),
            (-0.065693500659, 8, 6, True),
            (-0.033775383295, 8, 2, True),
            (0.145680385860, 9, 6, False),
            (0.443223093433, 9, 2, False),
            (0.085558865304, 10, 10, True),
            (0.018437812094, 10, 6, True),
            (0.065087144068, 10, 2, True),
            (0.118450885370, 11, 10, False),
            (0.154064915405, 11, 6, False),
            (0.228447299175, 11, 2, False),
            (-0.081916376951, 12, 10, True),
            (0.166925126444, 12, 6, True),
            (-0.452839237991, 12, 2, True),
        ],
        (12, 10): [
            (0.384088152860, 3, 1, False),
            (-0.190911063141, 4, 1, True),
            (0.387742202207, 5, 1, False),
            (-0.175047629732, 6, 1, True),
            (0.191672113895, 7, 7, False),
            (0.003497689606, 7, 1, False),
            (0.077123857538, 8, 7, True),
            (0.158634780619, 8, 1, True),
            (-0.253401516900, 9, 9, False),
            (0.135209569630, 9, 7, False),
            (0.111931532410, 9, 1, False),
            (0.139795860698, 10, 9, True),
            (0.122208332980, 10, 7, True),
            (-0.404557164666, 10, 1, True),
            (-0.160265191189, 11, 9, False),
            (0.104426196759, 11, 7, False),
            (0.183764675255, 11, 1, False),
            (0.265243996361, 12, 9, True),
            (0.212230279374, 12, 7, True),
            (-0.297082282175, 12, 1, True),
        ],
        (12, 11): [
            (0.384088152860, 3, 1, True),
            (0.190911063141, 4, 1, False),
            (0.387742202207, 5, 1, True),
            (0.175047629732, 6, 1, False),
            (-0.191672113895, 7, 7, True),
            (0.003497689606, 7, 1, True),
            (0.077123857538, 8, 7, False),
            (-0.158634780619, 8, 1, False),
            (-0.253401516900, 9, 9, True),
            (-0.135209569630, 9, 7, True),
            (0.111931532410, 9, 1, True),
            (-0.139795860698, 10, 9, False),
            (0.122208332980, 10, 7, False),
            (0.404557164666, 10, 1, False),
            (-0.160265191189, 11, 9, True),
            (-0.104426196759, 11, 7, True),
            (0.183764675255, 11, 1, True),
            (-0.265243996361, 12, 9, False),
            (0.212230279374, 12, 7, False),
            (0.297082282175, 12, 1, False),
        ],
        (12, 12): [
            (0.374360212519, 3, 2, False),
            (-0.008474096001, 4, 2, True),
            (-0.009199650615, 5, 2, False),
            (0.257851850711, 6, 6, True),
            (0.443122538303, 6, 2, True),
            (-0.182328792179, 7, 6, False),
            (0.116894430002, 7, 2, False),
            (0.107394409821, 8, 6, True),
            (-0.004165764533, 8, 2, True),
            (-0.238155356389, 9, 6, False),
            (-0.170902988223, 9, 2, False),
            (0.198580732519, 10, 10, True),
            (-0.030141763315, 10, 6, True),
            (-0.263745531668, 10, 2, True),
            (0.274922575243, 11, 10, False),
            (-0.251862216171, 11, 6, False),
            (0.296511210607, 11, 2, False),
            (-0.190126576392, 12, 10, True),
            (-0.272885829784, 12, 6, True),
            (-0.070801031979, 12, 2, True),
        ],
        (12, 13): [
            (0.374360212519, 3, 2, True),
            (0.008474096001, 4, 2, False),
            (-0.009199650615, 5, 2, True),
            (0.257851850711, 6, 6, False),
            (-0.443122538303, 6, 2, False),
            (0.182328792179, 7, 6, True),
            (0.116894430002, 7, 2, True),
            (0.107394409821, 8, 6, False),
            (0.004165764533, 8, 2, False),
            (0.238155356389, 9, 6, True),
            (-0.170902988223, 9, 2, True),
            (-0.198580732519, 10, 10, False),
            (-0.030141763315, 10, 6, False),
            (0.263745531668, 10, 2, False),
            (0.274922575243, 11, 10, True),
            (0.251862216171, 11, 6, True),
            (0.296511210607, 11, 2, True),
            (0.190126576392, 12, 10, False),
            (-0.272885829784, 12, 6, False),
            (0.070801031979, 12, 2, False),
        ],
        (12, 14): [
            (0.446431068924, 3, 3, False),
            (-0.096878023775, 4, 3, True),
            (-0.147919605103, 5, 5, False),
            (0.085052132284, 5, 3, False),
            (-0.138737175662, 6, 5, True),
            (-0.219613714363, 6, 3, True),
            (-0.014810485202, 7, 5, False),
            (-0.192017760205, 7, 3, False),
            (-0.144137515133, 8, 5, True),
            (-0.340622761029, 8, 3, True),
            (0.095509527695, 9, 5, False),
            (-0.343820694088, 9, 3, False),
            (-0.076769207397, 10, 5, True),
            (-0.302747875142, 10, 3, True),
            (0.185924295771, 11, 5, False),
            (-0.269429901629, 11, 3, False),
            (0.140969270767, 12, 5, True),
            (0.410992518246, 12, 3, True),
        ],
        (12, 15): [
            (0.446431068924, 3, 3, True),
            (0.096878023775, 4, 3, False),
            (0.147919605103, 5, 5, True),
            (0.085052132284, 5, 3, True),
            (-0.138737175662, 6, 5, False),
            (0.219613714363, 6, 3, False),
            (0.014810485202, 7, 5, True),
            (-0.192017760205, 7, 3, True),
            (-0.144137515133, 8, 5, False),
            (0.340622761029, 8, 3, False),
            (-0.095509527695, 9, 5, True),
            (-0.343820694088, 9, 3, True),
            (-0.076769207397, 10, 5, False),
            (0.302747875142, 10, 3, False),
            (-0.185924295771, 11, 5, True),
            (-0.269429901629, 11, 3, True),
            (0.140969270767, 12, 5, False),
            (-0.410992518246, 12, 3, False),
        ],
        (12, 16): [
            (0.416415387486, 4, 2, False),
            (-0.452068996506, 5, 2, True),
            (-0.130357906588, 6, 6, False),
            (-0.075331956594, 6, 2, False),
            (-0.092176959730, 7, 6, True),
            (0.121129243841, 7, 2, True),
            (-0.054293620174, 8, 6, False),
            (0.204704838355, 8, 2, False),
            (-0.120400274871, 9, 6, True),
            (-0.136708995559, 9, 2, True),
            (-0.289275225086, 10, 10, False),
            (0.015238274055, 10, 6, False),
            (-0.218973450863, 10, 2, False),
            (0.400483414609, 11, 10, True),
            (-0.127329825860, 11, 6, True),
            (-0.250358365534, 11, 2, True),
            (0.276959942100, 12, 10, False),
            (0.137958387385, 12, 6, False),
            (-0.177418179246, 12, 2, False),
        ],
        (12, 17): [
            (0.416415387486, 4, 2, True),
            (0.452068996506, 5, 2, False),
            (0.130357906588, 6, 6, True),
            (-0.075331956594, 6, 2, True),
            (-0.092176959730, 7, 6, False),
            (-0.121129243841, 7, 2, False),
            (0.054293620174, 8, 6, True),
            (0.204704838355, 8, 2, True),
            (-0.120400274871, 9, 6, False),
            (0.136708995559, 9, 2, False),
            (-0.289275225086, 10, 10, True),
            (-0.015238274055, 10, 6, True),
            (-0.218973450863, 10, 2, True),
            (-0.400483414609, 11, 10, False),
            (-0.127329825860, 11, 6, False),
            (0.250358365534, 11, 2, False),
            (0.276959942100, 12, 10, True),
            (-0.137958387385, 12, 6, True),
            (-0.177418179246, 12, 2, True),
        ],
        (12, 18): [
            (0.381430446788, 4, 3, False),
            (-0.247516841460, 5, 5, True),
            (0.158132709452, 5, 3, True),
            (0.232151698141, 6, 5, False),
            (0.335641153507, 6, 3, False),
            (-0.024782681884, 7, 5, True),
            (0.199616081549, 7, 3, True),
            (0.241188194471, 8, 5, False),
            (0.086359226752, 8, 3, False),
            (0.159818007952, 9, 5, True),
            (0.128459454195, 10, 5, False),
            (-0.208904779587, 10, 3, False),
            (0.311110852466, 11, 5, True),
            (-0.500936063658, 11, 3, True),
            (-0.235886707640, 12, 5, False),
            (-0.080908473228, 12, 3, False),
        ],
        (12, 19): [
            (0.381430446788, 4, 3, True),
            (-0.247516841460, 5, 5, False),
            (-0.158132709452, 5, 3, False),
            (-0.232151698141, 6, 5, True),
            (0.335641153507, 6, 3, True),
            (-0.024782681884, 7, 5, False),
            (-0.199616081549, 7, 3, False),
            (-0.241188194471, 8, 5, True),
            (0.086359226752, 8, 3, True),
            (0.159818007952, 9, 5, False),
            (-0.128459454195, 10, 5, True),
            (-0.208904779587, 10, 3, True),
            (0.311110852466, 11, 5, False),
            (0.500936063658, 11, 3, False),
            (0.235886707640, 12, 5, True),
            (-0.080908473228, 12, 3, True),
        ],
        (12, 20): [
            (0.509070341008, 4, 4, False),
            (-0.094902441501, 6, 4, False),
            (-0.505035373756, 8, 4, False),
            (-0.557623169719, 10, 4, False),
            (0.407230384857, 12, 4, False),
        ],
        (12, 21): [
            (0.359967090228, 4, 4, True),
            (0.397958591720, 5, 4, False),
            (-0.067106159936, 6, 4, True),
            (0.321308055294, 7, 4, False),
            (-0.357113937522, 8, 4, True),
            (-0.394299124655, 10, 4, True),
            (-0.488252079237, 11, 4, False),
            (0.287955366638, 12, 4, True),
        ],
        (12, 22): [
            (0.562798437674, 5, 4, True),
            (0.454398209496, 7, 4, True),
            (-0.690492712314, 11, 4, True),
        ],
        (12, 23): [
            (0.295133990584, 5, 5, False),
            (-0.461354849561, 6, 5, True),
            (-0.354604321484, 7, 5, False),
            (-0.363803437554, 9, 5, False),
            (0.505089189663, 10, 5, True),
            (0.393444737682, 11, 5, False),
            (-0.178987746151, 12, 5, True),
        ],
        (12, 24): [
            (0.295133990584, 5, 5, True),
            (0.461354849561, 6, 5, False),
            (-0.354604321484, 7, 5, True),
            (-0.363803437555, 9, 5, True),
            (-0.505089189663, 10, 5, False),
            (0.393444737682, 11, 5, True),
            (0.178987746151, 12, 5, False),
        ],
        (12, 25): [
            (0.184541939824, 6, 6, False),
            (-0.391472571190, 7, 6, True),
            (-0.538027586849, 8, 6, False),
            (0.542326144547, 9, 6, True),
            (0.411832004192, 10, 6, False),
            (-0.229415733871, 11, 6, True),
            (-0.082855226500, 12, 6, False),
        ],
        (12, 26): [
            (0.184541939824, 6, 6, True),
            (0.391472571190, 7, 6, False),
            (-0.538027586849, 8, 6, True),
            (-0.542326144547, 9, 6, False),
            (0.411832004192, 10, 6, True),
            (0.229415733871, 11, 6, False),
            (-0.082855226500, 12, 6, True),
        ],
    },
)

symmetries = {"cubic": Cubic, "hexagonal": Hexagonal, "tetragonal": Tetragonal}



def test_project_to_standard_triangle():
    from mcrpy.orientation.test_orientation import _generate_axis_testdata

    shape = [100, 100]
    ori_axis = _generate_axis_testdata(shape)
    oris_sst = Cubic.project_to_standard_triangle(ori_axis)
    assert tf.reduce_all(Cubic.in_standard_triangle(oris_sst))


def test_project_specific_to_fz():
    ori = Axis(tf.constant([[0, 0, -1, 1 * np.pi / 4]], dtype=tf.float64)).to_quaternion()
    ori = Cubic.project_to_fz(ori)
    assert Cubic.all_in_fz(ori, EPS=1e-12)


def test_project_to_fz():
    from mcrpy.orientation.test_orientation import _generate_axis_testdata

    ori = _generate_axis_testdata([100, 100]).astype(Quaternion)
    assert not Cubic.all_in_fz(ori)
    ori = Cubic.project_to_fz(ori)
    assert Cubic.all_in_fz(ori, EPS=1e-12)


def test_project_to_fz_profile():
    from mcrpy.orientation.test_orientation import _generate_axis_testdata

    ori_og = _generate_axis_testdata([100, 100, 100]).astype(Quaternion)
    assert not Cubic.all_in_fz(ori_og)

    ori = Cubic.project_all_to_fz(ori_og)
    assert Cubic.all_in_fz(ori, EPS=1e-12)
    ori2 = Cubic.project_all_to_fz_naive(ori_og)
    assert Cubic.all_in_fz(ori2, EPS=1e-12)



def test_project_specific_to_fz_SHSH():
    from mcrpy.src.SHSH import z_symm
    from mcrpy.orientation import Hypersphere

    ori = Axis(tf.constant([[0, 0, -1, 1 * np.pi / 4]], dtype=tf.float64)).to_quaternion()
    ori_hs = ori.astype(Hypersphere)
    for order, lambda_shsh in Cubic.expansion_table:
        s_1 = z_symm(ori_hs, Cubic, order, lambda_shsh)
        ori = Cubic.project_to_fz(ori)
        ori_hs = ori.astype(Hypersphere)
        s_1_fz = z_symm(ori_hs, Cubic, order, lambda_shsh)
        assert tf.reduce_max(tf.math.abs(s_1 - s_1_fz)) < 0.001


def test_project_to_fz_SHSH():
    from mcrpy.src.SHSH import z_symm
    from mcrpy.orientation import Hypersphere
    from mcrpy.orientation.test_orientation import _generate_axis_testdata

    ori = _generate_axis_testdata([100, 100]).to_quaternion()
    ori_og = ori
    for order, lambda_shsh in Cubic.expansion_table:
        s_1 = z_symm(ori_og, Cubic, order, lambda_shsh)
        ori = Cubic.project_to_fz(ori_og)
        s_1_fz = z_symm(ori, Cubic, order, lambda_shsh)
        assert tf.reduce_max(tf.math.abs(ori_og.x - ori.x)) > 0.001
        assert tf.reduce_max(tf.math.abs(s_1 - s_1_fz)) < 0.001


def test_appy_symmetries_SHSH():
    from mcrpy.src.SHSH import z_symm
    from mcrpy.orientation import Hypersphere
    from mcrpy.orientation.test_orientation import _generate_axis_testdata

    ori = _generate_axis_testdata([100, 100]).to_quaternion()
    for order, lambda_shsh in Cubic.expansion_table:
        s_1 = z_symm(ori, Cubic, order, lambda_shsh)
        oris_seq = Cubic.apply_to_orientation(ori)
        for ori_seq in oris_seq:
            s_1_fz = z_symm(ori_seq, Cubic, order, lambda_shsh)
            assert tf.reduce_max(tf.math.abs(s_1 - s_1_fz)) < 0.001


def plot_color_key(n_samples: int = 100, axis: bool = False, savefig: bool = True):  # sourcery skip: extract-method
    # mesh 2D grid
    phi_proj = np.arange(0, 0.25 * np.pi, 0.25 * np.pi / n_samples)
    # phi_proj = np.arange(0, 2.0*(1 + 1 / n_samples)*np.pi, 2*np.pi/n_samples)
    r_proj = np.arange(0, 0.7, 0.7 * 1 / n_samples)
    # r_proj = np.arange(0, 1*(1 + 1 / n_samples), 1 / n_samples)
    phi_proj_mg, r_proj_mg = np.meshgrid(phi_proj, r_proj)
    # convert to spherical coords
    phi = phi_proj_mg
    theta = 2 * np.arctan(r_proj_mg)
    # convert to vectors or unit length
    vec_x = np.sin(theta) * np.cos(phi)
    vec_y = np.sin(theta) * np.sin(phi)
    vec_z = np.cos(theta)
    vec = np.stack([vec_x, vec_y, vec_z], axis=-1).astype(np.float64)
    vs = tf.constant(vec, dtype=tf.float64)
    rgb = tf.einsum("ij,...j", Cubic.standard_triangle, vs)
    rgb = tf.math.sqrt(rgb)
    rgb_norm = tf.reduce_max(rgb, axis=-1, keepdims=True)
    rgb = tf.where(rgb_norm < 1e-4, ONE, rgb / rgb_norm).numpy()
    for i in range(n_samples):
        for j in range(n_samples):
            if np.isnan(rgb[i, j]).any():
                for c_index in range(3):
                    rgb[i, j, c_index] = 1
    # print(rgb.shape)
    f = rgb
    assert f.shape == (n_samples, n_samples, 3)
    # make plot
    if axis:
        import matplotlib

        matplotlib.rcParams.update(
            {
                "pgf.texsystem": "pdflatex",
                "font.family": "serif",
                "font.size": 14,
                # 'font.size': 10,
                "figure.titlesize": "medium",
                "text.usetex": "True",
                "pgf.rcfonts": "False",
                "pgf.preamble": r"\usepackage{amsmath}\usepackage{amsfonts}\usepackage{mathrsfs}",
            }
        )
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=[2.5, 2.5] if axis else [3.5, 3.5])
    ax = fig.add_axes([0.01, 0.01, 0.99, 0.99], polar=True)
    if axis:
        ax.set_xticks([np.pi * i for i in [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75]])
        ax.set_yticks([])
    ax.pcolormesh(
        phi_proj_mg, r_proj_mg, f, shading="gouraud", zorder=100, edgecolors="white", antialiased=True
    )  # shading gouraud oder nearest
    # ax.pcolormesh(phi_proj_mg, r_proj_mg, f, edgecolors='face', cmap='seismic', vmin=-1, vmax=1, shading='gouraud') # shading gouraud oder nearest
    if axis:
        plt.text(0.5 * 45 / 180 * np.pi, 1.1, r"$\varphi$", zorder=1000)  # , transform=ax.transAxes)
        plt.text(0.62, 0.51, r"$\theta$", transform=ax.transAxes, zorder=1000)
        plt.text(0.5, 0.51, r"0°", transform=ax.transAxes, zorder=1000)
        plt.text(0.72, 0.51, r"60°", transform=ax.transAxes, zorder=1000)
        plt.text(0.92, 0.51, r"90°", transform=ax.transAxes, zorder=1000)
        plt.polar([i / 180 * np.pi for i in [-1, 1]], [0.5, 0.5], "k-", lw=0.5, zorder=1000)
        plt.polar([-0.5 * np.pi, 0.5 * np.pi], [0.01, 0.01], "k-", lw=0.5, zorder=1000)
        plt.polar([0 / 180 * np.pi] * 2, [0, 1], "k-", lw=0.5, zorder=1000)
    else:
        # pass
        ax.set_xticks([])
        ax.set_yticks([])
        # plt.axis('off') # wenn nichtmal schwarzer kreis erwünscht
        # plt.title(r'$\omega = $' + f'{omega_deg:.1f}°')
    if savefig:
        plt.savefig(f"ipf_key.png", bbox_inches="tight", dpi=600)  # dpi 600
    else:
        plt.show()
    plt.close()

