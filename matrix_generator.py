"""生成可复现的实矩阵。随机函数的 seed 也可传入共享的 Generator。"""

import numpy as np


def parameter_matrix(p, q):
    return np.array([[1, p], [q, 1]], dtype=float)


def random_matrix(size, seed=None):
    if size < 1:
        raise ValueError('矩阵阶数必须为正')
    return np.random.default_rng(seed).uniform(-1, 1, (size, size))


def off_diagonal(size, seed=None):
    matrix = random_matrix(size, seed)
    np.fill_diagonal(matrix, 0)
    return matrix


def shifted_matrix(remainder, shift):
    """固定 R，只改变 t，返回 A = tI + R。"""
    remainder = np.asarray(remainder, dtype=float)
    if remainder.ndim != 2 or remainder.shape[0] != remainder.shape[1]:
        raise ValueError('R 必须是方阵')
    return remainder + shift * np.eye(len(remainder))


def dominant_matrix(size, seed=None, margin=1.0):
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError('对角占优余量必须为正且有限')
    matrix = off_diagonal(size, seed)
    np.fill_diagonal(matrix, np.abs(matrix).sum(axis=1) + margin)
    return matrix


def spd_matrix(size, seed=None):
    factor = random_matrix(size, seed)
    return factor.T @ factor + np.eye(size)


def matrix_samples(size=8, per_kind=20, seed=42):
    """依次生成 (类别, 编号, A)，默认共 60 个样本。"""
    rng = np.random.default_rng(seed)
    for kind, generate in [('general', random_matrix), ('dominant', dominant_matrix),
                           ('spd', spd_matrix)]:
        for index in range(per_kind):
            yield kind, index, generate(size, rng)
