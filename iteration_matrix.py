"""实系数稠密方阵，采用 A = D + L + U 的符号约定。"""

import numpy as np


def _square(matrix):
    if np.iscomplexobj(matrix):
        raise ValueError('请输入实矩阵')
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or not matrix.size or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('需要非空方阵')
    if not np.isfinite(matrix).all():
        raise ValueError('矩阵元素必须有限')
    return matrix


def split_matrix(matrix):
    matrix = _square(matrix)
    return np.diag(matrix.diagonal()), np.tril(matrix, -1), np.triu(matrix, 1)


def _parts(matrix):
    diagonal, lower, upper = split_matrix(matrix)
    if np.any(diagonal.diagonal() == 0):
        raise ValueError('对角元为零，无法按当前行序构造迭代矩阵')
    return diagonal, lower, upper


def jacobi_matrix(matrix):
    diagonal, lower, upper = _parts(matrix)
    return -(lower + upper) / diagonal.diagonal()[:, None]


def gs_matrix(matrix):
    diagonal, lower, upper = _parts(matrix)
    return np.linalg.solve(diagonal + lower, -upper)


def spectral_radius(matrix):
    return float(np.max(np.abs(np.linalg.eigvals(_square(matrix)))))
