"""生成可复现的实矩阵。随机函数的 seed 也可传入共享的 Generator。"""

import numpy as np

from iteration_matrix import spectral_radius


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


def dominant_matrix(size, seed=None, margin=1.0, *, radius=None):
    """默认按余量生成。指定 radius 时令 Jacobi 每行非负且行和等于目标谱半径。"""
    if radius is not None:
        _check_radius(size, radius)
        matrix = -np.abs(off_diagonal(size, seed))
        row_sums = -matrix.sum(axis=1)
        if np.any(row_sums == 0):
            raise ValueError('存在非对角元全为零的行，无法按目标谱半径构造，请更换随机种子')
        np.fill_diagonal(matrix, row_sums / radius)
        return matrix
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError('对角占优余量必须为正且有限')
    matrix = off_diagonal(size, seed)
    np.fill_diagonal(matrix, np.abs(matrix).sum(axis=1) + margin)
    return matrix


def spd_matrix(size, seed=None):
    factor = random_matrix(size, seed)
    return np.dot(factor.T, factor) + np.eye(size)


def _check_radius(size, radius):
    if size < 2 or not 0 < radius < 1:
        raise ValueError('指定收敛谱半径需要 size >= 2 且 0 < radius < 1')


def normal_jacobi_matrix(size, seed=None, radius=0.7):
    """返回系数矩阵 A，使 B_J 对称且谱半径为 radius。"""
    _check_radius(size, radius)
    weights = np.abs(off_diagonal(size, seed))
    symmetric = weights + weights.T
    scale = spectral_radius(symmetric)
    if scale == 0:
        raise ValueError('对称权重矩阵的谱半径为零，无法归一化，请更换随机种子')
    return np.eye(size) - symmetric * (radius / scale)


def transient_matrix(size, seed=None, radius=0.7):
    """上移放大链末端接二阶反馈块。建议用末坐标单位向量复现瞬态。

    size >= 3 时首坐标单位误差一步归零。随机初值的放大程度取决于方向。
    """
    _check_radius(size, radius)
    gains = np.random.default_rng(seed).uniform(1.6, 2.2, size - 1)
    matrix = np.eye(size) - np.diag(gains, 1)
    matrix[-1, -2] = -(radius**2) / gains[-1]
    return matrix


def matrix_samples(size=8, per_kind=20, seed=42):
    """依次生成 (类别, 编号, A)。二阶及以上默认五类共 100 个样本。"""
    rng = np.random.default_rng(seed)
    radii = np.linspace(0.1, 0.95, per_kind)
    for index in range(per_kind):
        yield 'general', index, random_matrix(size, rng)
    for index, radius in enumerate(radii):
        yield 'dominant', index, dominant_matrix(size, rng, radius=radius if size > 1 else None)
    for index in range(per_kind):
        yield 'spd', index, spd_matrix(size, rng)
    if size == 1:
        return
    for index, radius in enumerate(radii):
        yield 'normal_jacobi', index, normal_jacobi_matrix(size, rng, radius)
    for index in range(per_kind):
        yield 'transient', index, transient_matrix(size, rng, radius=rng.uniform(0.55, 0.85))
