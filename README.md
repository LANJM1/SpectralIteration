# SpectralIteration

谱半径与迭代收敛性：Jacobi / Gauss-Seidel 收敛性分析与图上标签传播

本分支提供实稠密矩阵的迭代矩阵构造、可复现的矩阵生成器和二维参数相图。

## 运行

首次使用时在仓库根目录运行以下命令。已有环境可跳过第一行。

```bash
conda env create -f environment.yml
conda activate SpectralIteration
python phase_diagram.py
```

程序先在 49×49 个参数点上用矩阵特征值验证两个谱半径公式及其平方关系。任一最大绝对误差超过 1e-12 时停止。通过后按解析公式绘制 601×601 网格，输出到 `figures/`。

## 构造迭代矩阵

```python
from iteration_matrix import split_matrix, jacobi_matrix, gs_matrix, spectral_radius

matrix = [[1, 2], [3, 4]]
diagonal, lower, upper = split_matrix(matrix)
for build in (jacobi_matrix, gs_matrix):
    iteration = build(matrix)
    print(iteration, spectral_radius(iteration))
```

采用 A = D + L + U，L 和 U 保留原符号。Jacobi 将 −(L+U) 的各行除以对应对角元。GS 按从上到下的顺序更新，通过求解 (D+L)B = −U 得到迭代矩阵。两种方法都要求对角元非零。谱半径取特征值模的最大值，判断任意初值收敛到唯一解的条件是 ρ(B) < 1。

## 生成实验矩阵

```python
from matrix_generator import matrix_samples, off_diagonal, shifted_matrix

samples = list(matrix_samples(size=8, per_kind=20, seed=42))
kind, index, matrix = samples[0]
remainder = off_diagonal(size=8, seed=42)
series = [shifted_matrix(remainder, shift) for shift in (1, 2, 4, 8)]
```

默认生成 60 个样本，依次为一般均匀随机矩阵、严格行对角占优矩阵、对称正定矩阵，每类 20 个。可单独调用 `random_matrix`、`dominant_matrix`、`spd_matrix`。扫描 A = tI + R 时固定同一个零对角矩阵 R，仅改变 t。区分正规与非正规时应检查迭代矩阵 B 是否满足 BᵀB = BBᵀ。

## 二维相图推导

每行除以对应的非零对角元，不改变这两种迭代的更新公式。令 p = a₁₂/a₁₁，q = a₂₁/a₂₂，`parameter_matrix(p, q)` 返回归一化矩阵。

```text
      [ 1  p ]           [  0  −p ]           [ 0  −p ]
A₀ =  [ q  1 ]     B_J = [ −q   0 ]    B_GS = [ 0  pq ]
```

两种方法都先更新第一分量，其误差为 −p 乘旧的第二分量误差。Jacobi 更新第二分量时使用旧的第一分量误差。GS 立即代入新的第一分量误差，得到 (−q)(−p) = pq，因此第二行是 [0, pq]。

Jacobi 的特征方程为 λ² − pq = 0。即使 pq < 0，两根的模仍为 √|pq|。GS 的迭代矩阵为上三角阵，特征值为 0 和 pq。因此在二维下 **ρ(B_GS) = |pq| = ρ(B_J)²**。该等式不能直接推广到任意高阶矩阵。

| Jacobi | Gauss-Seidel |
| --- | --- |
| ![Jacobi 谱半径](figures/jacobi_phase.png) | ![GS 谱半径](figures/gs_phase.png) |

黑线表示 |pq| = 1。蓝色区域满足 |pq| < 1，两种方法都收敛。红色区域满足 |pq| > 1。两图以 1 为色标中心，上限分别为 3 和 9。黄色虚线方框内部满足 |p| < 1 且 |q| < 1，完全落在收敛区内。

| 标记 | (p, q) | Jacobi 谱半径 | GS 谱半径 |
| --- | --- | ---: | ---: |
| 星形，课件反例 | (2, 0.75) | √1.5 ≈ 1.224745 | 1.5 |
| 圆点，方框外的收敛例 | (2, 0.2) | √0.4 ≈ 0.632456 | 0.4 |

圆点对应的矩阵第一行有 1 < 2，仍满足 |pq| = 0.4 < 1。这说明严格行对角占优是充分条件，并非必要条件。
