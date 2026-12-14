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

默认生成 100 个系数矩阵 A，每类 20 个，返回格式仍为 `(类别, 编号, A)`。旧版 `dominant` 样本已更换，历史统计需要重算。扫描 A = tI + R 时固定同一个零对角矩阵 R，仅改变 t。

| 类别 | 生成方式及用途 |
| --- | --- |
| `general` | 一般均匀随机矩阵，保留发散案例 |
| `dominant` | 严格行对角占优。使非负 B_J 的行和均为 r，故全 1 向量对应特征值 r，且无穷范数为 r，谱半径恰为 r |
| `spd` | 对称正定 A，GS 收敛，Jacobi 需单独判断 |
| `normal_jacobi` | A = I − rS/ρ(S)，S 为对称零对角非负矩阵，故 B_J 对称正规，ρ(B_J) = r |
| `transient` | 上超对角线逐级放大误差，末尾两维形成反馈，ρ(B_J) = r，ρ(B_GS) = r²，r 在 0.55 至 0.85 之间随机取值 |

`dominant` 和 `normal_jacobi` 的 r 均匀覆盖 0.10 至 0.95。单独调用 `dominant_matrix(size, seed, margin)` 仍按原余量生成。只有一阶时迭代矩阵恒为零，仅保留前三类。

**正规性按实际迭代矩阵 B 判断**，检查 BᵀB = BBᵀ。标准 GS 的第一列为零，正规性要求每一行与对应列的欧氏范数相等，因此第一行也必须为零。由 (D+L)B = −U 可知 U 第一行也为零，去掉首行首列后重复推理，最终 B 只能是零矩阵。此时 log ρ 无定义，正规样本的有限斜率拟合只对 Jacobi 报告。GS 按非正规样本单列。

**复现误差变化**时，可直接迭代 `error = iteration @ error`，其中 `iteration` 为 `jacobi_matrix(matrix)` 或 `gs_matrix(matrix)`。默认八阶样本的检查条件如下。

- `normal_jacobi` 用 `np.ones(8)` 作为初始误差，拟合第 20 至 40 轮的 log 欧氏范数。若用实际解相减计算误差，需排除已达到舍入误差水平的轮次。
- `transient` 推荐用末坐标单位向量作初始误差。默认八阶样本中两种方法均在第 7 轮达到峰值，随后趋近于零。若用实际求解器，按 `x0 = x_star + error` 设置初值。

### 初始方向如何影响瞬态

三阶及以上时，首坐标单位误差在两种方法中都会一步归零。末坐标单位误差则沿超对角线逐级放大。随机初值也可能出现明显峰值，但末分量非零并不保证误差超过初始值。例如默认八阶样本中，若首分量为 1、末分量为 1e-8、其余分量为零，第一步之后只剩下末坐标激发的微小误差。

以下代码可接在上面的示例之后运行。以第 0 轮为基准，峰值倍数大于 1 表示出现瞬态放大。

```python
import numpy as np
from iteration_matrix import jacobi_matrix, gs_matrix

matrix = next(mat for label, _, mat in samples if label == 'transient')
size = len(matrix)
first, last = np.eye(size)[[0, -1]]
random_error = np.random.default_rng(42).normal(size=size)
for build in (jacobi_matrix, gs_matrix):
    iteration = build(matrix)
    for initial in (first, last, random_error, first + 1e-8 * last):
        error = initial / np.linalg.norm(initial)
        norms = [np.linalg.norm(error)]
        for step in range(100):
            error = iteration @ error
            norms.append(np.linalg.norm(error))
        print(build.__name__, '峰值轮次', np.argmax(norms), '放大倍数', max(norms) / norms[0])
```

若对称权重矩阵谱半径为零，或指定 `radius` 的占优矩阵出现非对角元全零的行，生成器会抛出 `ValueError`。此时可更换随机种子重新生成。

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
