# 谱半径与迭代收敛性

高级工程数学 · [项目第 4 题](https://engineering-math-2026-fulltime.pages.dev/report-guides/project-ideas/#4-jacobi-gauss-seidel) · Jacobi 与 Gauss–Seidel（GS）迭代及图标签传播

**[阅读课程报告（PDF）](docs/课程报告.pdf)**　·　[实验方法与数据索引](实验方法.md)　·　[矩阵构造与公式推导](docs/矩阵推导.md)　·　[标签传播对照表](results/标签传播对照表.csv)

下载并解压仓库后，双击根目录的 [实验结果.html](实验结果.html) 即可离线查看曲线、表格和传播过程，无需安装 Python。也可单独查看 [Zachary 动画](figures/zachary_diffusion.gif) 或 [Cora 全图视频](figures/cora_diffusion.mp4)。

## 谱半径能告诉我们什么？

- **能否收敛。** 误差满足 $e_{k+1}=Be_k$。对任意初值收敛到唯一解的充要条件是 $\rho(B)<1$。二维时 $\rho(B_{GS})=\rho(B_J)^2$。在[三阶正定反例](results/counterexample.csv)中，Jacobi 的谱半径为 1.6，GS 约为 0.716，两者收敛性不同。
- **后期有多快。** 对 [400 个矩阵](results/matrix_summary.csv)分别测试三个初始方向。80 个正规 Jacobi 样本的尾段斜率相对误差均小于 0.4%。[非正规样本](figures/transient.png)即使最终收敛，误差也可能先放大。
- **迭代轮数和预测精度有什么关系。** Cora 上取 α = 0.9，Jacobi 和 GS 的相对残差分别在第 132、67 轮达到阈值，两者在 10 次划分中的平均准确率均为 72.88%。提高到 α = 0.99 后，两者都需要更多轮，平均准确率降至 67.00%。

![固定非对角部分后，谱半径和迭代轮数随对角元变化](figures/diagonal_scan.png)

## 验证与复现

在项目根目录执行。只想核对随附文件时，使用标准库即可。

```bash
python verify_results.py
```

重新计算请使用 Python 3.11 或 3.12 的独立环境。首次运行需要联网下载两份 Cora 文本，校验后缓存在 `data/cora/`。中文图表需要系统安装苹方、微软雅黑或思源黑体等字体。

```bash
python -m pip install -r requirements.txt
python test_experiments.py
python run_experiments.py
```

[完整入口](run_experiments.py)先验证二维公式，再重算矩阵与图实验，执行数值测试并导出图表、动画和离线页。**重跑会覆盖随附结果**，建议在副本中运行。运行时间、浮点末位和渲染结果可能因平台而异，重跑后用数值测试验证，文件校验仅用于原始归档。

| 单独运行 | 作用 |
| --- | --- |
| `python phase_diagram.py` | 校验解析公式，重画两张二维相图 |
| `python -m experiments.matrix_experiments` | 重算矩阵统计、对角扫描和反例 |
| `python -m experiments.label_propagation` | 重算两张图的稀疏迭代和预测 |
| `python run_experiments.py --redraw` | 使用已有结果，执行检查并刷新图表和离线页 |

也可用 `conda env create -f environment.yml` 和 `conda activate SpectralIteration` 建立数值实验环境。生成 MP4 另需安装 `imageio-ffmpeg`，已包含在 [pip 依赖清单](requirements.txt) 中。报告的[可编辑源文件](docs/课程报告.html)引用仓库内的图片，修改后可用浏览器按 A4、100% 比例另存为 PDF，关闭页眉页脚并开启背景图形。
