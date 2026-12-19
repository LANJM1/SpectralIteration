"""One local entry point. Do not rewrite the group's original phase images."""
import argparse
import sys
import unittest

from threadpoolctl import threadpool_limits

from phase_diagram import verify_formulas
from experiments.matrix_experiments import run_matrices
from experiments.label_propagation import run_graphs
from experiments.plot_results import draw_results
from experiments.diffusion import draw_diffusion
from experiments.cora_animation import render_cora
from experiments.result_page import build_page
from experiments.experiment_io import ROOT


def main():
    cli = argparse.ArgumentParser(description='第 4 题 · 收敛统计与图标签传播')
    cli.add_argument('--redraw', action='store_true', help='沿用 results 中的实测数据，只检验、作图和生成实验页')
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        verify_formulas()
        if not args.redraw:
            print('[1/4] 随机矩阵、对角扫描与反例', flush=True)
            run_matrices()
            print('[2/4] Zachary 与 Cora 图标签传播', flush=True)
            run_graphs()
        print('[3/4] 复核数值与结果表', flush=True)
        suite = unittest.defaultTestLoader.loadTestsFromName('test_experiments')
        if not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():
            sys.exit(1)
        print('[4/4] 生成图表、动画与离线实验页', flush=True)
        draw_results()
        draw_diffusion()
        render_cora()
        build_page()
        print('已生成', ROOT / '实验结果.html')


if __name__ == '__main__':
    main()
