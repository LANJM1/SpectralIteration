"""生成二维 Jacobi 和 Gauss-Seidel 谱半径相图。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

from iteration_matrix import gs_matrix, jacobi_matrix, spectral_radius
from matrix_generator import parameter_matrix


def verify_formulas():
    errors = np.zeros(3)
    samples = np.linspace(-3, 3, 49)
    for horizontal in samples:
        for vertical in samples:
            matrix = parameter_matrix(horizontal, vertical)
            jacobi = spectral_radius(jacobi_matrix(matrix))
            seidel = spectral_radius(gs_matrix(matrix))
            product = abs(horizontal * vertical)
            errors = np.maximum(errors, np.abs([jacobi - np.sqrt(product),
                                               seidel - product, seidel - jacobi**2]))
    print(f'{samples.size**2} points | max absolute errors (J, GS, GS - J²): {errors}')
    np.testing.assert_allclose(errors, 0, atol=1e-12)


def draw_phase(axis, radii, title, filename):
    figure, plot = plt.subplots(figsize=(7.2, 7.2), layout='constrained')
    image = plot.pcolormesh(axis, axis, radii, shading='nearest', cmap='RdBu_r',
                            norm=TwoSlopeNorm(vmin=0, vcenter=1, vmax=radii.max()))
    plot.contour(axis, axis, radii, levels=[1], colors='#202833', linewidths=1.6)
    plot.plot([], [], color='#202833', label=r'$|pq|=1$')
    plot.add_patch(Rectangle((-1, -1), 2, 2, fill=False, linestyle='--',
                             edgecolor='#ffcf44', linewidth=2.1, label='Strict row dominance'))
    plot.scatter(2, .75, marker='*', s=210, c='#ffcf44', edgecolors='black',
                 zorder=4, label='Lecture (2, 0.75)')
    plot.scatter(2, .2, marker='o', s=78, c='#50ebbd', edgecolors='black',
                 zorder=4, label='Convergent (2, 0.2)')
    plot.set(xlim=(-3, 3), ylim=(-3, 3), aspect='equal',
             xlabel=r'$p=a_{12}/a_{11}$', ylabel=r'$q=a_{21}/a_{22}$')
    plot.set_title(title, loc='left', fontsize=16, pad=12)
    plot.legend(loc='upper center', bbox_to_anchor=(.5, -.11), ncol=2, frameon=False)
    figure.colorbar(image, ax=plot, shrink=.83, label='Spectral radius',
                    ticks=[0, .25, .5, .75, 1, *range(2, int(radii.max()) + 1)])
    figure.savefig(filename, dpi=220)
    plt.close(figure)


def main():
    verify_formulas()
    output = Path(__file__).resolve().parent / 'figures'
    output.mkdir(exist_ok=True)
    axis = np.linspace(-3, 3, 601)
    product = np.abs(np.outer(axis, axis))
    draw_phase(axis, np.sqrt(product), r'Jacobi     $\rho(B_J)=\sqrt{|pq|}$',
               output / 'jacobi_phase.png')
    draw_phase(axis, product, r'Gauss-Seidel     $\rho(B_{GS})=|pq|$',
               output / 'gs_phase.png')


if __name__ == '__main__':
    main()
