"""Rebuild all statistical and graph figures from CSV and recorded snapshots."""
import warnings

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, ticker
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.experiment_io import FIGURES, METHODS, TOL, read_table

INK, TICK, GUIDE = '#142d46', '#486079', '#dce4eb'
BLUE, RED, TEAL = '#1858a4', '#ce4c20', '#008274'
COLOR = dict(Jacobi=BLUE, GS=RED)


def style():
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((f for f in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
                  'PingFang SC', 'Hiragino Sans GB', 'PingFang HK', 'SimHei', 'WenQuanYi Micro Hei') if f in fonts), None)
    if not chosen:
        warnings.warn('请安装中文字体，如 Noto Sans CJK SC')
    plt.rcParams.update({
        'font.family': ['DejaVu Sans', chosen] if chosen else ['DejaVu Sans'],
        'font.size': 10.5, 'text.color': INK, 'axes.titlecolor': INK,
        'axes.labelcolor': INK, 'axes.titlelocation': 'left', 'axes.titlepad': 12,
        'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': '#becdd9', 'axes.axisbelow': True,
        'axes.unicode_minus': False, 'legend.frameon': False, 'legend.fontsize': 9,
        'grid.color': GUIDE, 'grid.linewidth': .65, 'xtick.color': TICK, 'ytick.color': TICK,
        'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'lines.linewidth': 2.1,
        'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'mathtext.fontset': 'dejavusans'
    })


def header(fig, title, note):
    fig.text(.065, .958, title, size=17, weight='bold', va='top')
    fig.text(.065, .871, note, size=10.6, va='top', color=TICK)


def pair(title, note, width=12.6, height=5.25):
    fig, axs = plt.subplots(1, 2, figsize=(width, height))
    fig.subplots_adjust(left=.076, bottom=.146, right=.971, top=.705, wspace=.26)
    header(fig, title, note)
    for ax in axs:
        ax.grid(axis='y')
        ax.yaxis.set_major_locator(ticker.MaxNLocator(6))
    return fig, axs


def save(fig, filename):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / (filename + '.png'), dpi=190)
    plt.close(fig)


def take(rows, **where):
    return [r for r in rows if all(r[k] == str(v) for k, v in where.items())]


def col(rows, field):
    return np.array([float(x[field]) if x[field] != '' else np.nan for x in rows])


def fit_plot():
    fit = [r for r in read_table('matrix_fits.csv') if int(r['valid_starts'])]
    runs = [r for r in read_table('matrix_runs.csv') if r['fit_status'] == 'ok']
    fig, (ax, bx) = pair('谱半径能否预测后期收敛速度？',
        '左图按矩阵汇总，斜率取可用初值的中位数。右图保留各次拟合，在对数轴上展示偏差。')
    groups = [('Jacobi', True, TEAL, 'o', '正规 Jacobi'),
              ('Jacobi', False, BLUE, '^', '非正规 Jacobi'),
              ('GS', False, RED, 's', '非正规 GS')]
    low = min(min(col(fit, 'log_rho')), min(col(fit, 'slope_median'))) * 1.065
    ax.plot([low, 0], [low, 0], '--', color='#62788b', lw=1.4, label='理论一致线', zorder=1)
    for y, (method, normal, color, marker, label) in enumerate(groups[::-1]):
        ms = take(fit, method=method, normal=normal)
        ax.scatter(col(ms, 'log_rho'), col(ms, 'slope_median'), s=20, color=color,
                   marker=marker, alpha=.64, lw=.25, edgecolor='white',
                   label=f'{label}  ({len(ms)})', zorder=2+y)
        raw = take(runs, method=method, normal=normal)
        errs = 100 * col(raw, 'slope_rel_error')
        jitter = np.random.default_rng(3 + y).uniform(-.20, .20, len(errs))
        bx.scatter(np.maximum(errs, 1e-8), y + jitter, s=8, color=color, alpha=.37, lw=0)
        bx.scatter(np.median(errs), y, marker='D', s=48, ec='white', lw=1, color=INK, zorder=5)
        bx.text(.018, (y + .78) / 3.22, label, transform=bx.transAxes,
                size=9.8, color=INK, weight='bold', va='bottom')
    ax.set(xlim=(low,.07), ylim=(low,.07), xlabel=r'理论斜率  log ρ(B)',
           ylabel='实测斜率', title='A   理论斜率与实测斜率')
    ax.legend(loc='upper left', fontsize=8.8)
    bx.set_xscale('log')
    bx.set(xlim=(1e-8, 160), ylim=(-.46, 2.76), yticks=[], xlabel='斜率相对误差（%）',
           title='B   不同初值下的误差分布')
    bx.set_xticks([1e-8,1e-6,1e-4,1e-2,1,100])
    bx.grid(axis='x', which='major')
    bx.axvline(5, ls='--', color='#8f4429', lw=1.25)
    bx.text(6.2, 2.46, '5% 线', color='#8f4429', size=9)
    bx.text(.018, .015, '◆  中位数', transform=bx.transAxes, size=8.6)
    save(fig, 'slope_comparison')


def error_plot():
    sample = read_table('matrix_examples.csv')
    counter = read_table('counterexample.csv')
    fig, (ax, bx) = pair('正定性与谱半径回答不同的问题',
        '两图均使用实际迭代误差，纵轴为相对初始误差的二范数。虚线标记百万分之一的容差。')
    for method in METHODS:
        normal = take(sample, matrix_id='08_normal_jacobi_12', method=method, start='uniform')
        case = take(counter, method=method)
        for a, src in [(ax, normal), (bx, case)]:
            k, e = col(src,'k'), col(src,'error')
            a.semilogy(k, e, color=COLOR[method], label=method)
            hit = np.flatnonzero(e <= TOL)
            if hit.size:
                t = hit[0]
                a.scatter(t, e[t], marker='o', s=45, facecolor=COLOR[method],
                          edgecolor='white', zorder=4)
                a.annotate(f'{t} 轮', (t,e[t]), xytext=(6,9), textcoords='offset points',
                           color=COLOR[method], size=9)
    for a in (ax, bx):
        a.set_xlabel('迭代轮次  k')
        a.set_ylabel('相对误差')
        a.axhline(TOL, color=TICK, ls='--', lw=1.2)
        a.set_xlim(left=0)
    ax.legend(loc='upper right')
    bx.legend(loc='upper left')
    ax.set_title('A   八阶对照样本，两种方法均收敛')
    bx.set_title('B   三阶正定反例，Jacobi 发散而 GS 收敛')
    save(fig, 'matrix_errors')


def transient_plot():
    obs = take(read_table('matrix_examples.csv'), matrix_id='08_transient_00', start='last')
    stats = take(read_table('matrix_runs.csv'), matrix_id='08_transient_00', start='last')
    fig, (ax, bx) = pair('谱半径小于 1 时，误差也可能先放大',
        '同一个八阶非正规样本，初始误差为末坐标单位向量。左图观察峰值，右图观察后期衰减。')
    for i, method in enumerate(METHODS):
        r = take(stats,method=method)[0]
        rows = take(obs,method=method)
        k, e = col(rows,'k'), col(rows,'error')
        p = int(r['peak_k'])
        ax.plot(k[:23], e[:23], marker=['o','s'][i], ms=3.3, color=COLOR[method],
                label=f'{method}  峰值 {e[p]:.1f} 倍')
        bx.semilogy(k,e,lw=1.65,alpha=.55,color=COLOR[method])
        lo, hi = int(r['fit_start']), int(r['fit_end'])
        xs = k[lo:hi+1]
        slope = float(r['slope'])
        ys = np.exp(np.log(e[lo:hi+1]).mean() + slope * (xs - xs.mean()))
        bx.plot(xs,ys,lw=2.8,color=COLOR[method],label=f'{method}  斜率 {slope:.3f}')
    ax.axvline(7, color=TICK, lw=1, ls='--')
    ax.set(title='A   第 7 轮出现峰值',xlim=(0,22),xlabel='迭代轮次  k',ylabel='相对误差')
    ax.set_xticks([0,4,7,10,14,18,22])
    bx.set(title='B   粗线段为实际拟合区间',xlabel='迭代轮次  k',ylabel='相对误差')
    for a in (ax,bx):
        a.legend(loc='upper right')
    save(fig, 'transient')


def scan_plot():
    rows = read_table('diagonal_scan.csv')
    td = float(rows[0]['t_dominance'])
    fig, (ax,bx) = pair('增大对角项后，迭代需要多少轮？',
        '固定十阶零对角矩阵 R，扫描 A = tI + R。阴影为严格行对角占优区，未达到容差的点不绘制轮数。')
    for m in METHODS:
        sub = take(rows,method=m)
        t = col(sub,'t')
        ax.plot(t, col(sub,'rho'), color=COLOR[m], label=m)
        bx.semilogy(t, col(sub,'k_error'), color=COLOR[m], label=m)
    for a in (ax,bx):
        a.axvspan(td,6,color='#d8f1ed',alpha=.85,zorder=0)
        a.axvline(td,ls=':',color=TEAL,lw=1.4)
        a.set(xlim=(1,6),xlabel='对角强度  t')
        a.legend(loc='upper center',ncol=2)
        a.text(td+.07,.77,f't > {td:.3f}', transform=a.get_xaxis_transform(),
               color=TEAL, fontsize=9.1)
    ax.axhline(1,color=TICK,lw=1.1,ls='--')
    ax.text(3.86,1.08,'收敛边界',color=TICK,size=9)
    ax.set(title='A   两种迭代矩阵的谱半径',ylabel=r'谱半径  ρ(B)',ylim=(0,3))
    bx.set(title='B   相对误差首次降至 10⁻⁶ 的轮次',ylabel='迭代轮数')
    count = int(take(rows,method='Jacobi',t=1.75)[0]['k_error'])
    bx.annotate(f't = 1.75\nJacobi  {count} 轮',xy=(1.75,count),xytext=(2.06,950),
                fontsize=9,color=BLUE,arrowprops=dict(arrowstyle='-',color=BLUE))
    save(fig, 'diagonal_scan')


def residual_plot():
    rows = read_table('graph_first_trace.csv')
    fig, axes = plt.subplots(2,3,figsize=(13.0,7.45))
    fig.subplots_adjust(left=.09,bottom=.104,right=.97,top=.78,hspace=.40,wspace=.23)
    fig.text(.065,.96,'标签传播的相对残差',fontsize=17,weight='bold',va='top')
    fig.text(.065,.898,'固定第一次种子划分，逐轮记录至首次达标。两行使用相同的纵轴，列间横轴范围不同。',
             fontsize=10.7,color=TICK,va='top')
    for i,graph in enumerate(('Zachary','Cora')):
        for j,alpha in enumerate((.5,.9,.99)):
            ax = axes[i,j]
            for m in METHODS:
                rs = [r for r in take(rows, graph=graph, alpha=alpha, method=m)
                      if not int(r['after_stop'])]
                k,res = col(rs,'k'),col(rs,'relative_residual')
                ax.semilogy(k,res,color=COLOR[m],label=f'{m}  {int(k[-1])} 轮')
                ax.scatter(k[-1],res[-1],c=COLOR[m],s=23,zorder=4)
            ax.axhline(TOL,ls='--',color=TICK,lw=1)
            ax.set(ylim=(2e-7,2),xlim=(0,[21,140,1440][j]))
            ax.set_yticks([1,1e-2,1e-4,1e-6])
            ax.grid(axis='y')
            if not i:
                ax.set_title(f'α = {alpha:g}', fontsize=12)
            if not j:
                ax.set_ylabel(graph + '  ·  相对残差')
            if i:
                ax.set_xlabel('迭代轮次  k')
            ax.legend(loc='upper right',fontsize=8.6)
    save(fig,'graph_residuals')


def accuracy_plot():
    rows = take(read_table('graph_summary.csv'),method='Jacobi')
    samples = take(read_table('graph_runs.csv'),method='Jacobi')
    fig,(ax,bx)=pair('传播得更远，分类就更准吗？',
        '每个点对应一次种子划分，粗线连接 10 次均值。两种求解器在所有隐藏节点上给出相同分类。')
    x = np.arange(3)
    for axis, graph, label, tone in [(ax,'Zachary','Zachary  ·  30 个隐藏节点',BLUE),
                                      (bx,'Cora','Cora  ·  2491 个隐藏节点',TEAL)]:
        stats = take(rows,graph=graph)
        for i,r in enumerate(stats):
            ys = 100*col(take(samples,graph=graph,alpha=r['alpha']),'accuracy')
            axis.scatter(i + np.linspace(-.095,.095,len(ys)),ys,s=21,c=tone,
                         alpha=.48,ec='none',zorder=2)
        means = 100*col(stats,'accuracy_mean')
        axis.plot(x,means,marker='o',ms=7,mec='white',color=tone,zorder=3)
        for i,y in enumerate(means):
            axis.text(i,y+3.0,f'{y:.2f}%',ha='center',color=tone,weight='bold',fontsize=10,
                      bbox=dict(facecolor='white',alpha=.90,pad=1,edgecolor='none'))
        baseline = float(stats[0]['majority_accuracy_mean'])*100
        axis.axhline(baseline,ls='--',lw=1.2,color=TICK)
        axis.text(-.19,baseline-5,'种子多数类基线  %.1f%%' % baseline,size=9,color=TICK)
        axis.set(title=label,xticks=x,xticklabels=['0.50','0.90','0.99'],
                 xlim=(-.24,2.24),ylim=(20,105),xlabel='传播参数  α',ylabel='隐藏节点准确率（%）')
        axis.set_yticks([20,40,60,80,100])
    save(fig,'graph_accuracy')


def draw_results():
    style()
    fit_plot()
    error_plot()
    transient_plot()
    scan_plot()
    residual_plot()
    accuracy_plot()


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        draw_results()
