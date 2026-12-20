"""Replay Cora Jacobi updates, verify them against the recorded experiment, and export."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from experiments.diffusion import PALETTE, GRAY, load_layout, node_colors
from experiments.experiment_io import FIGURES, RESULTS, TOL, read_table
from experiments.graph_data import cora, make_rhs
from experiments.label_propagation import Propagator, SPLITS, maxnorm
from experiments.plot_results import INK, TICK, TEAL, BLUE, style

FPS = 20
WIDTH, HEIGHT = 1600, 900
TOPICS = dict(Case_Based='基于案例的推理', Genetic_Algorithms='遗传算法',
              Neural_Networks='神经网络', Probabilistic_Methods='概率方法',
              Reinforcement_Learning='强化学习', Rule_Learning='规则学习', Theory='理论')


def replay(g):
    """Recompute between saved snapshots. Never interpolate model scores."""
    def selected(row):
        return (row['graph'] == 'Cora' and int(row['split']) == SPLITS[0]
                and float(row['alpha']) == .9)

    nodes = [r for r in read_table('graph_first_predictions.csv') if selected(r)]
    np.testing.assert_array_equal([int(r['node_id']) for r in nodes], g.ids)
    mask = np.array([int(r['seed']) for r in nodes], dtype=bool)
    Y = make_rhs(g.labels, mask, len(g.classes))
    history = [r for r in read_table('graph_first_trace.csv')
               if selected(r) and r['method'] == 'Jacobi' and not int(r['after_stop'])]
    np.testing.assert_array_equal([int(r['k']) for r in history], np.arange(len(history)))
    residuals = np.array([float(r['relative_residual']) for r in history])
    system = Propagator(g.S, .9)
    scores = np.empty((len(history), *Y.shape))
    scores[0] = 0
    for k in range(1, len(history)):
        scores[k] = system.step('Jacobi', scores[k-1], Y)
    measured = [maxnorm(system.A @ F - Y) / maxnorm(Y) for F in scores]
    np.testing.assert_allclose(measured, residuals, atol=2e-13, rtol=0)
    with np.load(RESULTS/'graph_snapshots.npz') as saved:
        steps = saved['Cora_90_Jacobi_steps']
        np.testing.assert_allclose(scores[steps], saved['Cora_90_Jacobi_scores'], atol=2e-13, rtol=0)
    np.testing.assert_array_equal(g.classes[scores[-1].argmax(axis=1)], [r['Jacobi'] for r in nodes])
    if not (residuals[-1] <= TOL < residuals[:-1].min()):
        raise ValueError('最后一帧必须是首次满足残差阈值的时刻')
    return mask, scores, residuals


def separate(points, gap=7.6):
    """Nudge overlapping dots apart once, independently of the labels and frames."""
    xy = points.copy()
    for _ in range(180):
        p, q = cKDTree(xy).query_pairs(gap, output_type='ndarray').T
        if not len(p):
            break
        d = xy[p] - xy[q]
        dist = np.maximum(np.linalg.norm(d, axis=1), 1e-8)
        move = .28 * d * (gap / dist - 1)[:, None]
        if np.max(np.abs(move)) < .01:
            break
        np.add.at(xy, p, move)
        np.add.at(xy, q, -move)
    return xy


def coordinates(g):
    # Spread out the dense centre while retaining the orientation of the static plot.
    idx, pos, _ = load_layout(g)
    points = np.zeros((len(g.ids), 2))
    pos = np.tanh((pos - np.median(pos, axis=0)) * 1.25)
    pos = (pos - pos.min(axis=0)) / np.ptp(pos, axis=0) - .5
    points[idx] = separate(pos * [760, -647] + [429, 489])
    # Disconnected papers have no coordinates in the original largest-component plot.
    # Pack them in their own column, with no invented links to the large component.
    groups = [np.flatnonzero(g.component == c) for c in np.unique(g.component[~g.largest])]
    groups.sort(key=len, reverse=True)
    if len(groups) != 77 or sum(len(r) == 2 for r in groups) != 57:
        raise ValueError('Cora 的连通分量布局和数据不匹配')
    for i, ids in enumerate(groups):
        if len(ids) == 2:
            row, col = divmod(i-20, 4)
            points[ids] = [[872+40*col, 486+23*row], [888+40*col, 486+23*row]]
            continue
        H = nx.from_scipy_sparse_array(g.W[ids][:,ids])
        p = np.array(list(nx.kamada_kawai_layout(H, weight=None).values()))
        if i == 0:
            centre, radius = (940,213), (61,43)
        elif i <= 4:
            row,col = divmod(i-1,2)
            centre, radius = (901+78*col,288+51*row), (29,18)
        else:
            row,col = divmod(i-5,5)
            centre, radius = (876+32*col,383+33*row), (10,10)
        p = (p-p.min(0))/np.maximum(np.ptp(p,axis=0),1e-8) * 2 - 1
        points[ids] = separate(p*radius + centre, gap=9)
    return points


def durations(n, covered):
    """20 fps time base. Linger on the early steps and on first full coverage."""
    ticks = np.ones(n, dtype=int)
    ticks[:10] = [19, 30, 20, 20, 18, 15, 14, 13, 13, 12]
    ticks[10:18] = 6
    ticks[18:31] = 3
    ticks[31:47] = 2
    ticks[covered] = 32
    ticks[-1] = 58
    return ticks


def scene(g, mask, scores, residuals):
    style()
    fig = plt.figure(figsize=(16,9), dpi=100, facecolor='white')
    ax = fig.add_axes([0,0,1,1], xlim=(0,WIDTH), ylim=(HEIGHT,0))
    ax.axis('off')
    def txt(x,y,s,size=14,color=INK,bold=False,align='left'):
        return ax.text(x,y,s,fontsize=size,color=color,va='center',ha=align,
                       weight='bold' if bold else 'normal',zorder=10)
    def line(x,y,x2,y2,c='#dce4eb',width=1.1,**kw):
        return ax.plot([x,x2],[y,y2],color=c,lw=width,**kw)[0]

    # Left: all original nodes and all undirected citation edges.
    txt(44,48,'Cora 引文网络的标签传播',26,bold=True)
    txt(550,52,f'Jacobi    /    α = 0.90    /    {mask.sum()} 篇种子论文',15,TICK)
    line(44,96,1556,96)
    line(837,122,837,824)
    line(1044,122,1044,824)
    txt(44,131,'最大连通分量',15,bold=True)
    txt(204,132,f'{g.largest.sum():,} 篇',14,TICK)
    txt(940,131,'其余 77 个分量',13.5,bold=True,align='center')
    ax.scatter([564,686],[131,131],s=[70,68],c=['white',GRAY],
               edgecolors=[INK,GRAY],linewidths=[1.7,0])
    txt(582,131,'种子',13,TICK)
    txt(703,131,'尚未获得分数',13,TICK)
    xy = coordinates(g)
    edges = np.array(sparse.triu(g.W,k=1).nonzero()).T
    in_main = g.largest[edges[:,0]]
    for select, color, lw in ((in_main,'#dce4eb',.54),(~in_main,'#acbecd',1.05)):
        ax.add_collection(LineCollection(xy[edges[select]],colors=color,linewidths=lw))
    dots = ax.scatter(*xy.T,s=19,edgecolors='none',zorder=3)
    seeds = ax.scatter(*xy[mask].T,s=34,edgecolors=INK,linewidths=1.05,zorder=4)

    # Right: class counts and the running convergence trace use the whole graph.
    last = len(scores)-1
    clock = txt(1556,48,'',24,TEAL,True,'right')
    txt(1080,136,'已获得分数的论文',15,bold=True)
    coverage = txt(1556,136,'',18,TEAL,True,'right')
    line(1080,173,1556,173,'#e4efed',6,solid_capstyle='butt')
    fill = line(1080,173,1080,173,TEAL,6,solid_capstyle='butt')
    txt(1080,222,'当前得分最高的类别',14,bold=True)
    txt(1556,222,'论文数',13,TICK,align='right')
    bars, numbers = [], []
    for j, topic in enumerate(g.classes):
        y=265+39*j
        ax.scatter([1088],[y],c=PALETTE[j],s=79)
        txt(1106,y,TOPICS[topic],13.3)
        line(1255,y,1480,y,'#f1f4f6',8,solid_capstyle='butt')
        bars.append(line(1255,y,1255,y,PALETTE[j],8,solid_capstyle='butt'))
        numbers.append(txt(1556,y,'',14,INK,True,'right'))
    line(1080,530,1556,530)
    txt(1080,567,'全图相对残差',15,bold=True)
    info = txt(1556,567,'',16,BLUE,True,'right')
    x = np.linspace(1150,1537,last+1)
    y = 616 - 29*np.log10(residuals)
    for power, label in [(0,'1'),(2,'10⁻²'),(4,'10⁻⁴'),(6,'10⁻⁶')]:
        h = 616 + 29*power
        txt(1134,h,label,12.5,TICK,align='right')
        line(x[0],h,x[-1],h,('#cc582e' if power==6 else '#dce4eb'),1.25,
             ls='--' if power==6 else '-')
    for k in np.linspace(0,last,5,dtype=int):
        txt(x[k],816,str(k),11.5,TICK,align='center')
    txt(1160,770,'停止阈值',11.8,'#b34c26')
    curve, = ax.plot([],[],color=BLUE,lw=2.8,zorder=5)
    cursor, = ax.plot([],[],marker='o',color=BLUE,markeredgecolor='white',ms=9,zorder=6)
    line(44,843,1556,843)
    note = txt(44,869,'',14,TEAL,True)
    txt(1556,869,'按实际轮次播放，后期加速',12.5,TICK,align='right')

    reached = (scores.max(axis=2) > 0).sum(axis=1)
    covered = int(np.flatnonzero(reached == len(g.ids))[0])
    counts = np.array([np.bincount(F[F.max(axis=1)>0].argmax(axis=1),minlength=7) for F in scores])
    np.testing.assert_array_equal(counts.sum(axis=1), reached)
    bar_scale = 225 / (100*np.ceil(counts.max()/100))

    def render(k):
        colors, _ = node_colors(scores[k])
        dots.set_facecolors(colors)
        seeds.set_facecolors(colors[mask])
        clock.set_text(f'第 {k} 轮  /  共 {last} 轮')
        coverage.set_text(f'{reached[k]:,} / {len(g.ids):,}')
        fill.set_xdata([1080,1080+476*reached[k]/len(g.ids)])
        for j,n in enumerate(counts[k]):
            bars[j].set_xdata([1255,1255+n*bar_scale])
            numbers[j].set_text(str(n))
        curve.set_data(x[:k+1],y[:k+1])
        cursor.set_data([x[k]],[y[k]])
        info.set_text(f'{residuals[k]:.3e}')
        if k == 0:
            caption = '初始分数为零，深色圆环标出已知类别的论文。'
        elif k == 1:
            caption = '种子论文写入已知类别，下一轮开始向相邻论文传播。'
        elif k < covered:
            caption = f'本轮新增 {reached[k]-reached[k-1]:,} 篇获得分数的论文，还有 {len(g.ids)-reached[k]:,} 篇尚未获得分数。'
        elif k < last:
            caption = f'第 {covered} 轮已覆盖全部论文，分数仍在更新，残差继续下降。'
        else:
            caption = f'第 {last} 轮相对残差首次低于 10⁻⁶，迭代停止。'
        note.set_text(caption)
        fig.canvas.draw()
        return Image.fromarray(np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3]))

    return fig, render, durations(len(scores), covered)


def render_cora():
    """GIF is always available. An optional FFmpeg wheel adds a presentation MP4."""
    FIGURES.mkdir(exist_ok=True)
    g = cora()
    mask, scores, residuals = replay(g)
    fig, render, ticks = scene(g, mask, scores, residuals)
    print(f'Cora: {len(g.ids)} nodes, {len(scores)} verified states, {ticks.sum()/FPS:.2f} s', flush=True)
    video = None
    try:
        import imageio_ffmpeg
    except ImportError:
        print('如需同时导出 MP4，可安装 imageio-ffmpeg。')
    else:
        video = imageio_ffmpeg.write_frames(
            str(FIGURES/'cora_diffusion.mp4'), (WIDTH,HEIGHT), fps=FPS,
            codec='libx264', pix_fmt_out='yuv420p', macro_block_size=1,
            quality=None, ffmpeg_log_level='error',
            output_params=['-crf','15','-preset','veryfast','-movflags','+faststart','-threads','3'])
        video.send(None)

    # One palette across frames prevents flicker in the class legend and graph.
    # Reserve one palette entry to encode unchanged pixels transparently.
    palette = render(3).quantize(colors=255,method=Image.Quantize.MEDIANCUT)
    frames=[]
    try:
        for k,hold in enumerate(ticks):
            im = render(k)
            frames.append(im.quantize(palette=palette,dither=Image.Dither.NONE))
            if video is not None:
                buf = im.tobytes()
                for _ in range(hold):
                    video.send(buf)
    finally:
        if video is not None:
            video.close()
        plt.close(fig)
    frames[0].save(FIGURES/'cora_diffusion.gif', save_all=True, append_images=frames[1:],
                   duration=(ticks*1000//FPS).tolist(), loop=0, disposal=1, optimize=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        render_cora()
