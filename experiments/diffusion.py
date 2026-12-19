"""Visualize recorded label scores on fixed topology-only layouts."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
import networkx as nx
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_limits

from experiments.graph_data import zachary, cora, seed_mask
from experiments.label_propagation import SPLITS
from experiments.experiment_io import RESULTS, FIGURES, save_table
from experiments.plot_results import INK, TICK, style, save

PALETTE = ['#007e8d','#e06429','#6347af','#bc376a','#c3980c','#3572cb','#4f9229']
GRAY = '#ccd4df'


def layout(g):
    """Only the network structure determines node coordinates, never the true label."""
    idx = np.flatnonzero(g.largest)
    W = g.W[idx][:,idx]
    G = nx.from_scipy_sparse_array(W)
    if g.name == 'Zachary':
        coords = nx.kamada_kawai_layout(G, weight=None)
    else:
        coords = nx.spring_layout(G, seed=42, iterations=38, weight=None)
    xy = np.array([coords[i] for i in range(len(idx))])
    xy -= xy.mean(axis=0)
    xy = xy @ np.linalg.svd(xy,full_matrices=False)[2].T
    xy = (xy - xy.min(axis=0)) / np.ptp(xy,axis=0) * 2 - 1
    if g.name == 'Zachary':
        # Preserve relative geometry while keeping the marker outlines separate.
        xy[:,0] *= 1.46
        for _ in range(50):
            diff = xy[:,None,:] - xy[None,:,:]
            norm = np.linalg.norm(diff,axis=2)
            np.fill_diagonal(norm,1)
            xy += .38 * (diff*np.maximum(.203/norm-1,0)[:,:,None]).sum(axis=1)
    return idx, xy, np.array(list(G.edges()))


def save_layout(g):
    idx, xy, edges = layout(g)
    np.savez_compressed(RESULTS / (g.name.lower()+'_layout.npz'), rows=idx, xy=xy, edges=edges)


def load_layout(g):
    path = RESULTS / (g.name.lower()+'_layout.npz')
    if not path.exists():
        save_layout(g)
    with np.load(path) as file:
        idx, xy, edges = file['rows'],file['xy'],file['edges']
    np.testing.assert_array_equal(idx,np.flatnonzero(g.largest))
    return idx, xy, edges


def node_colors(scores):
    totals = scores.sum(axis=1)
    pred = scores.argmax(axis=1)
    rated = totals > 0
    rgb = np.array([to_rgb(PALETTE[j]) for j in pred])
    # Vary saturation by the gap between the two largest class shares.
    ordered = np.sort(scores,axis=1)
    margin = (ordered[:,-1]-ordered[:,-2])/np.where(rated,totals,1)
    tint = .57 + .43 * margin[:,None]
    rgb = 1 - tint * (1 - rgb)
    rgb[~rated] = to_rgb(GRAY)
    return rgb, rated


def graph_panel(ax, g, coords, F, mask, scale=1):
    rows, xy, edges = coords
    small = g.name == 'Zachary'
    rgb, rated = node_colors(F[rows])
    seeds = mask[rows]
    ax.add_collection(LineCollection(xy[edges],color='#9eafc1' if small else '#99aabe',
                      linewidths=(.95 if small else .32)*scale,alpha=.65 if small else .45))
    base = (154 if small else 5)*scale**2
    ax.scatter(*xy.T,c=rgb,s=base,edgecolors='white' if small else 'none',
               lw=1*scale,zorder=3)
    ax.scatter(*xy[seeds].T,c=rgb[seeds],s=base*(1.21 if small else 2.4),
               edgecolors=INK,linewidths=(1.8 if small else .58)*scale,zorder=4)
    ax.set_aspect('equal')
    ax.margins(.07 if small else .025)
    ax.axis('off')
    return int(rated.sum()),len(rows)


def key(fig, g, y):
    handles = [Line2D([],[],marker='o',mfc=PALETTE[j],mec='none',lw=0,ms=8,
                      label=name.replace('_',' ')) for j,name in enumerate(g.classes)]
    handles.extend([Line2D([],[],marker='o',mfc=GRAY,mec='none',lw=0,ms=8,label='未到达'),
                    Line2D([],[],marker='o',mfc='white',mec=INK,mew=1.5,lw=0,ms=8,label='种子')])
    small = g.name=='Zachary'
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,y),frameon=False,
               ncol=(4 if small else 5),fontsize=10 if small else 9,
               handletextpad=.25,handlelength=1.1,columnspacing=1.6)


def snapshots(g, coords, mask, steps, tensor):
    small = g.name=='Zachary'
    title = ('Zachary 俱乐部的标签扩散' if small else 'Cora 最大连通分量的标签扩散')
    note = ('展示全部 34 个成员，4 个种子。' if small else '展示 2485 篇论文，140 个种子。全图计算包含其余 77 个分量。')
    note += '颜色表示当前得分最高的类别，深色外圈标记种子。'
    fig,axs = plt.subplots(1,3,figsize=(13.3,5.0 if small else 6.45))
    fig.subplots_adjust(left=.036,right=.964,top=.695 if small else .72,
                        bottom=.16 if small else .19,wspace=.085)
    fig.text(.045,.938,title,fontsize=17,weight='bold',va='top')
    fig.text(.045,.84 if small else .86,'Jacobi    α = 0.9    /    '+note,fontsize=10.5,va='top',color=TICK)
    for ax,k in zip(axs,[1, 2 if small else 3, steps[-1]]):
        F = tensor[np.flatnonzero(steps==k)[0]]
        count,n = graph_panel(ax,g,coords,F,mask)
        ax.set_title(f'第 {k} 轮    ·    已到达 {count} / {n}',fontsize=11.7,loc='center',pad=9)
    key(fig,g,.087)
    save(fig,g.name.lower()+'_diffusion')


def animation(g, coords, mask, steps, tensor, trace):
    images=[]
    for k,F in zip(steps,tensor):
        fig = plt.figure(figsize=(9,6.2),dpi=124)
        ax = fig.add_axes([.032,.152,.94,.672])
        reached,total = graph_panel(ax,g,coords,F,mask,scale=1.65)
        fig.text(.055,.944,'Zachary 俱乐部的标签扩散',fontsize=17,weight='bold',va='top')
        fig.text(.055,.865,'Jacobi    /    α = 0.9    /    4 个种子',color=TICK,fontsize=11,va='top')
        fig.text(.944,.944,f'第 {k} 轮',ha='right',fontsize=17,weight='bold',va='top')
        fig.text(.944,.865,f'已到达 {reached}/{total}    ·    相对残差 {trace[k]:.2e}',
                 ha='right',color=TICK,fontsize=10,va='top')
        key(fig,g,.102)
        fig.text(.5,.037,'节点颜色取自本轮分数，后期动画按稀疏轮次采样。',ha='center',color=TICK,size=9.6)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy()))
        plt.close(fig)
    images[0].save(FIGURES/'zachary_diffusion.gif',save_all=True,append_images=images[1:],
                   duration=[950,1200,1200]+[580]*(len(images)-4)+[2100],loop=0,disposal=2)


def draw_diffusion():
    from experiments.experiment_io import read_table
    style()
    FIGURES.mkdir(exist_ok=True)
    trace = {int(r['k']):float(r['relative_residual']) for r in read_table('graph_first_trace.csv')
             if r['graph']=='Zachary' and r['method']=='Jacobi' and float(r['alpha'])==.9}
    coverage=[]
    with np.load(RESULTS/'graph_snapshots.npz') as d:
        for g in (zachary(),cora()):
            coords=load_layout(g)
            mask=seed_mask(g,SPLITS[0])
            for a in (50,90,99):
                for m in ('Jacobi','GS'):
                    p=f'{g.name}_{a}_{m}'
                    steps,tensor=d[p+'_steps'],d[p+'_scores']
                    for k,F in zip(steps,tensor):
                        reached=F.max(axis=1)>0
                        coverage.append(dict(graph=g.name,split=SPLITS[0],alpha=a/100,
                            method=m,k=k,scored=int(reached.sum()),
                            scored_main=int(reached[g.largest].sum()),
                            n=len(mask),n_main=int(g.largest.sum())))
                    if m=='Jacobi' and a==90:
                        snapshots(g,coords,mask,steps,tensor)
                        if g.name=='Zachary':
                            animation(g,coords,mask,steps,tensor,trace)
    save_table('graph_coverage.csv',coverage)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        draw_diffusion()
