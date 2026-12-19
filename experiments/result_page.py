"""Produce a portable, offline experiment summary with a replay of observed iterates."""
from base64 import b64encode
from html import escape
import json
from pathlib import Path

import numpy as np

from experiments.experiment_io import read_table, save_table, ROOT, FIGURES, RESULTS


def find(rows, **keys):
    return [r for r in rows if all(r[k] == str(v) for k,v in keys.items())]


def table(headers, body):
    head = ''.join(f'<th>{escape(s)}</th>' for s in headers)
    rows = ''.join('<tr>' + ''.join(f'<td>{escape(str(x))}</td>' for x in row)
                   + '</tr>' for row in body)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


def replay_data():
    nodes = find(read_table('graph_first_predictions.csv'), graph='Zachary',alpha=.9)
    with np.load(RESULTS/'zachary_layout.npz') as pos:
        data = dict(xy=pos['xy'].round(6).tolist(), edges=pos['edges'].tolist(),
                    seed=[int(n['seed']) for n in nodes], runs={})
    trace = find(read_table('graph_first_trace.csv'), graph='Zachary')
    with np.load(RESULTS/'graph_snapshots.npz') as f:
        for a in (50,90,99):
            for method in ('Jacobi','GS'):
                prefix = f'Zachary_{a}_{method}'
                history = find(trace,method=method,alpha=a/100)
                data['runs'][str(a)+method] = [
                    dict(k=int(k), res=float(history[k]['relative_residual']),
                         f=scores.tolist())
                    for k,scores in zip(f[prefix+'_steps'],f[prefix+'_scores'])]
    return json.dumps(data,separators=(',',':'))


def matrix_table():
    stats = read_table('matrix_summary.csv')
    output=[]
    for r in stats:
        if not int(r['matrices']):
            continue
        label = ('正规' if r['normal']=='True' else '非正规')+' '+r['method']
        output.append((label, r['matrices'],r['rho_below_one'],r['fitted'],
                       f"{float(r['mean_rel_error']):.4%}", f"{float(r['max_rel_error']):.3%}",
                       r['below_5pct']+' / '+r['fitted']))
    return table(['迭代矩阵','总数','ρ < 1','可拟合','平均相对误差','最大相对误差','低于 5%'],output)


def graph_tables():
    stats = read_table('graph_summary.csv')
    output, comparison, speed = [], [], []
    for j in find(stats,method='Jacobi'):
        gs, = find(stats,graph=j['graph'],method='GS',alpha=j['alpha'])
        acc = float(j['accuracy_mean'])
        sd = float(j['accuracy_sd'])
        mean_j,mean_g = float(j['k_res_mean']),float(gs['k_res_mean'])
        a = f"{float(j['alpha']):.2f}"
        paired = [j,gs]
        output.append([j['graph'], a, f'{mean_j:.1f}', f'{mean_g:.1f}',
                       f'{1-mean_g/mean_j:.1%}',f'{acc:.2%} ± {sd:.2%}',
                       f"{float(j['main_accuracy_mean']):.2%}"])
        key = lambda name, fmt: ' / '.join(format(float(r[name]),fmt) for r in paired)
        speed.append([j['graph'],a,f"{float(gs['rho']):.6f}",key('k_rho','.0f'),
                      key('k_err_mean','.1f'),key('time_ms_median','.2f')])
        row = {'数据集':j['graph'],'α':a,'种子数':j['n_seeds'],'隐藏节点数':j['n_test'],
               '种子划分数':j['splits'],'多数类基线准确率':j['majority_accuracy_mean']}
        for r in paired:
            for name,field in [('谱半径','rho'),('理论参考轮数','k_rho'),('残差轮数均值','k_res_mean'),
                ('残差轮数标准差','k_res_sd'),('误差轮数均值','k_err_mean'),
                ('全图准确率均值','accuracy_mean'),('全图准确率标准差','accuracy_sd'),
                ('最大分量准确率均值','main_accuracy_mean'),('迭代耗时中位数_ms','time_ms_median')]:
                row[r['method']+'_'+name] = r[field]
        comparison.append(row)
    save_table('标签传播对照表.csv',comparison)
    scores = table(['数据集','α','Jacobi 轮数','GS 轮数','轮数减幅','两法准确率 ± 标准差','最大分量'],output)
    cost = table(['数据集','α','GS 谱半径','理论参考轮数','误差达标轮数','耗时中位数 (ms)'],speed)
    return scores, cost


def cora_movie():
    """Keep the file self-contained for offline presentations."""
    video = FIGURES / 'cora_diffusion.mp4'
    gif = FIGURES / 'cora_diffusion.gif'
    if video.is_file() and video.stat().st_size and video.stat().st_mtime >= (RESULTS/'graph_snapshots.npz').stat().st_mtime:
        data = b64encode(video.read_bytes()).decode()
        return ('<video controls playsinline preload="metadata" style="width:100%;aspect-ratio:16/9" '
                'aria-label="Cora 真实引文网络第 0 至 132 轮标签传播" '
                f'src="data:video/mp4;base64,{data}"></video>')
    if gif.is_file():
        data = b64encode(gif.read_bytes()).decode()
        return f'<img src="data:image/gif;base64,{data}" alt="Cora 全图标签传播动画">'
    return '<img src="[[cora_diffusion]]" alt="Cora 标签传播分帧图">'


def build_page():
    template = (Path(__file__).with_name('result_template.html')).read_text(encoding='utf-8')
    scores,cost = graph_tables()
    runs = read_table('matrix_runs.csv')
    normals = [float(r['slope_rel_error']) for r in runs if r['normal']=='True' and r['fit_status']=='ok']
    all_graph = read_table('graph_runs.csv')
    if any(int(r['mismatches_vs_ref']) for r in all_graph):
        raise ValueError('本次预测出现不一致，请重新核对页面中的结论')
    values = dict(matrices=matrix_table(),scores=scores,cost=cost,replay=replay_data(),
                  cora_movie=cora_movie(),
                  n_normal=len(normals), below=sum(x<.05 for x in normals),
                  worst=f'{max(normals):.2%}', peak_cond=f"{max(float(r['condition_2']) for r in runs):.2e}",
                  max_error=f"{max(float(r['stop_error']) for r in all_graph):.2e}",
                  ref_res=f"{max(float(r['ref_residual']) for r in all_graph):.2e}")
    for key,val in values.items():
        template = template.replace('[['+key+']]',str(val))
    for path in FIGURES.glob('*.png'):
        if '[['+path.stem+']]' in template:
            encoded = b64encode(path.read_bytes()).decode()
            template = template.replace('[['+path.stem+']]', 'data:image/png;base64,' + encoded)
    if '[[' in template.replace(values['replay'],''):
        raise ValueError('仍有未替换的字段')
    (ROOT / '实验结果.html').write_text(template,encoding='utf-8')


if __name__=='__main__':
    build_page()
