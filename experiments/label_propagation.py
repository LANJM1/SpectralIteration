"""Sparse label propagation on the complete graphs. No clamping of seed rows."""
from time import perf_counter_ns
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigs, splu
from threadpoolctl import threadpool_limits

from experiments.graph_data import cora, zachary, seed_mask, make_rhs
from experiments.experiment_io import METHODS, RESULTS, TOL, save_table

ALPHAS = (0.5, 0.9, 0.99)
SPLITS = tuple(range(20261216, 20261226))
FRAMES = (0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 80, 100, 200, 400, 800)
MAX_ITER = 5000


def maxnorm(x):
    """The infinity norm of the vector of all node-class entries."""
    return float(np.abs(x).max())


class Propagator:
    def __init__(self, S, alpha):
        if not 0 < alpha < 1 or S.diagonal().any() or (S.data < 0).any():
            raise ValueError('要求 0 < α < 1，S 非负且对角为零')
        self.alpha = alpha
        self.P = alpha * sparse.csr_matrix(S)
        self.n = S.shape[0]
        np.testing.assert_allclose(S.sum(axis=1).A1, 1, rtol=0, atol=1e-14)
        I = sparse.eye(self.n, format='csr')
        self.A = I - self.P
        self.margin = float((self.A.diagonal() - self.P.sum(axis=1).A1).min())
        if self.margin <= 0:
            raise ValueError('未满足严格行对角占优')
        # Gauss-Seidel: (I - α S_L) F_new = α S_U F_old + Y.
        # Only the unit lower triangle is factored here, never a dense inverse.
        self.upper = sparse.triu(self.P, k=1, format='csr')
        lower = (I - sparse.tril(self.P, k=-1, format='csr')).tocsc()
        self.forward = splu(lower, permc_spec='NATURAL', diag_pivot_thresh=0.0,
                            options={'Equil': False}).solve

    def step(self, method, F, Y):
        if method == 'Jacobi':
            return self.P @ F + Y
        if method == 'GS':
            return self.forward(self.upper @ F + Y)
        raise ValueError(method)

    def gs_radius(self):
        """Perron root via a matrix-free application of the GS iteration matrix."""
        def matvec(x):
            return self.forward(self.upper @ x)

        B = LinearOperator((self.n, self.n), matvec=matvec, dtype=np.float64)
        z, v = eigs(B, k=1, which='LR', v0=np.ones(self.n),
                    ncv=min(self.n, 60), tol=1e-11, maxiter=3000)
        r = float(z[0].real)
        # Evaluate the eigenpair residual without passing complex RHS to a real LU.
        defect = float(np.linalg.norm(matvec(v[:, 0].real) - r * v[:, 0].real))
        if abs(z[0].imag) > 1e-8 or defect > 1e-8 or not 0 < r < 1:
            raise ArithmeticError(f'GS 谱半径校验失败 {z} {defect}')
        return r, defect


def iterate(system, method, Y, reference, keep_frames=False, tol=TOL):
    """Stop for prediction at the first passing residual. Observe error independently."""
    F = np.zeros_like(Y)
    norm_y, norm_ref = maxnorm(Y), maxnorm(reference)
    if min(norm_y, norm_ref) <= 0:
        raise ValueError('种子与参考解必须非零')
    history = [(0, 1.0, 1.0)]
    frames = {0: F.copy()} if keep_frames else {}
    k_res = k_err = None
    elapsed = 0
    for k in range(1, MAX_ITER + 1):
        start = perf_counter_ns()
        F = system.step(method, F, Y)
        res = maxnorm(system.A @ F - Y) / norm_y
        elapsed += perf_counter_ns() - start
        err = maxnorm(F - reference) / norm_ref
        history.append((k, res, err))
        if keep_frames and k in FRAMES and k_res is None:
            frames[k] = F.copy()
        if k_err is None and err <= tol:
            k_err = k
        if k_res is None and res <= tol:
            k_res = k
            prediction_F = F.copy()
            time_ms = elapsed / 1e6
            if keep_frames:
                frames[k] = F.copy()
        if k_res is not None and k_err is not None:
            return prediction_F, k_res, k_err, time_ms, history, frames
    raise RuntimeError(f'{method} 在 {MAX_ITER} 步未同时观测到两项阈值')


def summarize(records):
    result = []
    for graph in ('Zachary', 'Cora'):
        for alpha in ALPHAS:
            for method in METHODS:
                group = [r for r in records if (r['graph'], r['alpha'], r['method'])
                         == (graph, alpha, method)]
                row = {k: group[0][k] for k in ('graph', 'alpha', 'method', 'rho',
                       'k_rho', 'n_seeds', 'n_test', 'n_main_test')}
                row['splits'] = len(group)
                for key in ('k_res', 'k_err', 'accuracy', 'main_accuracy', 'ref_accuracy',
                            'majority_accuracy', 'time_ms'):
                    values = [r[key] for r in group]
                    row[key + '_mean'] = np.mean(values)
                    row[key + '_sd'] = np.std(values, ddof=1)
                row['time_ms_median'] = np.median([r['time_ms'] for r in group])
                row['max_residual'] = max(r['stop_residual'] for r in group)
                row['max_stop_error'] = max(r['stop_error'] for r in group)
                row['mismatches_vs_ref'] = sum(r['mismatches_vs_ref'] for r in group)
                result.append(row)
    return result


def run_graphs():
    RESULTS.mkdir(exist_ok=True)
    records, diagnostics, seeds, predictions, traces, first_trace = [], [], [], [], [], []
    frames = {}
    for g in (zachary(), cora()):
        masks = {s: seed_mask(g, s) for s in SPLITS}
        for seed, mask in masks.items():
            for i in np.flatnonzero(mask):
                seeds.append(dict(graph=g.name, split=seed, row=i, node_id=g.ids[i],
                                  label=g.classes[g.labels[i]], component=g.component[i]))
        for alpha in ALPHAS:
            system = Propagator(g.S, alpha)
            radius, defect = system.gs_radius()
            diagnostics.append(dict(graph=g.name, alpha=alpha, nodes=len(g.ids),
                edges=g.W.nnz // 2, classes=len(g.classes), components=len(np.unique(g.component)),
                largest=int(g.largest.sum()), max_diagonal=maxnorm(g.S.diagonal()),
                row_sum_defect=maxnorm(g.S.sum(axis=1).A1 - 1), min_margin=system.margin,
                rho_j=alpha, rho_gs=radius, gs_eigen_residual=defect))
            # Independent reference for diagnostics only. It is never used by step().
            reference_solve = splu(system.A.tocsc()).solve
            print(f'{g.name}   alpha={alpha}   rho_GS={radius:.9f}', flush=True)
            for split, mask in masks.items():
                Y = make_rhs(g.labels, mask, len(g.classes))
                test = ~mask
                main = test & g.largest
                majority = np.bincount(g.labels[mask]).argmax()
                ref = reference_solve(Y)
                ref_res = maxnorm(system.A @ ref - Y)
                if ref_res > 1e-10 or (ref.max(axis=1) <= 0).any():
                    raise ArithmeticError('参考解未通过残差或覆盖检查')
                ref_pred = ref.argmax(axis=1)
                pair = {}
                for method in METHODS:
                    rho = alpha if method == 'Jacobi' else radius
                    k_rho = math.ceil(math.log(TOL) / math.log(rho))
                    result = iterate(system, method, Y, ref, keep_frames=split == SPLITS[0])
                    F, kr, ke, ms, history, snapshot = result
                    pred = F.argmax(axis=1)
                    if method == 'Jacobi' and (ke > k_rho or kr > k_rho):
                        raise ArithmeticError('Jacobi 最大元素范数界不成立')
                    pair[method] = pred
                    common = dict(graph=g.name, split=split, alpha=alpha, method=method)
                    scores = np.sort(ref[test], axis=1)
                    gap = scores[:, -1] - scores[:, -2]
                    rec = dict(**common, n_seeds=int(mask.sum()), n_test=int(test.sum()),
                        n_main_test=int(main.sum()), rho=rho, k_rho=k_rho, k_res=kr,
                        k_err=ke, time_ms=ms, stop_residual=history[kr][1],
                        stop_error=history[kr][2], ref_residual=ref_res,
                        accuracy=np.mean(pred[test] == g.labels[test]),
                        main_accuracy=np.mean(pred[main] == g.labels[main]),
                        majority_accuracy=np.mean(majority == g.labels[test]),
                        ref_accuracy=np.mean(ref_pred[test] == g.labels[test]),
                        mismatches_vs_ref=int(np.sum(pred[test] != ref_pred[test])),
                        unscored=int(np.sum(F[test].max(axis=1) <= 0)),
                        ties_ref_1e12=int(np.sum(gap <= 1e-12)))
                    records.append(rec)
                    for k, res, err in history:
                        t = dict(**common, k=k, relative_residual=res,
                                 relative_error=err, after_stop=int(k > kr))
                        traces.append(t)
                        if split == SPLITS[0]:
                            first_trace.append(t)
                    if snapshot:
                        prefix = f'{g.name}_{int(alpha*100)}_{method}'
                        frames[prefix + '_steps'] = np.array(list(snapshot))
                        frames[prefix + '_scores'] = np.stack(list(snapshot.values()))
                if split == SPLITS[0]:
                    for i in range(len(g.ids)):
                        predictions.append(dict(graph=g.name, split=split, alpha=alpha,
                            row=i, node_id=g.ids[i], seed=int(mask[i]), main=int(g.largest[i]),
                            actual=g.classes[g.labels[i]], Jacobi=g.classes[pair['Jacobi'][i]],
                            GS=g.classes[pair['GS'][i]], reference=g.classes[ref_pred[i]]))
                diff = int(np.sum(pair['Jacobi'][test] != pair['GS'][test]))
                for rec in records[-2:]:
                    rec['solver_disagreements'] = diff
    for name, rows in [('graph_checks', diagnostics), ('graph_seeds', seeds),
                       ('graph_runs', records), ('graph_summary', summarize(records)),
                       ('graph_first_trace', first_trace), ('graph_first_predictions', predictions)]:
        save_table(name + '.csv', rows)
    save_table('graph_history.csv.gz', traces)
    np.savez_compressed(RESULTS / 'graph_snapshots.npz', **frames)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run_graphs()
