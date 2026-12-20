"""A common dense fixed-point solver and the statistical experiments for project 4."""
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.experiment_io import METHODS, TOL, save_table
from iteration_matrix import jacobi_matrix, gs_matrix, spectral_radius, split_matrix
from matrix_generator import matrix_samples, off_diagonal, shifted_matrix

SIZES = (3, 8, 10, 30)
SEED = 42
PER_KIND = 20
FLOOR = 1e-12
CAP = 10000
STARTS = ('uniform', 'random', 'last')


def fixed_point(A, b, method):
    D, L, _ = split_matrix(A)
    if method == 'Jacobi':
        return jacobi_matrix(A), b / np.diag(D)
    if method == 'GS':
        return gs_matrix(A), np.linalg.solve(D + L, b)
    raise ValueError(method)


def normal_defect(B):
    """Scale-free Frobenius commutator, with zero matrix counted as normal."""
    scale = np.linalg.norm(B, 'fro') ** 2
    return float(np.linalg.norm(np.dot(B.T, B) - np.dot(B, B.T), 'fro') / scale) if scale else 0.0


def trajectory(A, b, B, c, x_star, x0, max_steps=CAP):
    """Record actual iterates, not a sequence synthesized from the spectral radius."""
    x = x0.copy()
    e0, bnorm = np.linalg.norm(x - x_star), np.linalg.norm(b)
    if min(e0, bnorm) == 0:
        raise ValueError('相对误差与相对残差均需要非零分母')
    errors, residuals = [], []
    status = 'cap'
    for k in range(max_steps + 1):
        err = np.linalg.norm(x - x_star) / e0
        res = np.linalg.norm(A @ x - b) / bnorm
        if not np.isfinite(err + res):
            raise ArithmeticError('误差或残差出现非有限值')
        errors.append(err)
        residuals.append(res)
        if err <= FLOOR:
            status = 'floor'
            break
        if err >= 1e12:
            status = 'growth'
            break
        # The two dominant Jacobi modes can also leave a two-period roundoff floor.
        if (k >= 8 and max(errors[-8:]) < TOL and
                (max(errors[-8:]) - min(errors[-8:]) <= 1e-12 * err
                 or errors[-6:] == errors[-8:-2])):
            status = 'plateau'
            break
        if k < max_steps:
            x = B @ x + c
    return np.asarray(errors), np.asarray(residuals), status


def first_hit(values, tol=TOL):
    passing = np.flatnonzero(values <= tol)
    return int(passing[0]) if passing.size else None


def fit_tail(errors, rho, fit_floor=FLOOR):
    """Fixed window rule, independent of theoretical slope agreement or R²."""
    out = dict(fit_status='outside', peak_k=None, peak_gain=None, transient_end=None,
               fit_start=None, fit_end=None, fit_count=0, slope=None, r2=None,
               slope_rel_error=None)
    if not 0 < rho < 1:
        return out
    peak = int(np.argmax(errors))
    above = np.flatnonzero(errors > (1.0 + 1e-10))
    recovery = int(above[-1]) + 1 if above.size else 0
    out.update(peak_k=peak, peak_gain=float(errors[peak]),
               transient_end=recovery if recovery < len(errors) else None)
    # A highly ill-conditioned problem may stagnate far above 1e-12.
    # Once the error falls below the precision guard do not re-enter the fit.
    cutoff = first_hit(errors, fit_floor)
    end = len(errors) - 1 if cutoff is None else cutoff - 1
    start = max(peak + 1, (end + 1) // 2)
    if end - start + 1 < 6:
        out['fit_status'] = 'short'
        return out
    k = np.arange(start, end + 1, dtype=float)
    y = np.log(errors[start:end + 1])
    centered = k - k.mean()
    delta = y - y.mean()
    slope = float(np.dot(centered, delta) / np.dot(centered, centered))
    den = float(np.dot(delta, delta))
    if np.ptp(y) <= 1e-12:
        out['fit_status'] = 'flat'
        return out
    r2 = 1 - float(np.sum((delta - slope * centered) ** 2)) / den
    target = np.log(rho)
    out.update(fit_status='ok', fit_start=start, fit_end=end, fit_count=len(k),
               slope=slope, r2=r2, slope_rel_error=abs(slope - target) / abs(target))
    return out


def summarize(runs):
    """Each unique matrix counts once within a method, regardless of starting vector."""
    groups = defaultdict(list)
    for r in runs:
        groups[(r['method'], r['normal'], r['matrix_id'])].append(r)
    matrices = []
    for (method, normal, label), group in groups.items():
        row = {key: group[0][key] for key in ('matrix_id', 'n', 'kind', 'index', 'method',
              'normal', 'defect', 'rho', 'convergent', 'log_rho', 'direct_check')}
        valid = [r for r in group if r['fit_status'] == 'ok']
        row['valid_starts'] = len(valid)
        for key in ('slope', 'slope_rel_error', 'r2'):
            row[key + '_median'] = np.median([r[key] for r in valid]) if valid else None
        matrices.append(row)
    summary = []
    for method in METHODS:
        for normal in (True, False):
            sub = [r for r in matrices if r['method'] == method and r['normal'] == normal]
            errs = [r['slope_rel_error_median'] for r in sub if r['valid_starts']]
            summary.append(dict(method=method, normal=normal, matrices=len(sub),
                rho_below_one=sum(r['convergent'] for r in sub), fitted=len(errs),
                mean_rel_error=np.mean(errs) if errs else None,
                median_rel_error=np.median(errs) if errs else None,
                p95_rel_error=np.percentile(errs, 95) if errs else None,
                max_rel_error=np.max(errs) if errs else None,
                below_5pct=sum(x < .05 for x in errs), below_10pct=sum(x < .1 for x in errs)))
    return matrices, summary


def random_experiment():
    runs, traces, examples = [], [], []
    for n in SIZES:
        for kind, index, A in matrix_samples(n, PER_KIND, SEED):
            label = f'{n:02d}_{kind}_{index:02d}'
            rng = np.random.default_rng([20261216, n, index])
            truth = rng.standard_normal(n)
            b = A @ truth
            cond = float(np.linalg.cond(A))
            direct_check = np.linalg.norm(np.linalg.solve(A, b) - truth) / np.linalg.norm(truth)
            directions = (np.ones(n), rng.standard_normal(n), np.eye(n)[-1])
            for method in METHODS:
                B, c = fixed_point(A, b, method)
                rho, defect = spectral_radius(B), normal_defect(B)
                for start, v in zip(STARTS, directions):
                    x0 = truth + v / np.linalg.norm(v)
                    errors, residuals, reason = trajectory(A, b, B, c, truth, x0)
                    fit_floor = max(FLOOR, 100 * np.finfo(float).eps * cond
                                    * np.linalg.norm(truth) / np.linalg.norm(x0 - truth))
                    fit = fit_tail(errors, rho, fit_floor)
                    run = dict(matrix_id=label, n=n, kind=kind, index=index, method=method,
                        start=start, rho=rho, log_rho=np.log(rho) if rho > 0 else None,
                        defect=defect, normal=defect <= 1e-10, convergent=bool(rho < 1),
                        direct_check=direct_check, condition_2=cond, fit_floor=fit_floor,
                        k_error=first_hit(errors),
                        k_residual=first_hit(residuals), last_k=len(errors) - 1,
                        stop=reason, **fit)
                    runs.append(run)
                    chosen = (n == 8 and ((kind == 'normal_jacobi' and index == 12)
                              or (kind == 'transient' and index == 0)))
                    for k, (err, res) in enumerate(zip(errors, residuals)):
                        obs = dict(matrix_id=label, method=method, start=start,
                                   k=k, error=err, residual=res)
                        traces.append(obs)
                        if chosen:
                            examples.append(obs)
        print(f'n={n} done', flush=True)
    matrices, summary = summarize(runs)
    save_table('matrix_runs.csv', runs)
    save_table('matrix_fits.csv', matrices)
    save_table('matrix_summary.csv', summary)
    save_table('matrix_examples.csv', examples)
    save_table('matrix_history.csv.gz', traces)
    for row in summary:
        print(row)


def diagonal_scan():
    R = off_diagonal(10, SEED)
    threshold = float(np.abs(R).sum(axis=1).max())
    truth = np.ones(len(R))
    rows = []
    # A regular grid plus two points inside the narrow interval where only GS converges.
    for t in sorted([i / 20 for i in range(20, 121)] + [1.73, 1.74]):
        A = shifted_matrix(R, t)
        b = A @ truth
        for method in METHODS:
            B, c = fixed_point(A, b, method)
            errors, residuals, stop = trajectory(A, b, B, c, truth, np.zeros_like(b))
            rho = spectral_radius(B)
            rows.append(dict(t=t, method=method, rho=rho, convergent=bool(rho < 1),
                k_error=first_hit(errors), k_residual=first_hit(residuals),
                last_k=len(errors)-1, stop=stop, strict_dominance=bool(t > threshold),
                t_dominance=threshold, t_jacobi=spectral_radius(R)))
    save_table('diagonal_scan.csv', rows)


def counterexample():
    A = 0.2 * np.eye(3) + 0.8 * np.ones((3, 3))
    truth = np.ones(3)
    b = A @ truth
    rows = []
    for method in METHODS:
        B, c = fixed_point(A, b, method)
        rho = spectral_radius(B)
        e, r, _ = trajectory(A, b, B, c, truth, np.zeros(3))
        for k, (err, res) in enumerate(zip(e, r)):
            rows.append(dict(method=method, rho=rho, k=k, error=err, residual=res))
    save_table('counterexample.csv', rows)


def run_matrices():
    random_experiment()
    diagonal_scan()
    counterexample()


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        run_matrices()
