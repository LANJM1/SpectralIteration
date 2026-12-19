"""Numerical unit tests and independent consistency checks on the exported results."""
import math
import unittest
import csv
import gzip
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from threadpoolctl import threadpool_limits

from experiments.experiment_io import TOL, METHODS, RESULTS, read_table
from iteration_matrix import jacobi_matrix, gs_matrix, spectral_radius
from experiments.matrix_experiments import fixed_point, fit_tail, normal_defect, trajectory
from matrix_generator import parameter_matrix, matrix_samples, transient_matrix
from experiments.graph_data import zachary, cora, make_rhs, seed_mask, make_graph
from experiments.label_propagation import Propagator, SPLITS, ALPHAS, maxnorm, iterate


class DenseTests(unittest.TestCase):
    def test_phase_and_lecture(self):
        for p, q in ((2,.75),(2,.2),(-2,.5),(0,3),(-.5,.2)):
            A = parameter_matrix(p,q)
            self.assertAlmostEqual(spectral_radius(jacobi_matrix(A)), np.sqrt(abs(p*q)))
            self.assertAlmostEqual(spectral_radius(gs_matrix(A)), abs(p*q))

    def test_first_step(self):
        A = np.array([[5,2,-1],[3,8,1],[0,2,6]],float)
        b = np.array([1,5,-1.])
        x0 = np.array([3,-1,2.])
        for method in METHODS:
            B,c = fixed_point(A,b,method)
            x = x0.copy()
            for i in range(3):
                values = x0 if method == 'Jacobi' else x
                x[i] = (b[i] - (A[i]@values - A[i,i]*values[i])) / A[i,i]
            np.testing.assert_allclose(B@x0+c, x, atol=1e-14)
            correct = np.linalg.solve(A,b)
            e,r,_ = trajectory(A,b,B,c,correct,x0)
            self.assertLess(max(e[-1],r[-1]),1e-10)

    def test_normality_checked_on_B(self):
        sample = next(a for kind,_,a in matrix_samples() if kind=='normal_jacobi')
        self.assertLess(normal_defect(jacobi_matrix(sample)),1e-12)
        self.assertGreater(normal_defect(gs_matrix(sample)),1e-5)

    def test_tail_excludes_plateau(self):
        e = np.maximum(.79 ** np.arange(300),1e-9)
        fit = fit_tail(e,.79,1e-8)
        self.assertAlmostEqual(fit['slope'],math.log(.79))
        self.assertLess(fit['fit_end'],80)
        self.assertEqual(fit_tail(e,1.1)['fit_status'],'outside')
        self.assertEqual(fit_tail(e[:4],.79)['fit_status'],'short')
        self.assertEqual(fit_tail(np.ones(30),.5)['fit_status'],'flat')

    def test_transient_and_counterexample(self):
        A = .2*np.eye(3)+.8*np.ones((3,3))
        self.assertTrue((np.linalg.eigvalsh(A)>0).all())
        self.assertAlmostEqual(spectral_radius(jacobi_matrix(A)),1.6)
        self.assertAlmostEqual(spectral_radius(gs_matrix(A)),np.sqrt(.512))
        for B in (jacobi_matrix(transient_matrix(8,42)),gs_matrix(transient_matrix(8,42))):
            e = np.eye(8)[-1]
            norms = []
            for _ in range(60):
                norms.append(np.linalg.norm(e))
                e = B @ e
            self.assertEqual(np.argmax(norms),7)
            self.assertLess(norms[-1],1)


class GraphTests(unittest.TestCase):
    def test_reject_bad_graph(self):
        for w in (np.eye(2),np.zeros((2,2)),np.array([[0,-1],[-1,0]])):
            with self.assertRaises(ValueError):
                make_graph('bad',[1,2],['x','y'],w)

    def test_no_label_leakage(self):
        for g in (zachary(),cora()):
            for seed in SPLITS:
                mask = seed_mask(g,seed)
                np.testing.assert_array_equal(mask,seed_mask(g,seed))
                self.assertEqual(len(np.unique(g.component)),len(np.unique(g.component[mask])))
                y = g.labels.copy()
                y[~mask] = -1
                Y = make_rhs(y,mask,len(g.classes))
                np.testing.assert_array_equal(Y,make_rhs(g.labels,mask,len(g.classes)))
                self.assertFalse(Y[~mask].any())

    def test_cora_components(self):
        g = cora()
        sizes = np.bincount(g.component)
        self.assertEqual((len(sizes),max(sizes),sum(sizes==2)),(78,2485,57))
        self.assertTrue(sparse.isspmatrix_csr(g.S))
        self.assertEqual(int(seed_mask(g,SPLITS[0]).sum()),217)

    def test_sparse_matches_dense(self):
        g = zachary()
        mask = seed_mask(g,SPLITS[0])
        Y = make_rhs(g.labels,mask,len(g.classes))
        for a in ALPHAS:
            s = Propagator(g.S,a)
            A = s.A.toarray()
            self.assertAlmostEqual(s.margin,1-a)
            self.assertAlmostEqual(s.gs_radius()[0], spectral_radius(gs_matrix(A)), places=9)
            for method in METHODS:
                x = np.random.default_rng(7).random(Y.shape)
                actual = s.step(method,x,Y)
                for i in range(2):
                    B,c = fixed_point(A,Y[:,i],method)
                    np.testing.assert_allclose(actual[:,i],np.dot(B, x[:,i]) + c,atol=1e-13)
                ref = np.linalg.solve(A,Y)
                F,kr,ke,_,history,_ = iterate(s,method,Y,ref)
                self.assertLessEqual(maxnorm(A@F-Y),TOL)
                self.assertGreater(history[kr-1][1],TOL)
                self.assertGreater(history[ke-1][2],TOL)
                self.assertFalse(np.allclose(F[mask],Y[mask]))

    def test_two_node_bound(self):
        S = sparse.csr_matrix([[0.,1.],[1.,0.]])
        Y = np.array([[1.],[0.]])
        for a in ALPHAS:
            s = Propagator(S,a)
            ref = spsolve(s.A,Y[:,0])[:,None]
            _,kr,ke,_,history,_ = iterate(s,'Jacobi',Y,ref)
            bound = math.ceil(math.log(TOL)/math.log(a))
            self.assertEqual((kr,ke),(bound,bound))
            np.testing.assert_allclose(np.array(history)[:,1],a**np.arange(kr+1),atol=2e-13)


class ExportTests(unittest.TestCase):
    """Run after run_experiments.py or on the supplied output tables."""
    def test_random_coverage(self):
        rows = read_table('matrix_runs.csv')
        self.assertEqual(len(rows),2400)
        self.assertEqual(len({r['matrix_id'] for r in rows}),400)
        for r in rows:
            if r['fit_status']=='ok':
                self.assertTrue(0 < float(r['rho']) < 1)
                self.assertGreater(int(r['fit_start']),int(r['peak_k']))
                self.assertGreaterEqual(int(r['fit_count']),6)
                self.assertTrue(np.isfinite(float(r['r2'])))
        normal = [r for r in read_table('matrix_fits.csv') if r['normal']=='True']
        self.assertEqual(len(normal),80)
        self.assertLess(max(float(r['slope_rel_error_median']) for r in normal),.05)

    def test_fixed_R(self):
        rows = read_table('diagonal_scan.csv')
        self.assertEqual(len(rows),206)
        for r in rows:
            if r['method']=='Jacobi':
                self.assertAlmostEqual(float(r['t'])*float(r['rho']),float(r['t_jacobi']))
            if float(r['rho'])>=1:
                self.assertEqual(r['k_error'],'')
            if r['strict_dominance']=='True':
                self.assertLess(float(r['rho']),1)

    def test_graph_coverage_and_reference(self):
        records = read_table('graph_runs.csv')
        self.assertEqual(len(records),120)
        self.assertEqual(len(read_table('graph_summary.csv')),12)
        for r in records:
            self.assertLessEqual(float(r['stop_residual']),TOL)
            self.assertLess(float(r['ref_residual']),1e-10)
            self.assertEqual(int(r['mismatches_vs_ref']),0)
            self.assertEqual(int(r['unscored']),0)
            self.assertEqual(int(r['solver_disagreements']),0)
            if r['method']=='Jacobi' and r['graph']=='Cora':
                self.assertEqual(r['k_res'],r['k_rho'])

    def test_cora_jacobi_residual_at_every_step(self):
        count = 0
        with gzip.open(RESULTS/'graph_history.csv.gz','rt',encoding='utf-8-sig') as stream:
            for r in csv.DictReader(stream):
                if r['graph']=='Cora' and r['method']=='Jacobi':
                    self.assertAlmostEqual(float(r['relative_residual']),
                                           float(r['alpha'])**int(r['k']),delta=2e-12)
                    count += 1
        self.assertEqual(count,10*(21+133+1376))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        unittest.main(verbosity=2)
