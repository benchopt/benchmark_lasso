from benchopt import BaseSolver

import scipy
import numpy as np
from spams import lasso, fistaFlat


class Solver(BaseSolver):
    """J. Mairal, F. Bach, J. Ponce, G. Sapiro, R. Jenatton and G. Obozinski.
    'Spams: A sparse modeling software', 2014
    """
    name = 'spams'

    requirements = ['pip::spams-bin']

    def skip(self):
        if self.objective_.fit_intercept:
            return f"{self.name} does not work with fit_intercept"
        return None

    def set_objective(self, X, y, lmbd, fit_intercept):
        self.X, self.y, self.lmbd = X, y, lmbd
        self.fit_intercept = fit_intercept

        if scipy.sparse.issparse(self.X):
            if scipy.sparse.isspmatrix_csr(self.X):
                self.X = scipy.sparse.csc_matrix(self.X)
        else:
            self.X = np.asfortranarray(self.X)

        self.solver_parameter = dict(
            lambda1=self.lmbd, verbose=False
        )

    def run(self, n_iter):
        # spams segfaults with L=0.
        self.w = np.zeros(self.X.shape[1])
        if n_iter == 0:
            return
        y = np.expand_dims(np.asfortranarray(self.y), axis=1)
        if (scipy.sparse.issparse(self.X)):
            W0 = np.zeros((self.X.shape[1], 1), dtype=y.dtype, order="F")
            self.w = fistaFlat(y, self.X, W0, **self.solver_parameter,
                               regul='l1', it0=10000, loss='square', tol=1e-12,
                               max_it=n_iter).flatten()
        else:
            self.w = lasso(y, D=self.X, L=n_iter,
                           **self.solver_parameter).toarray().flatten()

    def get_result(self):
        return dict(beta=self.w)
