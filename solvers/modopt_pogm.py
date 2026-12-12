from benchopt import BaseSolver

import numpy as np
from scipy import sparse
from modopt.opt.algorithms import POGM
from modopt.opt.proximity import SparseThreshold
from modopt.opt.linear import Identity
from modopt.opt.gradient import GradBasic


class Solver(BaseSolver):
    name = 'ModOpt-POGM'
    sampling_strategy = 'callback'

    install_cmd = 'conda'
    requirements = ['pip::modopt']
    references = [
        'S. Farrens, A. Grigis, L. El Gueddari, Z. Ramzi, G. R. Chaithya, '
        'S. Starck, B. Sarthou, H. Cherkaoui, P. Ciuciu and J.-L. Starck, '
        '"PySAP: Python Sparse Data Analysis Package for multidisciplinary '
        'image processing", Astronomy and Computing, vol. 32, '
        ' pp. 100402 (2020)'
    ]

    def skip(self):
        sparse_X = getattr(self.dataset_, "sparse", False)
        if sparse_X and self.objective_.fit_intercept:
            return "modopt doesn't support sparse X and fit_intercept"
        return None

    def set_objective(self, X, y, lmbd, fit_intercept):
        self.X, self.y, self.lmbd = X, y, lmbd
        self.fit_intercept = fit_intercept
        n_features = self.X.shape[1]
        if fit_intercept:
            self.var_init = np.zeros(n_features + 1)
        else:
            self.var_init = np.zeros(n_features)

    def run(self, callback):
        if self.fit_intercept:
            def op(w):
                return self.X @ w[:self.X.shape[1]] + w[-1]

            def trans_op(res):
                return np.hstack([self.X.T @ res, res.sum()])

            weights = np.full(self.X.shape[1] + 1, self.lmbd)
            weights[-1] = 0

        else:
            def op(w):
                return self.X @ w

            def trans_op(res):
                return self.X.T @ res

            weights = np.full(self.X.shape[1], self.lmbd)

        if sparse.issparse(self.X):
            L = sparse.linalg.svds(self.X, k=1)[1][0] ** 2
        else:
            # With a column of ones for the intercept (dense X only).
            A = self.X
            if self.fit_intercept:
                A = np.c_[A, np.ones(A.shape[0])]
            L = np.linalg.norm(A, ord=2) ** 2

        self.pogm = POGM(
            x=self.var_init,  # this is the coefficient w
            u=self.var_init,
            y=self.var_init,
            z=self.var_init,
            grad=GradBasic(
                input_data=self.y,
                op=op,
                trans_op=trans_op,
                input_data_writeable=True,
            ),
            prox=SparseThreshold(Identity(), weights),
            beta_param=1. / L,
            metric_call_period=None,
            sigma_bar=0.96,
            auto_iterate=False,
            progress=False,
            cost=None,
        )

        self.pogm.iterate(max_iter=1)
        while callback():
            self.pogm.iterate(max_iter=10)

    def get_result(self):
        return dict(beta=self.pogm.x_final)
