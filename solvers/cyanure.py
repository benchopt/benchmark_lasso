import warnings

from benchopt import BaseSolver
from benchopt import safe_import_context


with safe_import_context() as import_ctx:
    import numpy as np
    from scipy import sparse
    from cyanure.estimators import Lasso


class Solver(BaseSolver):
    name = 'Cyanure'

    requirements = ['pip::cyanure']
    references = [
        'J. Mairal, "Cyanure: An Open-Source Toolbox for Empirical Risk'
        ' Minimization for Python, C++, and soon more," '
        'Arxiv eprint 1912.08165 (2019)'
    ]

    def set_objective(self, X, y, lmbd, fit_intercept):
        # Cyanure needs CSR sparse matrices.
        self.X = X.tocsr() if sparse.issparse(X) else X
        self.y, self.fit_intercept = y, fit_intercept

        warnings.filterwarnings('ignore', category=UserWarning)
        # cyanure averages the loss over samples, so lambda_1 = lmbd / n.
        self.lasso = Lasso(
            lambda_1=lmbd / X.shape[0], tol=1e-12, verbose=False,
            fit_intercept=fit_intercept
        )

    def run(self, n_iter):
        self.coef = np.zeros(self.X.shape[1] + self.fit_intercept)
        if n_iter:
            self.lasso.max_iter = n_iter
            self.lasso.fit(self.X, self.y)
            self.coef = self.lasso.coef_.flatten()
            if self.fit_intercept:
                self.coef = np.r_[self.coef, self.lasso.intercept_]

    def get_result(self):
        return dict(beta=self.coef)
