from benchopt import BaseSolver
from benchopt.helpers.requires_gpu import gpu_available
from benchopt.stopping_criterion import SufficientProgressCriterion

import numpy as np
from scipy import sparse

# cudf first: on GPU nodes, cuml fails to find libcuml.so without it.
import cudf  # noqa: F401
import cupy as cp
import cupyx.scipy.sparse as cusparse
from cuml.linear_model import Lasso


class Solver(BaseSolver):
    """S. Raschka, J. Patterson and C. Nolet, "Machine Learning in Python:
    Main developments and technology trends in data science, machine learning,
    and artificial intelligence", arXiv preprint arXiv:2002.04803 (2020)
    """
    name = "cuml"

    install_cmd = "conda"
    requirements = ["pip::cuml-cu12"]

    parameters = {
        "solver": [
            "qn",
            "cd"
        ],
    }
    parameter_template = "{solver}"

    stopping_criterion = SufficientProgressCriterion(
        eps=1e-12, patience=5, strategy='iteration'
    )

    def skip(self):
        if not gpu_available(self):
            return "cuml needs a nvidia GPU"
        if self.solver == "cd" and getattr(self.dataset_, "sparse", False):
            return "cuml[cd] does not support sparse data"
        return None

    def set_objective(self, X, y, lmbd, fit_intercept):
        self.X, self.y, self.lmbd = X, y, lmbd
        if sparse.issparse(X):
            if sparse.isspmatrix_csc(X):
                self.X = cusparse.csc_matrix(X)
            elif sparse.isspmatrix_csr(X):
                self.X = cusparse.csr_matrix(X)
            else:
                raise ValueError("Non suported sparse format")
        else:
            self.X = cp.asarray(X)
        self.y = cp.asarray(y)
        self.fit_intercept = fit_intercept

        self.lasso = Lasso(
            fit_intercept=self.fit_intercept,
            alpha=self.lmbd / self.X.shape[0],
            tol=1e-15,
            solver=self.solver,
            verbose=0
        )

    def run(self, n_iter):
        self.lasso.max_iter = n_iter
        self.result_lasso = self.lasso.fit(self.X, self.y)

    def get_result(self):
        coef = self.lasso.coef_
        coef = coef.get() if isinstance(coef, cp.ndarray) else coef.to_numpy()
        coef = coef.flatten()
        if self.lasso.fit_intercept:
            # A float or a 0-d array, depending on the cuml version.
            coef = np.r_[coef, float(self.lasso.intercept_)]
        return dict(beta=coef)
