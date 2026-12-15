from benchopt import BaseSolver
from benchopt.helpers.requires_gpu import gpu_available
from benchopt.stopping_criterion import SufficientDescentCriterion

from snapml import LinearRegression
import numpy as np


class Solver(BaseSolver):
    name = "snapml"

    install_cmd = "conda"
    requirements = ["pip::snapml"]

    stopping_criterion = SufficientDescentCriterion(eps=1e-10, patience=7)

    parameters = {"gpu": [False, True]}
    references = [
        "C. Dünner, T. Parnell, D. Sarigiannis, N. Ioannou, A. Anghel, "
        "G. Ravi, M. Kandasamy and H. Pozidis, "
        "'Snap ML: A hierarchical framework for machine learning', "
        "Advances in Neural Information Processing Systems (2018)"
    ]

    def skip(self):
        if self.gpu and not gpu_available(self):
            return "snapml[gpu=True] needs a GPU to run"
        if self.objective_.fit_intercept:
            # snapml penalizes the intercept, as a feature (intercept_scaling).
            return "snapml penalizes the intercept"
        return None

    def set_objective(self, X, y, lmbd, fit_intercept):
        self.X, self.y, self.lmbd = X, y, lmbd
        self.fit_intercept = fit_intercept

        self.clf = LinearRegression(
            fit_intercept=self.fit_intercept,
            regularizer=self.lmbd,
            penalty="l1",
            tol=1e-12,
            dual=False,
            use_gpu=self.gpu,
        )

    def run(self, n_iter):
        if n_iter == 0:
            self.coef = np.zeros([self.X.shape[1] + self.fit_intercept])
            return

        self.clf.max_iter = n_iter
        self.clf.fit(self.X, self.y)
        coef = self.clf.coef_.flatten()
        if self.fit_intercept:
            coef = np.r_[coef, self.clf.intercept_]
        self.coef = coef

    def get_result(self):
        return dict(beta=self.coef)
