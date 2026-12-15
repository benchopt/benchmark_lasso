import warnings
from benchopt import BaseSolver
from benchopt.stopping_criterion import SufficientProgressCriterion

import numpy as np
from glum import GeneralizedLinearRegressor
from sklearn.exceptions import ConvergenceWarning


class Solver(BaseSolver):
    name = 'glum'

    install_cmd = 'conda'
    requirements = ['glum']
    stopping_criterion = SufficientProgressCriterion(
        patience=5, strategy='tolerance')

    def set_objective(self, X, y, lmbd, fit_intercept):
        self.X, self.y, self.lmbd = X, y, lmbd
        self.fit_intercept = fit_intercept
        n_samples = self.X.shape[0]
        # glum's stopping criterion is on the L1 norm of the minimal norm
        # subgradient of the objective. All coefs are 0 when starting, so
        # anything in [-alpha, alpha] is a subgradient of the penalty.
        # The minimal norm subgradient of the objective is thus
        # soft_thresholding(X.T @ r / len(y), alpha), with r the residual at
        # glum's start, y centered when it fits the intercept. Its L1 norm is:
        r = y - y.mean() if fit_intercept else y
        self.tol_scale = np.sum(
            np.maximum(np.abs(X.T @ r / len(y)) - lmbd / n_samples, 0))
        self.model = GeneralizedLinearRegressor(
            family='gaussian',
            l1_ratio=1.0,
            alpha=self.lmbd / n_samples,
            fit_intercept=fit_intercept,
            gradient_tol=1,
        )
        warnings.filterwarnings('ignore', category=ConvergenceWarning)

    def skip(self):
        if getattr(self.dataset_, "large", False):
            return "glum forms a dense n_features x n_features hessian"
        return None

    def get_next(self, previous):
        # Tenfold steps: glum's result stays at 0 for the first few decades of
        # tol, which would trip the patience of the default schedule.
        return min(previous / 10, 1)

    def run(self, tol):
        # tol_scale is 0 when lmbd >= lmbd_max, but glum needs a positive tol.
        tiny = np.finfo(float).tiny
        self.model.gradient_tol = max(self.tol_scale * tol, tiny)
        self.model.fit(self.X, self.y)

    def get_result(self):
        beta = self.model.coef_.flatten()
        if self.fit_intercept:
            beta = np.r_[beta, self.model.intercept_]
        return dict(beta=beta)
