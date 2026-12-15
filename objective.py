import numpy as np
from numpy.linalg import norm

from benchopt import BaseObjective


class Objective(BaseObjective):
    """L1 regularized linear regression.
    """
    name = "Lasso Regression"
    min_benchopt_version = "1.11"
    # LassoCV(alphas=<int>) to select lmbd_cv.
    requirements = ["scikit-learn>=1.7"]

    parameters = {
        'fit_intercept': [False, True],
        'lmbd': [0.1, 1., 10.],
    }

    def set_data(self, X, y, lmbd_cv=None):
        self.X, self.y = X, y
        # lmbd is relative to the value selected by cross-validation, or to
        # lmbd_max / 20 without one, so that lmbd=10 is lmbd_max / 2.
        if lmbd_cv is None:
            r = y - y.mean() if self.fit_intercept else y
            lmbd_cv = abs(X.T @ r).max() / 20
        else:
            lmbd_cv = lmbd_cv[str(self.fit_intercept)]
        self.lmbd_ = self.lmbd * lmbd_cv
        self.n_features = self.X.shape[1]

    def get_one_result(self):
        return dict(beta=np.zeros(self.n_features + self.fit_intercept))

    def evaluate_result(self, beta):
        beta = beta.astype(np.float64)  # avoid float32 numerical errors
        # compute residuals
        if self.fit_intercept:
            beta, intercept = beta[:self.n_features], beta[self.n_features:]
        diff = self.y - self.X @ beta
        if self.fit_intercept:
            diff -= intercept
        # compute primal objective and duality gap
        p_obj = .5 * diff.dot(diff) + self.lmbd_ * abs(beta).sum()
        scaling = max(1, norm(self.X.T @ diff, ord=np.inf) / self.lmbd_)
        d_obj = (norm(self.y) ** 2 / 2.
                 - norm(self.y - diff / scaling) ** 2 / 2)
        return dict(value=p_obj,
                    support_size=(beta != 0).sum(),
                    duality_gap=p_obj - d_obj,)

    def get_objective(self):
        return dict(X=self.X, y=self.y, lmbd=self.lmbd_,
                    fit_intercept=self.fit_intercept)
