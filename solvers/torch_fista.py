from benchopt import BaseSolver
from benchopt.helpers.requires_gpu import gpu_available
from benchopt.stopping_criterion import SufficientProgressCriterion

import numpy as np
import torch
from scipy import sparse


class Solver(BaseSolver):
    """FISTA with constant step size, on GPU."""
    name = "torch-fista"

    requirements = ["pip::torch"]
    sampling_strategy = "iteration"
    references = [
        'A. Beck and M. Teboulle, "A fast iterative shrinkage-thresholding '
        'algorithm for linear inverse problems", SIAM J. Imaging Sci., '
        'vol. 2, no. 1, pp. 183-202 (2009)'
    ]

    stopping_criterion = SufficientProgressCriterion(
        eps=1e-12, patience=5, strategy='iteration'
    )

    def skip(self):
        if not gpu_available(self):
            return "needs a GPU"
        return None

    def set_objective(self, X, y, lmbd, fit_intercept):
        # Lipschitz constant of the gradient, with a column of ones for the
        # intercept, computed on CPU.
        A = X
        if fit_intercept:
            ones = np.ones((X.shape[0], 1))
            A = (sparse.hstack([X, ones]) if sparse.issparse(X)
                 else np.hstack([X, ones]))
        if sparse.issparse(A):
            self.L = sparse.linalg.svds(A, k=1)[1][0] ** 2
        else:
            self.L = np.linalg.norm(A, ord=2) ** 2

        if sparse.issparse(X):
            X, Xt = X.tocsr(), X.T.tocsr()
            self.X, self.Xt = [
                torch.sparse_csr_tensor(
                    M.indptr, M.indices, M.data, M.shape, device="cuda"
                ) for M in (X, Xt)
            ]
        else:
            self.X = torch.as_tensor(X, device="cuda")
            self.Xt = self.X.T
        # Keep the dtype of the data, and use it for y and the iterates.
        self.y = torch.as_tensor(y, dtype=self.X.dtype, device="cuda")
        self.lmbd, self.fit_intercept = lmbd, fit_intercept
        self.n_features = X.shape[1]

        # Run once per problem to absorb its setup costs (CUDA) from the
        # timings, as warm_up only runs once per solver.
        self.run(1)

    def run(self, n_iter):
        n_features, step = self.n_features, 1 / self.L
        w = torch.zeros(
            n_features + self.fit_intercept, dtype=self.X.dtype, device="cuda"
        )
        z, t = w.clone(), 1.
        for _ in range(n_iter):
            residual = self.X @ z[:n_features] + z[n_features:].sum() - self.y
            w_old = w
            w = z.clone()
            w[:n_features] -= step * (self.Xt @ residual)
            w[n_features:] -= step * residual.sum()
            w[:n_features] = torch.nn.functional.softshrink(
                w[:n_features], self.lmbd * step
            )
            t_old, t = t, (1 + np.sqrt(1 + 4 * t ** 2)) / 2
            z = w + (t_old - 1) / t * (w - w_old)
        torch.cuda.synchronize()
        self.coef = w

    def get_result(self):
        return dict(beta=self.coef.cpu().numpy())
