from pathlib import Path

from benchopt import BaseSolver

import numpy as np
from threadpoolctl import threadpool_limits

from rpy2 import robjects
from rpy2.robjects import numpy2ri
from benchopt.helpers.r_lang import import_func_from_r_file

# Setup the system to allow rpy2 running
R_FILE = str(Path(__file__).with_suffix('.R'))
import_func_from_r_file(R_FILE)
robjects.conversion.set_conversion(
    robjects.default_converter + numpy2ri.converter
)


class Solver(BaseSolver):
    name = "R-PGD"

    install_cmd = 'conda'
    requirements = ['r-base', 'rpy2', 'threadpoolctl']
    sampling_strategy = 'iteration'
    references = [
        'I. Daubechies, M. Defrise and C. De Mol, '
        '"An iterative thresholding algorithm for linear inverse problems '
        'with a sparsity constraint", Comm. Pure Appl. Math., '
        'vol. 57, pp. 1413-1457, no. 11, Wiley Online Library (2004)',
        'A. Beck and M. Teboulle, "A fast iterative shrinkage-thresholding '
        'algorithm for linear inverse problems", SIAM J. Imaging Sci., '
        'vol. 2, no. 1, pp. 183-202 (2009)'
    ]

    def skip(self):
        if self.objective_.fit_intercept:
            return f"{self.name} does not handle fit_intercept"
        if getattr(self.dataset_, "sparse", False):
            return f"{self.name} does not support sparse data"

        return None

    def set_objective(self, X, y, lmbd, fit_intercept):
        self.X, self.y, self.lmbd = X, y, lmbd
        self.fit_intercept = fit_intercept
        self.r_pgd = robjects.r['proximal_gradient_descent']

    def run(self, n_iter):
        # R's MKL LAPACK deadlocks in OpenMP regions once another OpenMP
        # runtime is loaded (e.g. by a previous solver in the same process).
        with threadpool_limits(limits=1, user_api="blas"):
            coefs = self.r_pgd(
                self.X, self.y[:, None], self.lmbd,
                n_iter=n_iter)
        as_r = robjects.r['as']
        self.w = np.array(as_r(coefs, "vector"))

    def get_result(self):
        return dict(beta=self.w.flatten())
