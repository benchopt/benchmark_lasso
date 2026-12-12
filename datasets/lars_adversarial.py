import numpy as np

from benchopt import BaseDataset

from benchmark_utils.lmbd_cv import get_lmbd_cv


class Dataset(BaseDataset):
    """Adversarial example of Mairal and Yu, 'Complexity Analysis
     of the Lasso Regularization Path', 2012."""
    name = "lars_adversarial"

    parameters = {
        'n_samples': [100],
    }

    def get_data(self):
        diago = np.logspace(-3, -8, self.n_samples) / self.n_samples
        y = np.ones(self.n_samples)
        tri = 2 * np.triu(np.ones([self.n_samples, self.n_samples]))
        X = tri * diago - np.diag(diago)

        return dict(X=X, y=y, lmbd_cv=get_lmbd_cv(self, X, y))
