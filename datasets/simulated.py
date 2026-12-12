
from benchopt import BaseDataset
from benchopt.datasets.simulated import make_correlated_data

from benchmark_utils.lmbd_cv import get_lmbd_cv


class Dataset(BaseDataset):

    name = "Simulated"

    # List of parameters to generate the datasets. The benchmark will consider
    # the cross product for each key in the dictionary.
    parameters = {
        'n_samples, n_features': [
            (100, 10_000),
            (500, 600),
            (10_000, 100)
        ],
        'rho': [0, 0.6],
    }

    def prepare(self):
        # Nothing to download, and the data depends on the repetition, which
        # is not known when preparing.
        pass

    def get_data(self):
        seed = self.get_seed(use_dataset=True, use_repetition=True)
        X, y, _ = make_correlated_data(
            self.n_samples, self.n_features, rho=self.rho, random_state=seed
        )
        return dict(X=X, y=y, lmbd_cv=get_lmbd_cv(self, X, y, seed=seed))
