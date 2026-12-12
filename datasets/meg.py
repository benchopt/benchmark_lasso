from benchopt import BaseDataset

from sklearn.datasets import fetch_openml
import numpy as np

from benchmark_utils.lmbd_cv import get_lmbd_cv


class Dataset(BaseDataset):
    name = "MEG"
    install_cmd = "conda"
    requirements = ["scikit-learn"]

    @staticmethod
    def _load_meg_data(condition="Left Auditory"):
        dataset = fetch_openml(data_id=43884)
        all_data = dataset.data.to_numpy()
        X = all_data[:, :7498]

        if condition == "Left Auditory":
            idx = 7498 + 27
        else:
            idx = 7498 + 85 + 28
        y = np.ascontiguousarray(all_data[:, idx])
        return X, y

    def get_data(self):
        X, y = self._load_meg_data()
        return dict(X=X, y=y, lmbd_cv=get_lmbd_cv(self, X, y))
