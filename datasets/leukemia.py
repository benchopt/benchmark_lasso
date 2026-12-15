from benchopt import BaseDataset

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelBinarizer

from benchmark_utils.lmbd_cv import get_lmbd_cv


class Dataset(BaseDataset):

    name = "leukemia"

    install_cmd = 'conda'
    requirements = ['scikit-learn']
    references = [
        "T. R. Golub, D. K. Slonim, P. Tamayo, C. Huard, M. Gaasenbeek, "
        "J. P. Mesirov, H. Coller, M. L. Loh, J. R. Downing, M. A. Caligiuri, "
        "C. D. Bloomfield, and E. S. Lander. "
        "'Molecular classification of cancer: class discovery and class "
        "prediction by gene expression monitoring. '"
        "Science, (1999)."
    ]

    def get_data(self):
        # Unlike libsvm[leukemia], this dataset corresponds to the whole
        # leukemia  data with train + test data (72 samples) and not just
        # the training set.
        X, y = fetch_openml("leukemia", return_X_y=True, parser="auto")
        # openml now gives integer features.
        X = X.to_numpy(dtype=np.float64)
        y = LabelBinarizer().fit_transform(y)[:, 0].astype(np.float64)
        data = dict(X=X, y=y, lmbd_cv=get_lmbd_cv(self, X, y))

        return data
