from benchopt import BaseDataset

from libsvmdata import fetch_libsvm
from sklearn.preprocessing import StandardScaler

from benchmark_utils.lmbd_cv import get_lmbd_cv


class Dataset(BaseDataset):

    name = "libsvm"

    parameters = {
        'dataset': ["bodyfat", "leukemia", "rcv1.binary", "YearPredictionMSD"],
    }

    install_cmd = 'conda'
    requirements = ['pip::libsvmdata', 'scikit-learn']
    references = [
        "C. Chang and CJ. Lin, "
        "'ACM transactions on intelligent systems and technology (TIST)', "
        "Acm New York, USA vol 2 (2011)."
    ]

    def get_data(self):

        X, y = fetch_libsvm(self.dataset)

        if self.dataset == "YearPredictionMSD":
            scaler = StandardScaler()
            X = scaler.fit_transform(X)

        data = dict(X=X, y=y, lmbd_cv=get_lmbd_cv(self, X, y))

        return data
