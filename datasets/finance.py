from benchopt import BaseDataset

from libsvmdata import fetch_libsvm

from benchmark_utils.lmbd_cv import get_lmbd_cv


class Dataset(BaseDataset):
    """S. Kogan, D Levin, BR. Routledge, JS. Sagiand and NA. Smith,
    'Predicting risk from financial reports with regression'.
    In Proceedings of the North American Association for Computational
    Linguistics Human Language Technologies Conference (2009).
    """
    name = "finance"

    # Metadata for fast skip
    # Too many features for the solvers forming a dense hessian.
    large = True
    # Sparse features, for the solvers that only support dense ones.
    sparse = True

    install_cmd = 'conda'
    requirements = ['pip::libsvmdata']

    def get_data(self):
        X, y = fetch_libsvm('finance')
        return dict(X=X, y=y, lmbd_cv=get_lmbd_cv(self, X, y))
