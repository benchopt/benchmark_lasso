from benchopt import BaseDataset

from libsvmdata import fetch_libsvm


class Dataset(BaseDataset):
    """S. Kogan, D Levin, BR. Routledge, JS. Sagiand and NA. Smith,
    'Predicting risk from financial reports with regression'.
    In Proceedings of the North American Association for Computational
    Linguistics Human Language Technologies Conference (2009).
    """
    name = "finance"

    install_cmd = 'conda'
    requirements = ['pip::libsvmdata']

    def get_data(self):
        X, y = fetch_libsvm('finance')
        return dict(X=X, y=y)
