import json
import os

from benchopt.config import get_data_path
from sklearn.linear_model import LassoCV


def get_lmbd_cv(dataset, X, y, seed=None):
    """Return the lmbd selected by cross-validation for each fit_intercept.

    The values are computed once, when preparing the dataset, and stored in
    <data_home>/lmbd_cv/<dataset name>.json, keyed by the dataset parameters,
    and by the ``seed`` of the data if it is random, then by
    str(fit_intercept).
    """
    path = get_data_path("lmbd_cv") / f"{dataset.name}.json"
    key = str(dataset) if seed is None else f"{dataset}, seed={seed}"
    if path.exists() and key in (lmbd_cv := json.loads(path.read_text())):
        return lmbd_cv[key]

    print(f"\nSelecting lmbd_cv for {key} by cross-validation, stored in "
          f"{path}", flush=True)
    n_samples = X.shape[0]
    lmbd = {}
    for fit_intercept in [False, True]:
        # The path goes from lmbd_max down to 1e-4 lmbd_max.
        clf = LassoCV(
            eps=1e-4, alphas=41, fit_intercept=fit_intercept, cv=5,
            n_jobs=-1
        ).fit(X, y)
        # sklearn scales the datafit by 1 / n_samples, so lmbd = n * alpha.
        lmbd[str(fit_intercept)] = n_samples * clf.alpha_

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    # Re-read the file just before writing, to keep the values written
    # meanwhile by other runs, then write and rename, so that concurrent runs
    # never read a partial file.
    lmbd_cv = json.loads(path.read_text()) if path.exists() else {}
    lmbd_cv[key] = lmbd
    tmp.write_text(json.dumps(lmbd_cv, indent=2, sort_keys=True))
    os.replace(tmp, path)
    return lmbd
