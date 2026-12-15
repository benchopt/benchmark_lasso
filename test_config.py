import os
import sys
import pytest

from benchopt.utils.sys_info import get_cuda_version


def check_test_solver_install(solver_class):

    if solver_class.name.lower() == 'cyanure' and sys.platform == 'darwin':
        pytest.xfail('Cyanure is not easy to install on macos.')

    # Skip test_solver_install for julia in OSX as there is a version
    # conflict with conda packages for R
    # See issue benchopt/benchopt#64, PR benchopt/benchopt#252
    if 'julia' in solver_class.name.lower():
        pytest.xfail('Julia install from conda fails currently.')

    if "spams" in solver_class.name.lower():
        pytest.skip("python-spams is not released for python 3.9 yet")

    if "snapml" in solver_class.name.lower():
        if sys.platform == "darwin":
            pytest.xfail("SnapML is not supported on MacOS.")

    if "cuml" in solver_class.name.lower():
        if sys.platform == "darwin":
            pytest.xfail("Cuml is not supported on MacOS.")
        cuda_version = get_cuda_version()
        if cuda_version is None:
            pytest.xfail("Cuml needs a working GPU hardware.")


def check_test_dataset_get_data(dataset_class):
    """Hook called in `test_dataset_get_data`."""
    if dataset_class.name.lower() == "finance":
        pytest.skip("Selecting lmbd_cv on 4M features takes hours.")
    # The real datasets download from external servers: not to make the CI of
    # each PR depend on them, they only run in the scheduled CI, --runxfail.
    if os.environ.get("GITHUB_ACTIONS") and dataset_class.name not in (
            "Simulated", "lars_adversarial"):
        pytest.xfail("Downloads the data, tested in the scheduled CI.")
