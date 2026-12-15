import os
import sys
import pytest

from benchopt.utils.sys_info import get_cuda_version


def check_test_solver_install(solver_class):
    """Hook called in `test_solver_install`."""
    is_platform_macOS = sys.platform == "darwin"

    if solver_class.name.lower() == 'cyanure' and is_platform_macOS:
        pytest.xfail('Cyanure is not easy to install on macos.')

    if "snapml" in solver_class.name.lower() and is_platform_macOS:
        pytest.xfail("SnapML is not supported on MacOS.")

    if "cuml" in solver_class.name.lower():
        if is_platform_macOS:
            pytest.xfail("Cuml is not supported on MacOS.")
        if get_cuda_version() is None:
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


def check_test_solver_run(solver_class):
    """Hook called in `test_solver_run`."""
    gpu_solvers = ("cuml", "torch-fista")
    if solver_class.name.lower() in gpu_solvers and get_cuda_version() is None:
        pytest.xfail(f"{solver_class.name} needs a GPU.")
    if solver_class.name.lower() == "spams" and sys.platform == "darwin":
        pytest.skip("spams-bin hangs in its first run on macOS arm64.")
