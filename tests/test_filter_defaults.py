import inspect

from psef.filters.analysis import ensemble_kalman_filter_analysis


def test_public_ienks_iteration_default_remains_five():
    assert inspect.signature(ensemble_kalman_filter_analysis).parameters["ienks_niter"].default == 5
