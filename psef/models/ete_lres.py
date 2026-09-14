"""EtE-LRes residual analysis, also available through LearnedAnalysis."""

from .learned_analysis import LearnedAnalysis


class EtELRes(LearnedAnalysis):
    """Construct the paper's residual end-to-end analysis map."""

    def __init__(self, state_dim, observation_dim, **settings):
        super().__init__(state_dim, observation_dim, architecture="EtE-LRes", **settings)


def apply_ete_lres_update(forecast_ensemble, correction):
    """Apply the EtE-LRes residual analysis update."""
    return forecast_ensemble + correction


def __getattr__(name):
    # Retain the original import path and function signature without importing
    # the training module while its architecture components are loading.
    if name == "set_models":
        from psef.training.legacy import set_models

        return set_models
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"set_models"})


__all__ = ["EtELRes", "apply_ete_lres_update", "set_models"]
