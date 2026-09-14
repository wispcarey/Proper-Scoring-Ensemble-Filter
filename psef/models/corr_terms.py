"""CorrTerms analysis with learned particle/covariance corrections."""

from .learned_analysis import LearnedAnalysis


class CorrTerms(LearnedAnalysis):
    """Construct the paper's corrected-ensemble-Kalman analysis map."""

    def __init__(self, state_dim, observation_dim, **settings):
        super().__init__(state_dim, observation_dim, architecture="CorrTerms", **settings)


def __getattr__(name):
    # These were public reexports before the standalone model class was added.
    # Returning the original functions preserves positional and keyword calls.
    if name in {"set_models", "_process_analysis_step"}:
        from psef.training import legacy

        return getattr(legacy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"set_models", "_process_analysis_step"})


__all__ = ["CorrTerms", "set_models", "_process_analysis_step"]
