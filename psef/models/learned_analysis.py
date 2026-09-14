"""Reusable particle analysis maps with the paper's checkpoint format."""

from types import SimpleNamespace
import math

import torch
from torch import nn


class LearnedAnalysis(nn.Module):
    """EtE-LRes or CorrTerms analysis, independent of a dynamical model.

    Forecasts have shape ``[batch, members, state_dim]`` and observations
    ``[batch, observation_dim]``. The observation callable acts on a complete
    forecast tensor and returns ``[batch, members, observation_dim]``.
    ``observation_noise`` is an isotropic Gaussian standard deviation (a
    scalar, or one scalar per batch member). CorrTerms samples centered
    observation perturbations with the experiment code's finite-ensemble
    variance correction, ``sqrt(N / (N - 1))``.

    ``geometry='circle'`` represents a scalar angle in turns, with period one;
    it wraps the analysis output into ``[0, 1)``. The neural state remains
    one-dimensional, matching the released doubling-angle checkpoints.

    Optional distance matrices enable CorrTerms' learned localization. Their
    shapes are ``[state_dim, observation_dim]`` and
    ``[observation_dim, observation_dim]``. Omit both for no localization.
    ``clamp`` optionally bounds each analysis coordinate before circle wrapping;
    the released experiment drivers use 60 (L63), 20 (L96), and 2 (doubling).
    """

    def __init__(
        self,
        state_dim,
        observation_dim,
        architecture="EtE-LRes",
        *,
        hidden_dim=64,
        st_output_dim=64,
        st_num_seeds=16,
        geometry="euclidean",
        state_observation_distances=None,
        observation_distances=None,
        localization_max=2.0,
        clamp=None,
    ):
        super().__init__()
        for name, value in (("state_dim", state_dim), ("observation_dim", observation_dim),
                            ("hidden_dim", hidden_dim), ("st_output_dim", st_output_dim),
                            ("st_num_seeds", st_num_seeds)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if architecture not in {"EtE-LRes", "CorrTerms"}:
            raise ValueError("architecture must be 'EtE-LRes' or 'CorrTerms'.")
        if hidden_dim % 8:
            raise ValueError("hidden_dim must be divisible by the eight attention heads.")
        if geometry not in {"euclidean", "circle"}:
            raise ValueError("geometry must be 'euclidean' or 'circle'.")
        if geometry == "circle" and state_dim != 1:
            raise ValueError("Circle states must have state_dim=1 and period one.")
        if (state_observation_distances is None) != (observation_distances is None):
            raise ValueError("Provide both localization distance matrices, or neither.")
        if not math.isfinite(float(localization_max)) or not float(localization_max) > 0:
            raise ValueError("localization_max must be positive.")
        if clamp is not None and (not math.isfinite(float(clamp)) or float(clamp) <= 0):
            raise ValueError("clamp must be a positive finite bound, or None.")
        lvy = lyy = distances = None
        if state_observation_distances is not None:
            if architecture != "CorrTerms":
                raise ValueError("Learned localization is a CorrTerms option.")
            lvy = torch.as_tensor(state_observation_distances, dtype=torch.float32, device="cpu").detach().clone()
            lyy = torch.as_tensor(observation_distances, dtype=torch.float32, device="cpu").detach().clone()
            if lvy.shape != (state_dim, observation_dim) or lyy.shape != (observation_dim, observation_dim):
                raise ValueError("Localization distance matrices have incompatible shapes.")
            if not (torch.isfinite(lvy).all() and torch.isfinite(lyy).all() and
                    (lvy >= 0).all() and (lyy >= 0).all()):
                raise ValueError("Localization distances must be finite and nonnegative.")
            distances = torch.unique(torch.cat((lvy.flatten(), lyy.flatten())))
        self.register_buffer("state_observation_distances", lvy)
        self.register_buffer("observation_distances", lyy)
        self.register_buffer("localization_distances", distances)
        self.state_dim = state_dim
        self.observation_dim = observation_dim
        self.architecture = architecture
        self.geometry = geometry
        self._settings = dict(
            v=architecture, ori_dim=state_dim, obs_dim=observation_dim,
            input_dim=state_dim + 2 * observation_dim + 2 * st_output_dim,
            local_input_dim=2 * st_output_dim, hidden_dim=hidden_dim,
            st_output_dim=st_output_dim, st_num_seeds=st_num_seeds,
            st_type="joint", unfreeze_WQ=False, use_data_parallel=False,
            no_localization=distances is None,
            num_dist=0 if distances is None else distances.numel(),
            correction_init="zero_output", infl_init="zero_output",
            localization_init="large_output", loc_max_val=float(localization_max),
            clamp=None if clamp is None else float(clamp), print_model_summary=False,
        )
        # Lazy imports keep the standalone architecture components importable
        # while the existing training module imports those same components.
        from psef.training.legacy import set_models

        self.components = nn.ModuleList(set_models(self._arguments(torch.device("cpu"))))

    def _arguments(self, device, observation_noise=1.0):
        return SimpleNamespace(
            **self._settings, device=device, sigma_y=observation_noise,
            Lvy=self.state_observation_distances, Lyy=self.observation_distances,
            diff_dist=self.localization_distances,
        )

    def forward(self, forecast, observation, observation_operator, observation_noise, *, generator=None):
        """Return an analysis ensemble of the same shape, device and dtype."""
        if forecast.ndim != 3 or forecast.shape[-1] != self.state_dim:
            raise ValueError("forecast must have shape [batch, members, state_dim].")
        batch_size, members, _ = forecast.shape
        if batch_size < 1 or members < 1:
            raise ValueError("forecast must have nonempty batch and member dimensions.")
        if self.architecture == "CorrTerms" and members < 2:
            raise ValueError("CorrTerms requires at least two ensemble members.")
        if observation.shape != (batch_size, self.observation_dim):
            raise ValueError("observation must have shape [batch, observation_dim].")
        parameter = next(self.parameters())
        if forecast.device != parameter.device or forecast.dtype != parameter.dtype:
            raise ValueError("Move the model and forecast to the same device and floating dtype with .to(...).")
        if observation.device != forecast.device or observation.dtype != forecast.dtype:
            raise ValueError("observation and forecast must have the same device and dtype.")
        if not callable(observation_operator):
            raise TypeError("observation_operator must be a callable on the complete ensemble.")
        noise = torch.as_tensor(observation_noise, device=forecast.device, dtype=forecast.dtype)
        if noise.ndim > 1 or (noise.ndim == 1 and noise.numel() != batch_size):
            raise ValueError("observation_noise must be scalar or have shape [batch].")
        if not torch.isfinite(noise).all() or (noise < 0).any():
            raise ValueError("observation_noise must be finite and nonnegative.")
        if self.architecture == "CorrTerms" and (noise <= 0).any():
            raise ValueError("CorrTerms requires a positive observation_noise.")
        if not torch.isfinite(forecast).all() or not torch.isfinite(observation).all():
            raise ValueError("forecast and observation must contain finite values.")
        forecast_observations = observation_operator(forecast)
        if forecast_observations.shape != (batch_size, members, self.observation_dim):
            raise ValueError("observation_operator must return [batch, members, observation_dim].")
        if forecast_observations.device != forecast.device or forecast_observations.dtype != forecast.dtype:
            raise ValueError("observation_operator must preserve device and floating dtype.")
        if not torch.isfinite(forecast_observations).all():
            raise ValueError("observation_operator returned nonfinite values.")
        innovation = observation.unsqueeze(1) - forecast_observations
        if self.architecture == "CorrTerms":
            perturbations = torch.randn(
                forecast_observations.shape, device=forecast.device,
                dtype=forecast.dtype, generator=generator,
            ) * (noise if noise.ndim == 0 else noise[:, None, None])
            from psef.utils.legacy import mean0

            innovation = innovation - mean0(perturbations)
        from psef.training.legacy import _process_analysis_step

        analysis, _ = _process_analysis_step(
            self._arguments(forecast.device, noise), self.components,
            forecast, forecast_observations, observation.unsqueeze(1), innovation,
            forecast.mean(dim=1, keepdim=True),
            forecast_observations.mean(dim=1, keepdim=True), sigma_y=noise,
        )
        return analysis.remainder(1.0) if self.geometry == "circle" else analysis

    def load_checkpoint(self, path):
        """Load released five-component checkpoints or a saved public state dict.

        Construction settings must match the checkpoint. Released settings are
        listed in ``experiments/checkpoints.json``. Loading is always strict.
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model_state_dict", checkpoint)
        if isinstance(state, list):
            if len(state) != len(self.components):
                raise ValueError("The checkpoint must contain five model components.")
            for module, weights in zip(self.components, state):
                module.load_state_dict({key.removeprefix("module."): value for key, value in weights.items()}, strict=True)
        else:
            self.load_state_dict(state, strict=True)
        return self

    @classmethod
    def from_checkpoint(cls, path, **settings):
        """Construct a model with explicit settings, load weights and set eval mode."""
        return cls(**settings).load_checkpoint(path).eval()


__all__ = ["LearnedAnalysis"]
