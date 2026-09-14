# Use PSEF with your own model and data

`LearnedAnalysis` implements the observation update. You provide a forecast ensemble, the current observation, and your observation operator. Your application controls the dynamics and data loading.

Existing users can continue using the original model helpers and CLI entry points; switching to this interface is optional. See [compatibility notes](compatibility.md).

## Tensor and noise conventions

| Input | Shape / meaning |
| --- | --- |
| `forecast` | Floating tensor `[B, N, D]`: batch, ensemble members, state dimension |
| `observation` | Floating tensor `[B, O]` |
| Observation operator | Callable mapping `[B, N, D]` to `[B, N, O]` |
| `observation_noise` | Positive standard deviation of independent Gaussian observation noise; scalar or `[B]` |
| Analysis output | `[B, N, D]`, on the input device |
| Training truth | `[B, D]` for `scoring_loss` |

Move the model and tensors to the same device and floating-point dtype. The public example uses float32 on CPU. CorrTerms uses perturbed observations; pass a device-matched `torch.Generator` when you need a dedicated random stream.

```python
from psef.models import LearnedAnalysis
from psef.losses import scoring_loss

model = LearnedAnalysis(
    state_dim=3, observation_dim=1, architecture="EtE-LRes",
    hidden_dim=64, st_output_dim=64, st_num_seeds=16,
)
# Use architecture="CorrTerms" for the learned EnKF correction model.
```

Both architectures use the joint Set Transformer encoder from the paper. `EtE-LRes` adds a learned residual to each forecast member; `CorrTerms` learns corrections to the ensemble Kalman update. `hidden_dim` sets the encoder width (a multiple of eight); the correction MLP widths follow the paper. Network settings must match when loading a checkpoint. An untrained model does not produce the learned results reported in the paper.

## Train on a sequence

For a sequence, alternate your forecast operator with the learned analysis. The following fragment assumes `initial_ensemble`, `observations`, and `truth_states` have already been loaded; sequence tensors put time first.

```python
import torch

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
model.train()
optimizer.zero_grad()
ensemble = initial_ensemble  # [B, N, D]
losses = []
for y, truth in zip(observations, truth_states):
    forecast = forecast_fn(ensemble)  # your dynamics, including process noise
    ensemble = model(forecast, y, observation_fn, observation_noise=0.2)
    losses.append(scoring_loss(ensemble, truth, loss="es"))
loss = torch.stack(losses).mean()
loss.backward()
optimizer.step()
```

This differentiates through the full sequence. The experiment trainer uses TBPTT: it detaches the carried analysis ensemble every `--detach_steps` steps, averages the chosen analysis loss over valid times and trajectories, and updates the optimizer once per trajectory batch. Detaching cuts gradient propagation across the boundary while preserving the forward ensemble values. Use a differentiable forecast operator when gradients should propagate through dynamics. At inference, use `model.eval()` together with `torch.no_grad()`.

The CLI retains `--no_running_loss` as its default: it collects posterior ensembles and evaluates the objective after the trajectory. `--running_loss` instead accumulates that same objective at each step; both modes perform one backward pass and optimizer update per batch. `--detach_steps 0` disables truncation in either mode.

The existing CLI trainers provide the included linear, doubling-angle, L63, and L96 data pipelines. To use a different system, start from the analysis API and supply your own forecast and trajectory batches. You do not need to imitate the filenames of the released datasets.

## Select the objective

The CLI selects a single objective with `--loss_type`; all four choices use the same analysis-ensemble training loop. `scoring_loss(analysis, truth, loss=...)` returns a scalar batch mean by default. `reduction="none"` returns one loss per trajectory in the batch.

| Name | Definition |
| --- | --- |
| `es` | Mean member-to-truth distance minus half the mean member-pair distance; pairwise coefficient `1/(2*N*N)` |
| `es_unbiased` | Appendix ES normalization with coefficient `1/(2*N*(N-1))`; requires `N >= 2` |
| `l2` | Squared Euclidean error of the ensemble mean, summed over state components |
| `nl2` | L2 divided by the squared truth norm plus `1e-8` |

The ES default exponent is one. `energy_score(analysis, truth)` is a convenience alias for ES. VS is available as `psef.losses.diagnostics.compute_variogram_score` for evaluation; it is not a training objective in this release.

For doubling-angle states represented in `[0, 1)`, construct the model with `state_dim=1, geometry="circle"` and use `scoring_loss(..., geometry="circle")`. The model keeps scalar-angle inputs and wraps its output modulo one. ES measures distances through the unit-circle embedding `(cos(2*pi*x), sin(2*pi*x))`, giving chord length `2*abs(sin(pi*(x-y)))`. L2 and NL2 retain the scalar ensemble-mean definitions used by the training code.

## Evaluation metrics

Training-objective selection does not disable evaluation metrics. Evaluation retains SED, FED, ES, VS, RHVar, relative improvement, and Gaussian W2 where applicable. SED and FED require a compatible BPF reference. `--streaming_metrics` computes evaluation metrics step by step to reduce ensemble storage; `--no_streaming_metrics` uses collected ensembles. These evaluation options do not change training. When neither is supplied, evaluation follows the running-loss setting for compatibility with old commands. The default (`--no_running_loss`) computes metrics from the collected trajectory ensembles.

## Use a benchmark on the same inputs

```python
from psef.filters.analysis import ensemble_kalman_filter_analysis
from psef.filters.stochastic_map_filter import stochastic_map_filter_analysis

with torch.no_grad():
    enkf, info = ensemble_kalman_filter_analysis(
        ensemble_f=forecast, observation_y=y,
        observation_operator_ens=observation_fn,
        sigma_y=0.2, sigma_v=0.0, method="EnKF-PertObs",
    )
    smf, info = stochastic_map_filter_analysis(
        forecast, y, observation_fn, sigma_y=0.2,
    )
```

SMF uses the separable order-2 map from the paper and fits a map during each analysis step. Inflation and localization have method-specific meanings; see [benchmark documentation](benchmarks.md) for the full interfaces and experiment settings. The runnable [CPU example](../examples/minimal_filter.py) demonstrates both calls.

## Use a released checkpoint

The easiest end-to-end entry point is `scripts/run_paper_evaluation.py`; it selects the network settings, observation map, noise, and data automatically from [checkpoints.json](../experiments/checkpoints.json). For direct analysis calls, use `LearnedAnalysis.from_checkpoint` with the matching dimensions, architecture, geometry, and network widths. For example, after extracting the L63 archive, the identity-observation EtE-LRes + ES checkpoint loads as follows:

```python
import json
from pathlib import Path
from psef.models import LearnedAnalysis

profiles = json.loads(Path("experiments/checkpoints.json").read_text())["checkpoints"]
profile = next(p for p in profiles if p["id"] == "lorenz63_identity_EtE-LRes_es")
model = LearnedAnalysis.from_checkpoint(
    profile["path"], state_dim=3, observation_dim=1,
    architecture="EtE-LRes", hidden_dim=64,
    st_output_dim=64, st_num_seeds=16, clamp=60.0,
)
# Use h(x) = x[..., :1] and observation_noise=2.0 for this checkpoint.
```

This loader sets evaluation mode. The generic API defaults to `clamp=None`; set it explicitly when matching the existing experiment driver, whose settings are 60 for L63, 20 for L96, and 2 for doubling angle. This controls componentwise clipping before circle wrapping. For other profiles, read their `evaluation_args` and dataset configuration to select matching widths, dimensions, and observation settings. Localized CorrTerms models also require the state-to-observation and observation-to-observation distance matrices used in the experiment; use the evaluation runner when you want those selected automatically.

Released checkpoints are tied to their training system and observation map. For a different system, train a new model with the same architecture. Generic PyTorch `model.state_dict()` and `model.load_state_dict()` can save and restore models trained through this API.
