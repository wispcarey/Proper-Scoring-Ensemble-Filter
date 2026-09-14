# Compatibility with the original public version

The comparison baseline is GitHub `main` at
[`f7aafc00b15e11145d4fbceba5d57c6398d6fccc`](https://github.com/wispcarey/Proper-Scoring-Ensemble-Filter/commit/f7aafc00b15e11145d4fbceba5d57c6398d6fccc),
verified against the remote on 2026-09-14. This revision makes substantial changes
to documentation, artifact distribution, diagnostics, and the supported research
options. Compatibility focuses on constructing and using the paper's two learned
methods, training, and loading checkpoints. Evaluation helpers and obsolete
parameters may change when that simplifies the public code. Adopting
`LearnedAnalysis` is optional.

## Existing method calls

These imports and call conventions are retained:

```python
from config.cli import get_parameters
from psef.models.ete_lres import set_models
from psef.models.corr_terms import _process_analysis_step
from psef.training.checkpoints import load_checkpoint, save_checkpoint
from psef.losses import compute_loss

args = get_parameters()
model_list = set_models(args)
# model_list still contains the original five model components.
```

`psef.models.corr_terms.set_models` remains available as well. Model construction,
the analysis-update argument order, and the checkpoint helpers keep their original
signatures. The retained network definitions and parameter layouts match the
original public implementation. Existing five-component checkpoints for the
retained paper configurations do not need conversion when dimensions and model
settings match. Loading a missing checkpoint now raises an error instead of silently
continuing with an uninitialized model.

The command-line entry points (`train.py`, `finetune.py`, `evaluate.py`, and the
benchmark scripts) remain. `get_parameters().loss_type` remains a singleton list,
such as `["es"]`; direct trainers also accept the scalar `"es"`. Training selects
one objective; the configuration no longer exposes `loss_weights`.
Curated artifact profiles use a scalar loss name
as metadata; they are not serialized runtime argument objects.

`compute_loss` retains the ensemble, truth, loss, time-window, mask, exponent, and
reduction arguments. Its unused `normalize_val` and `additional_inputs` arguments
are removed; omit them if updating an older direct call. The new `dataset`
argument is keyword-only. Euclidean ES, L2, and NL2 retain their
ordinary multi-member values. Single-member empirical ES now returns its valid
member-to-truth distance; unbiased ES requires at least two members.

## Training accumulation

`--no_running_loss` is retained and remains the default. It collects the analysis
ensembles along a trajectory, computes the selected loss after the trajectory,
and performs one backward pass and optimizer update per batch.

`--running_loss` retains the ordinary alternative of accumulating the same
posterior objective step by step, with one backward pass and optimizer update per
batch. Both modes average over valid time/trajectory pairs and support
`--ignore_first` and `--detach_steps`. They do not select a different loss.
`--detach_steps 0` disables truncation; positive values set the TBPTT interval.

`--streaming_metrics` controls evaluation storage independently. If no evaluation
storage option is supplied, it follows the running-loss setting for compatibility
with original evaluation commands. The default therefore evaluates collected
trajectory ensembles. Changing evaluation storage does not change training.

## Diagnostics and benchmarks

- `compute_ensemble_rank_histogram` uses the revised component-wise calculation,
  with per-dimension counts and optional rank events for trajectory summaries.
  The old projected-rank algorithm and unused projection-count option are removed.
  `rank_projection_seed` still controls random tie-breaking.
- The filter dispatcher retains its argument order and public IEnKS iteration
  default of five. Experiment evaluation continues to pass its explicit iteration
  setting. Dynamics live in `psef.dynamics.lorenz63.L63` and
  `psef.dynamics.lorenz96.L96`, matching the data and checkpoint workflows.
  The duplicate demonstration dynamics formerly in `benchmark_analysis` are removed.
- Old linear sampling-diagnostic aliases, including `linear_uncertainty`, are
  accepted. They select the existing `linear_sampling_error` implementation.
- `partial_obs_operator` supports the built-in observation maps without the unused
  custom-module path argument. User observation callables can be supplied directly
  to `LearnedAnalysis`.
- The point-cloud plotter has no SWD arguments. Pass optional plotting settings,
  such as `plot_indices`, by keyword.

## Deliberate changes when comparing results

Do not assume that an unchanged command produces the old numerical scores:

| Change | Consequence for existing experiments |
| --- | --- |
| SED uses rooted energy distance and revised projection aggregation | Old and new SED values are not interchangeable; even the retained `mean_pf_crps` output names use the updated metric. |
| Doubling-angle ES/ED/SED use chord length on the unit circle | Scores and new ES training differ from scalar or torus-distance calculations. |
| BPF likelihood normalization and reference validation were corrected | New references use `pf_weight_version=2`; unversioned references require `--allow_legacy_pf_cache`. |
| Rank evaluation uses components and trajectory summaries | Its RHVar values and result fields differ from the old projected-rank implementation. |
| Shell templates use system-specific observation noise | Set `SIGMA_Y=1.0` explicitly when reproducing the original templates' hardcoded noise. Current L63 and doubling defaults are 2.0 and 0.2. |
| Observation noise no longer modifies an aliased truth tensor | Callers whose observation operator returns a view avoid unintended changes to training targets. |

Output records retain the `nn`, `test_results`, `sigma_y`, and `cp_load_path`
envelope, and checkpoint evaluation retains the `output_records_N*.pt` convention.
New metric and BPF metadata distinguish corrected results. Removed exploratory
diagnostic fields are not filled with invented values. Retain old result files
separately when comparing numerical definitions.

Unpublished losses, weighted/pre/post objective combinations, loss-specific
warm-up schedules, experimental architectures, and unrelated filters remain
unsupported. Scripts using those options need changes; restoring all research
options is outside the [public scope](public_scope.md). In particular, the former
epoch-dependent switch for gradient detachment is removed: the chosen TBPTT interval
now applies throughout training.
