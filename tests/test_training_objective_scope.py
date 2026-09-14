"""Behavioral checks for the posterior-only training path and its TBPTT boundary."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import psef.training.legacy as training


class ResidualShift(torch.nn.Module):
    """A one-parameter analysis map with an analytically tractable trajectory."""

    def __init__(self):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, forecast):
        return forecast + self.shift


def _training_case(trainer_name, *, loss="l2", detach_steps=0, ignore_first=0,
                   invalid_batch=None, running_loss=None, initial_truth=0.0,
                   ensemble_spread=0.0, inspect_calls=False, loss_weights=None):
    args = SimpleNamespace(
        dataset="linear", device=torch.device("cpu"), N=3, ori_dim=1, obs_dim=1,
        sigma_ens=0.0, sigma_y=0.2, train_steps=3, loss_type=loss, es_p=1,
        ignore_first=ignore_first, detach_steps=detach_steps, print_batch=100,
        precision="fp32", grad_clip_norm=float("inf"),
    )
    if running_loss is not None:
        args.running_loss = running_loss
    if loss_weights is not None:
        args.loss_weights = loss_weights
    model = ResidualShift()
    models = [model, *(torch.nn.Identity() for _ in range(4))]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    # Both batches have truth zero. The forecast doubles the preceding
    # analysis, producing posterior states theta and 3*theta in two steps.
    if trainer_name == "train_model":
        trajectory = (torch.tensor([1.0, 2.0, 4.0]) * initial_truth).view(3, 1, 1).repeat(1, 2, 1)
        loader = [trajectory]
        original_trajectory = trajectory.clone()
    else:
        loader = [{
            "m": torch.full((2, 1), initial_truth), "A": torch.full((2, 1, 1), 2.0),
            "C": torch.zeros(2, 1, 1), "H": torch.ones(2, 1, 1),
            "sigma_v": torch.zeros(2), "sigma_y": torch.full((2,), 0.2),
        }]

    analysis_calls = 0

    def analysis(_args, model_list, forecast, *_positional, **_keywords):
        nonlocal analysis_calls
        analysis_calls += 1
        posterior = model_list[0](forecast)
        posterior = posterior + ensemble_spread * torch.tensor([-1.0, 0.0, 1.0]).view(1, 3, 1)
        if invalid_batch is not None and (invalid_batch != "second_last" or analysis_calls == 2):
            mask = torch.tensor([invalid_batch == "all", True]).view(2, 1, 1)
            posterior = torch.where(mask, torch.full_like(posterior, float("nan")), posterior)
        return posterior, None

    with torch.random.fork_rng(devices=[]), ExitStack() as patches:
        torch.manual_seed(31)
        loss_calls = patches.enter_context(mock.patch.object(training, "compute_loss", wraps=training.compute_loss))
        batch_updates = patches.enter_context(mock.patch.object(training, "_backward_and_step", wraps=training._backward_and_step))
        patches.enter_context(mock.patch.object(training, "_process_analysis_step", side_effect=analysis))
        if trainer_name == "train_model":
            patches.enter_context(mock.patch.object(training, "_get_forward_fun", return_value=None))
            patches.enter_context(mock.patch.object(
                training, "_forecast_ensemble", side_effect=lambda _args, ensemble, *_: 2 * ensemble,
            ))
            result = training.train_model(
                100_001, loader, models, optimizer, scheduler, args,
                H_info=(lambda state: state[..., :1], None),
            )
        else:
            result = training.train_model_v2(100_001, loader, models, optimizer, scheduler, args)
    if trainer_name == "train_model":
        # A slice-based observation operator aliases its input. Adding
        # measurement noise must not mutate the trajectory used as truth.
        torch.testing.assert_close(loader[0], original_trajectory)
    if inspect_calls:
        return result, model.shift, loss_calls.call_count, batch_updates.call_count
    return result, model.shift


@pytest.mark.parametrize("trainer", ["train_model", "train_model_v2"])
@pytest.mark.parametrize("running_loss", [False, True])
@pytest.mark.parametrize(
    "loss,detach_steps,expected_loss,expected_gradient",
    [("l2", 0, 5.0, 10.0), ("l2", 1, 5.0, 4.0),
     ("es", 0, 2.0, 2.0), ("es", 1, 2.0, 1.0)],
)
def test_trainers_optimize_only_posterior_truth_and_preserve_tbptt(
    trainer, running_loss, loss, detach_steps, expected_loss, expected_gradient,
):
    # Nonzero observation noise also distinguishes truth scoring from
    # accidentally scoring the noisy measurements.
    result, parameter = _training_case(trainer, loss=loss, detach_steps=detach_steps, running_loss=running_loss)
    assert result == pytest.approx(expected_loss)
    assert parameter.item() == pytest.approx(1.0 - 0.01 * expected_gradient)
    assert parameter.grad.item() == pytest.approx(expected_gradient)


@pytest.mark.parametrize("trainer", ["train_model", "train_model_v2"])
@pytest.mark.parametrize("running_loss", [False, True])
def test_training_ignores_requested_initial_steps_without_scoring_forecasts(trainer, running_loss):
    result, parameter, loss_calls, updates = _training_case(
        trainer, ignore_first=1, detach_steps=1, running_loss=running_loss, inspect_calls=True,
    )
    assert result == pytest.approx(9.0)
    assert parameter.item() == pytest.approx(0.94)
    assert loss_calls == updates == 1


@pytest.mark.parametrize("trainer", ["train_model", "train_model_v2"])
@pytest.mark.parametrize("running_loss", [False, True])
def test_invalid_trajectory_does_not_change_valid_loss_or_gradient(trainer, running_loss):
    result, parameter = _training_case(trainer, invalid_batch="second", detach_steps=1, running_loss=running_loss)
    assert result == pytest.approx(5.0)
    assert parameter.item() == pytest.approx(0.96)
    assert torch.isfinite(parameter.grad)


@pytest.mark.parametrize("trainer", ["train_model", "train_model_v2"])
@pytest.mark.parametrize("running_loss", [False, True])
def test_all_invalid_trajectories_skip_optimizer_update(trainer, running_loss):
    result, parameter, loss_calls, updates = _training_case(
        trainer, invalid_batch="all", running_loss=running_loss, inspect_calls=True,
    )
    assert torch.isnan(torch.tensor(result))
    assert parameter.item() == 1.0
    assert parameter.grad is None
    assert loss_calls == updates == 0


@pytest.mark.parametrize("trainer", ["train_model", "train_model_v2"])
@pytest.mark.parametrize("loss", ["pre_es", "post_es", "es,nl2", ["es", "nl2"]])
def test_direct_trainers_reject_alternate_or_composite_objectives(trainer, loss):
    with pytest.raises(ValueError):
        _training_case(trainer, loss=loss)


@pytest.mark.parametrize("trainer", ["train_model", "train_model_v2"])
@pytest.mark.parametrize("loss,expected", [("l2", 11 / 3), ("nl2", 17 / 48), ("es", 40 / 27), ("es_unbiased", 25 / 18)])
def test_accumulation_modes_agree_and_weight_valid_samples_instead_of_steps(trainer, loss, expected):
    runs = [
        _training_case(
            trainer, loss=loss, detach_steps=1, running_loss=running,
            initial_truth=1.0, ensemble_spread=0.25, invalid_batch="second_last",
            inspect_calls=True,
        )
        for running in (False, True)
    ]
    trajectory_loss, trajectory_parameter, trajectory_calls, trajectory_updates = runs[0]
    step_loss, step_parameter, step_calls, step_updates = runs[1]
    assert trajectory_loss == pytest.approx(expected)
    assert step_loss == pytest.approx(expected)
    torch.testing.assert_close(step_parameter, trajectory_parameter)
    torch.testing.assert_close(step_parameter.grad, trajectory_parameter.grad)
    assert trajectory_calls == 1
    assert step_calls == 2
    assert trajectory_updates == step_updates == 1


@pytest.mark.parametrize("trainer", ["train_model", "train_model_v2"])
@pytest.mark.parametrize("loss", [["l2"], ("l2",)])
def test_original_singleton_loss_containers_use_default_trajectory_mode(trainer, loss):
    result, _, calls, updates = _training_case(trainer, loss=loss, inspect_calls=True)
    assert result == pytest.approx(5.0)
    assert calls == updates == 1


@pytest.mark.parametrize("trainer", ["train_model", "train_model_v2"])
@pytest.mark.parametrize("weights", [[0.5], [1.0, 1.0]])
def test_nonunit_legacy_weights_are_not_silently_ignored(trainer, weights):
    with pytest.raises(ValueError, match="loss_weights"):
        _training_case(trainer, loss_weights=weights)


@pytest.mark.parametrize("trainer", ["train_model", "train_model_v2"])
@pytest.mark.parametrize("weights", [[1.0], (1.0,)])
def test_unit_legacy_weights_keep_the_single_objective(trainer, weights):
    result, _ = _training_case(trainer, loss_weights=weights)
    assert result == pytest.approx(5.0)
