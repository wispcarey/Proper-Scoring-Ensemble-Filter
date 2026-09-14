import pytest
import torch

from psef.losses import energy_score, scoring_loss
from psef.losses.scoring_rules import compute_es, compute_es_unbiased, compute_loss


@pytest.mark.parametrize(
    "loss_name,expected,gradient",
    [
        ("es", 1.5, [-0.25, -0.75]),
        ("es_unbiased", 1.0, [0.0, -1.0]),
        ("l2", 4.0, [-2.0, -2.0]),
        ("nl2", 4.0 / (9.0 + 1e-8), [-2.0 / (9.0 + 1e-8)] * 2),
    ],
)
def test_training_objectives_match_paper_values_and_gradients(loss_name, expected, gradient):
    ensemble = torch.tensor([[[0.0], [2.0]]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[3.0]], dtype=torch.float64)
    score = scoring_loss(ensemble, target, loss_name)
    torch.testing.assert_close(score, torch.tensor(expected, dtype=torch.float64))
    score.backward()
    torch.testing.assert_close(
        ensemble.grad, torch.tensor(gradient, dtype=torch.float64).reshape(1, 2, 1)
    )


def test_energy_score_batch_reductions_and_singleton():
    ensemble = torch.tensor([[[0.0, 0.0]], [[2.0, 3.0]]], requires_grad=True)
    target = torch.tensor([[3.0, 4.0], [2.0, 5.0]])
    torch.testing.assert_close(energy_score(ensemble, target, reduction="none"), torch.tensor([5.0, 2.0]))
    torch.testing.assert_close(energy_score(ensemble, target), torch.tensor(3.5))
    torch.testing.assert_close(energy_score(ensemble, target, reduction="sum"), torch.tensor(7.0))
    energy_score(ensemble, target).backward()
    assert torch.isfinite(ensemble.grad).all()
    with pytest.raises(ValueError, match="at least two"):
        energy_score(ensemble, target, unbiased=True)
    with pytest.raises(ValueError, match="at least two"):
        compute_es_unbiased(ensemble.unsqueeze(0), target.unsqueeze(0))


def test_circle_energy_score_respects_periodicity_and_chord_geometry():
    ensemble = torch.tensor([[[0.99], [0.03], [0.42]]], dtype=torch.float64, requires_grad=True)
    target = torch.tensor([[0.02]], dtype=torch.float64)
    embed = lambda x: torch.cat((torch.cos(2 * torch.pi * x), torch.sin(2 * torch.pi * x)), dim=-1)
    actual = energy_score(ensemble, target, geometry="circle")
    expected = energy_score(embed(ensemble), embed(target))
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        energy_score(ensemble + 3.0, target - 2.0, geometry="circle"), expected,
        atol=1e-12, rtol=1e-12,
    )
    assert torch.autograd.gradcheck(lambda x: energy_score(x, target, geometry="circle"), ensemble)


@pytest.mark.parametrize(
    "name",
    ["nes", "tnes", "rmse", "rmv", "ser", "ser_minus_1", "spread_error_ratio",
     "spread_error_ratio_minus_1", "rank_uniform_l1", "rank_uniform_l2", "rank_chi2",
     "vs", "variogram", "variogram_score", "unknown"],
)
def test_unpublished_training_objectives_are_rejected_even_for_empty_windows(name):
    ensemble = torch.zeros(1, 2, 1)
    target = torch.zeros(1, 1)
    with pytest.raises(ValueError, match="Unsupported training loss"):
        scoring_loss(ensemble, target, name)
    with pytest.raises(ValueError, match="Unsupported training loss"):
        compute_loss(ensemble.unsqueeze(0), target.unsqueeze(0), name, ignore_first=1)


def test_trajectory_mask_excludes_invalid_rows_from_loss_and_gradient():
    ensemble = torch.tensor([[[[0.0], [2.0]], [[float("nan")], [float("nan")]]]], requires_grad=True)
    target = torch.tensor([[[3.0], [float("nan")]]])
    score = compute_loss(ensemble, target, "es", valid_B_mask=torch.tensor([True, False]))
    torch.testing.assert_close(score, torch.tensor(1.5))
    score.backward()
    assert torch.isfinite(ensemble.grad).all()
    torch.testing.assert_close(ensemble.grad[0, 1], torch.zeros(2, 1))


def test_empty_ensemble_is_rejected():
    ensemble = torch.empty(1, 0, 1)
    target = torch.zeros(1, 1)
    with pytest.raises(ValueError, match="nonempty"):
        energy_score(ensemble, target)
    with pytest.raises(ValueError, match="at least one"):
        compute_es(ensemble.unsqueeze(0), target.unsqueeze(0))
