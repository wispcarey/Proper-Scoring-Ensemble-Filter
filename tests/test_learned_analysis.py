"""The public analysis API works without trajectories or released artifacts."""

import pytest
import torch

from psef.models import LearnedAnalysis


def make_model(architecture, **kwargs):
    return LearnedAnalysis(3, 2, architecture, hidden_dim=8, st_output_dim=4, st_num_seeds=1, **kwargs)


@pytest.mark.parametrize("architecture", ["EtE-LRes", "CorrTerms"])
def test_forward_backward_and_variable_ensemble_size(architecture):
    model = make_model(architecture)
    for members in (3, 7):
        forecast = torch.randn(2, members, 3, requires_grad=True)
        observation = torch.randn(2, 2)
        analysis = model(forecast, observation, lambda x: x[..., :2], 0.5)
        assert analysis.shape == forecast.shape
        loss = (analysis - 0.25).square().mean()
        model.zero_grad()
        loss.backward()
        assert torch.isfinite(forecast.grad).all()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        assert any(torch.count_nonzero(grad) for grad in grads)


def test_zero_corrections_match_perturbed_observation_enkf():
    model = make_model("CorrTerms").double()
    forecast = torch.tensor([[[0., 1., 2.], [2., 1., 0.], [1., 3., 2.]]], dtype=torch.float64)
    observation = torch.tensor([[0.2, 0.4]], dtype=torch.float64)
    predicted = forecast[..., :2]
    noise = 0.6 * torch.randn(predicted.shape, dtype=forecast.dtype, generator=torch.Generator().manual_seed(5))
    noise -= noise.mean(dim=1, keepdim=True)
    noise *= torch.sqrt(torch.tensor(forecast.shape[1] / (forecast.shape[1] - 1)))
    x_anomalies = forecast - forecast.mean(dim=1, keepdim=True)
    y_anomalies = predicted - predicted.mean(dim=1, keepdim=True)
    cross = x_anomalies.transpose(1, 2) @ y_anomalies
    innovation_covariance = y_anomalies.transpose(1, 2) @ y_anomalies + 2 * 0.6**2 * torch.eye(2)
    gain = cross @ torch.linalg.inv(innovation_covariance)
    expected = forecast + (observation[:, None, :] - predicted - noise) @ gain.transpose(1, 2)
    actual = model(forecast, observation, lambda x: x[..., :2], 0.6, generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(actual, expected)


def test_residual_initialization_and_circle_output():
    model = LearnedAnalysis(1, 1, geometry="circle", hidden_dim=8, st_output_dim=4, st_num_seeds=1)
    forecast = torch.tensor([[[-0.1], [0.2], [1.3]]])
    analysis = model(forecast, torch.tensor([[0.]]), lambda x: torch.cos(2 * torch.pi * x), 0.2)
    torch.testing.assert_close(analysis, forecast.remainder(1.0))


@pytest.mark.parametrize("architecture", ["EtE-LRes", "CorrTerms"])
def test_load_legacy_and_public_checkpoint(tmp_path, architecture):
    model = make_model(architecture)
    # Include trained, nonzero corrections so this checks the learned weights.
    with torch.no_grad():
        model.components[0].model[-1].weight.fill_(0.02)
    forecast = torch.randn(1, 4, 3)
    observation = torch.randn(1, 2)
    def evaluate(model):
        return model(forecast, observation, lambda x: x[..., :2], 0.5,
                     generator=torch.Generator().manual_seed(7))
    expected = evaluate(model)
    for kind, state in (
        ("legacy", {"model_state_dict": [m.state_dict() for m in model.components]}),
        ("public", model.state_dict()),
    ):
        path = tmp_path / f"{kind}.pth"
        torch.save(state, path)
        restored = LearnedAnalysis.from_checkpoint(
            path, state_dim=3, observation_dim=2, architecture=architecture,
            hidden_dim=8, st_output_dim=4, st_num_seeds=1,
        )
        assert not restored.training
        torch.testing.assert_close(evaluate(restored), expected)


def test_localization_buffers_move_with_model_and_have_gradients():
    state_coords = torch.arange(3.)
    obs_coords = torch.arange(2.)
    model = make_model(
        "CorrTerms",
        state_observation_distances=(state_coords[:, None] - obs_coords[None, :]).abs(),
        observation_distances=(obs_coords[:, None] - obs_coords[None, :]).abs(),
    ).double()
    forecast = torch.randn(2, 5, 3, dtype=torch.float64)
    observation = torch.randn(2, 2, dtype=torch.float64)
    analysis = model(forecast, observation, lambda x: x[..., :2], torch.tensor([0.3, 0.7]))
    analysis.square().mean().backward()
    assert model.state_observation_distances.dtype == torch.float64
    assert torch.isfinite(model.components[2].model[-1].weight.grad).all()


def test_reject_incompatible_observation_shape_and_noise():
    model = make_model("CorrTerms")
    forecast = torch.randn(2, 4, 3)
    observation = torch.randn(2, 2)
    with pytest.raises(ValueError, match="observation_operator must return"):
        model(forecast, observation, lambda x: x[..., :1], 0.3)
    with pytest.raises(ValueError, match="positive observation_noise"):
        model(forecast, observation, lambda x: x[..., :2], 0.0)
