"""Run one forecast/analysis/training step on CPU without downloads."""

import torch

from psef.filters.analysis import ensemble_kalman_filter_analysis
from psef.filters.stochastic_map_filter import stochastic_map_filter_analysis
from psef.losses import scoring_loss
from psef.models import LearnedAnalysis


def observe(state):
    return state[..., :1]


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    batch_size, ensemble_size, state_dim = 4, 20, 3
    transition = 0.9 * torch.eye(state_dim)
    initial = torch.randn(batch_size, ensemble_size, state_dim)
    forecast = initial @ transition.T + 0.1 * torch.randn_like(initial)
    truth = torch.randn(batch_size, state_dim) @ transition.T
    observation_noise = 0.2
    observation = observe(truth) + observation_noise * torch.randn(batch_size, 1)

    for architecture in ("EtE-LRes", "CorrTerms"):
        model = LearnedAnalysis(
            state_dim, 1, architecture=architecture,
            hidden_dim=16, st_output_dim=8, st_num_seeds=1,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.zero_grad()
        analysis = model(forecast, observation, observe, observation_noise)
        loss = scoring_loss(analysis, truth, loss="es")
        loss.backward()
        optimizer.step()
        print(f"{architecture}: analysis={tuple(analysis.shape)}, initial ES={loss.item():.6f}; training step completed")

    with torch.no_grad():
        enkf, _ = ensemble_kalman_filter_analysis(
            ensemble_f=forecast, observation_y=observation,
            observation_operator_ens=observe, sigma_y=observation_noise,
            sigma_v=0.0, method="EnKF-PertObs",
        )
        smf, _ = stochastic_map_filter_analysis(forecast, observation, observe, observation_noise)
        for name, analysis in (("EnKF", enkf), ("SMF", smf)):
            print(f"{name}: analysis={tuple(analysis.shape)}, ES={scoring_loss(analysis, truth).item():.6f}")


if __name__ == "__main__":
    main()
