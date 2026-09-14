import unittest
from unittest import mock

import torch

import psef.filters.benchmark_analysis as benchmark


def dense_esrf_reference(ensemble, observation, operator, sigma):
    """Original symmetric ETKF eigendecomposition, retained as a test oracle."""
    n = ensemble.shape[1]
    n1 = max(n - 1.0, 1.0)
    anomalies, mean = benchmark.center_ensemble(ensemble)
    obs_anomalies, obs_mean = benchmark.center_ensemble(operator(ensemble))
    inv_variance = torch.as_tensor(sigma, dtype=ensemble.dtype).square().reciprocal()
    if inv_variance.ndim:
        inv_variance = inv_variance.reshape(-1, 1, 1)
    covariance = obs_anomalies @ obs_anomalies.transpose(-2, -1) * inv_variance
    covariance = covariance + n1 * torch.eye(n, dtype=ensemble.dtype)
    values, vectors = benchmark.robust_eigh(covariance)
    values = values.clamp(min=1e-9)
    inverse = (vectors * values.reciprocal().unsqueeze(-2)) @ vectors.transpose(-2, -1)
    transform = (vectors * values.rsqrt().unsqueeze(-2)) @ vectors.transpose(-2, -1) * n1**0.5
    if observation.ndim == 1:
        observation = observation.unsqueeze(0)
    weights = ((observation.unsqueeze(1) - obs_mean) @ obs_anomalies.transpose(-2, -1)) @ inverse * inv_variance
    return mean + weights @ anomalies + transform @ anomalies


class ScalarObservationESRFTests(unittest.TestCase):
    def test_matches_dense_symmetric_transform(self):
        for dtype in (torch.float32, torch.float64):
            for batch, n in ((1, 1), (1, 2), (3, 12), (2, 100)):
                for vector_sigma, broadcast_observation in ((False, False), (True, True)):
                    with self.subTest(dtype=dtype, batch=batch, n=n, vector_sigma=vector_sigma):
                        generator = torch.Generator().manual_seed(38)
                        ensemble = torch.randn(batch, n, 3, generator=generator, dtype=dtype)
                        observation = torch.randn(batch, 1, generator=generator, dtype=dtype)
                        if broadcast_observation:
                            observation = observation[0]
                        sigma = torch.linspace(0.2, 0.8, batch, dtype=dtype) if vector_sigma else 0.2
                        operator = lambda x: torch.cos(2 * torch.pi * x[..., :1])
                        expected = dense_esrf_reference(ensemble, observation, operator, sigma)
                        actual, gain = benchmark._esrf_analysis(ensemble, observation, operator, sigma)
                        self.assertIsNone(gain)
                        tolerance = 1e-5 if dtype == torch.float32 else 1e-11
                        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)

    def test_constant_observation_preserves_ensemble(self):
        ensemble = torch.randn(3, 21, 4, dtype=torch.float64)
        actual, _ = benchmark._esrf_analysis(
            ensemble, torch.ones(3, 1), lambda x: torch.zeros_like(x[..., :1]), 0.2
        )
        torch.testing.assert_close(actual, ensemble)

    def test_preserves_invalid_condition_cutoff(self):
        ensemble = torch.tensor([[[-1.0], [1.0]], [[-1.0], [1.0]], [[float('nan')], [1.0]]], dtype=torch.float64)
        sigma = torch.tensor([1.0, 1e-6, 1.0], dtype=torch.float64)
        observation = torch.zeros(3, 1, dtype=torch.float64)
        expected = dense_esrf_reference(ensemble, observation, lambda x: x, sigma)
        actual, _ = benchmark._esrf_analysis(ensemble, observation, lambda x: x, sigma)
        torch.testing.assert_close(actual, expected, equal_nan=True)
        self.assertTrue(torch.isfinite(actual[0]).all())
        self.assertTrue(torch.isnan(actual[1:]).all())

    def test_large_ensemble_avoids_dense_factorization(self):
        ensemble = torch.rand(64, 3000, 1)
        with mock.patch.object(benchmark, 'robust_eigh', side_effect=AssertionError('dense ESRF path')):
            actual, _ = benchmark._esrf_analysis(
                ensemble, torch.zeros(64, 1), lambda x: torch.cos(2 * torch.pi * x), 0.2
            )
        self.assertEqual(actual.shape, ensemble.shape)
        self.assertTrue(torch.isfinite(actual).all())

    def test_multiple_observations_keep_existing_dense_path(self):
        ensemble = torch.randn(2, 10, 3, dtype=torch.float64)
        observation = torch.zeros(2, 2, dtype=torch.float64)
        with mock.patch.object(benchmark, 'robust_eigh', wraps=benchmark.robust_eigh) as decomposition:
            actual, _ = benchmark._esrf_analysis(ensemble, observation, lambda x: x[..., :2], 0.2)
        decomposition.assert_called_once()
        expected = dense_esrf_reference(ensemble, observation, lambda x: x[..., :2], 0.2)
        torch.testing.assert_close(actual, expected)


if __name__ == '__main__':
    unittest.main()
