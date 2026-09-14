import math
import unittest
from types import SimpleNamespace

import torch

from psef.losses.scoring_rules import (
    compute_biased_energy_distance, compute_quantile_crps_1d,
    compute_circle_energy_distance, compute_es, compute_es_unbiased,
    compute_loss, unit_circle_embedding,
)
from psef.training.legacy import (
    _add_pf_energy_distance_summary_metrics,
    _compute_pf_subsample_energy_distance_groups_step,
    _compute_pf_subsample_energy_distance_step,
    _resolve_pf_energy_distance_groups,
    _energy_score_reference_norm,
)


def _direct_biased_energy_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    n = x.shape[1]
    m = y.shape[1]
    return (
        torch.cdist(x, y).sum(dim=(1, 2)) / (n * m)
        - torch.cdist(x, x).sum(dim=(1, 2)) / (2 * n * n)
        - torch.cdist(y, y).sum(dim=(1, 2)) / (2 * m * m)
    )


class BiasedEnergyDistanceTest(unittest.TestCase):
    def test_relative_es_circle_reference_has_unit_norm(self):
        angles = torch.tensor([[[0.0], [0.99]], [[1.0], [-4.25]]], dtype=torch.float64)
        norms = _energy_score_reference_norm(angles, dataset="doubling1d")
        torch.testing.assert_close(norms, torch.ones((2, 2), dtype=torch.float64))
        torch.testing.assert_close(_energy_score_reference_norm(angles), angles[..., 0].abs())

    def test_chord_distance_separates_geodesic_counterexample(self):
        mu = torch.tensor([[[0.0], [0.5]]], dtype=torch.float64)
        nu = torch.tensor([[[0.25], [0.75]]], dtype=torch.float64)

        def arc(x, y):
            delta = (x.unsqueeze(-2) - y.unsqueeze(-3)).abs().squeeze(-1)
            return torch.minimum(delta, 1.0 - delta).mean(dim=(-2, -1))

        torch.testing.assert_close(2 * arc(mu, nu) - arc(mu, mu) - arc(nu, nu), torch.zeros(1, dtype=torch.float64))
        expected = torch.tensor([math.sqrt(2 * math.sqrt(2) - 2)], dtype=torch.float64)
        actual = compute_circle_energy_distance(mu, nu)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        quantile_ed = compute_quantile_crps_1d(
            mu[..., 0], nu[..., 0], torch.tensor([0.25, 0.75]), geometry="circle",
        )
        torch.testing.assert_close(quantile_ed, expected.float())

    def test_sorted_chord_formula_matches_weighted_embedding_and_integer_shifts(self):
        generator = torch.Generator().manual_seed(812)
        x = torch.rand((3, 31, 1), generator=generator, dtype=torch.float64)
        y = torch.rand((3, 47, 1), generator=generator, dtype=torch.float64)
        weights = torch.rand((3, 47), generator=generator, dtype=torch.float64)
        weights /= weights.sum(dim=-1, keepdim=True)
        ex, ey = unit_circle_embedding(x), unit_circle_embedding(y)
        xy = (torch.cdist(ex, ey, compute_mode="donot_use_mm_for_euclid_dist").mean(dim=1) * weights).sum(dim=-1)
        xx = torch.cdist(ex, ex, compute_mode="donot_use_mm_for_euclid_dist").mean(dim=(1, 2))
        yy = (torch.cdist(ey, ey, compute_mode="donot_use_mm_for_euclid_dist") * weights.unsqueeze(-1) * weights.unsqueeze(-2)).sum(dim=(1, 2))
        expected = (2 * xy - xx - yy).sqrt()
        actual = compute_circle_energy_distance(x, y, weights)
        shifted = compute_circle_energy_distance(x + torch.arange(31).view(1, 31, 1), y - 5, weights)
        torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(shifted, expected, atol=2e-12, rtol=2e-12)

    def test_circle_biased_and_unbiased_es_match_embedding_and_gradients(self):
        x = torch.tensor([[[[0.98], [0.04], [0.31], [0.52]]]], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[[0.01]]], dtype=torch.float64)
        for score, name in ((compute_es, "es"), (compute_es_unbiased, "es_unbiased")):
            actual = score(x, y, geometry="circle")
            expected = score(unit_circle_embedding(x), unit_circle_embedding(y))
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            actual_grad = torch.autograd.grad(actual.sum(), x, retain_graph=True)[0]
            expected_grad = torch.autograd.grad(expected.sum(), x, retain_graph=True)[0]
            torch.testing.assert_close(actual_grad, expected_grad, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(compute_loss(x, y, name, dataset="doubling1d"), expected.mean())

    def test_chord_quantiles_respect_seam_and_invalid_rows(self):
        actual = compute_quantile_crps_1d(
            torch.tensor([[0.99, 0.99], [float("nan"), 0.5]]),
            torch.tensor([[0.01, 0.01], [0.5, 0.5]]),
            torch.tensor([0.25, 0.75]), geometry="circle",
        )
        self.assertAlmostEqual(actual[0].item(), math.sqrt(4 * math.sin(math.pi * 0.02)), places=6)
        self.assertTrue(torch.isnan(actual[1]))

    def test_matches_direct_formula_for_unequal_sample_sizes(self):
        generator = torch.Generator().manual_seed(7)
        x = torch.randn((3, 5, 2), generator=generator)
        y = torch.randn((3, 8, 2), generator=generator)

        actual = compute_biased_energy_distance(x, y, pair_chunk_size=2)
        expected = torch.sqrt(2.0 * _direct_biased_energy_distance(x, y))

        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_is_zero_for_identical_empirical_samples(self):
        samples = torch.tensor(
            [
                [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]],
                [[-1.0, 3.0], [2.0, 1.0], [4.0, -2.0]],
            ]
        )

        actual = compute_biased_energy_distance(samples, samples, pair_chunk_size=1)

        torch.testing.assert_close(actual, torch.zeros(2), rtol=0.0, atol=1e-6)

    def test_uses_v_statistic_self_normalization(self):
        x = torch.tensor([[[0.0], [2.0]]])
        y = torch.tensor([[[1.0]]])

        # The biased divergence is 0.5, so rooted ED=sqrt(2*0.5)=1.
        actual = compute_biased_energy_distance(x, y)

        torch.testing.assert_close(actual, torch.tensor([1.0]))

    def test_quantile_metric_restores_rooted_energy_distance(self):
        ensemble = torch.tensor([[0.0]])
        truth_quantiles = torch.tensor([[1.0, 1.0, 1.0]])
        quantile_probs = torch.tensor([0.0, 0.5, 1.0])

        actual = compute_quantile_crps_1d(ensemble, truth_quantiles, quantile_probs)

        torch.testing.assert_close(actual, torch.tensor([math.sqrt(2.0)]))

    def test_doubling_angle_uses_unit_circle_across_periodic_seam(self):
        ensemble = torch.tensor([[[0.99]]])
        post_subsamples = torch.zeros((1, 1, 4, 1, 1), dtype=torch.float32)
        post_subsamples[0, 0, 0, 0, 0] = 0.01

        actual = _compute_pf_subsample_energy_distance_step(
            ensemble,
            {"post_subsamples": post_subsamples},
            step_idx=0,
            group_idx=0,
            dataset="doubling1d",
        )

        chord_distance = 2.0 * math.sin(math.pi * 0.02)
        expected_energy_distance = math.sqrt(2.0 * chord_distance)
        torch.testing.assert_close(
            actual,
            torch.tensor([expected_energy_distance], dtype=torch.float32),
            rtol=1e-5,
            atol=1e-6,
        )
        self.assertLess(float(actual.item()), 0.6)

    def test_missing_subsample_key_skips_optional_metric(self):
        ensemble = torch.zeros((2, 3, 1))
        self.assertIsNone(
            _compute_pf_subsample_energy_distance_step(
                ensemble,
                {},
                step_idx=0,
            )
        )

    def test_l63_selects_and_computes_all_four_groups(self):
        post_subsamples = torch.tensor(
            [[[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]]], dtype=torch.float32
        )
        cache = [{"post_subsamples": post_subsamples}]
        args = SimpleNamespace(dataset="lorenz63", pf_energy_distance_subsample_group=2)

        groups = _resolve_pf_energy_distance_groups(cache, args)
        actual = _compute_pf_subsample_energy_distance_groups_step(
            ens_step=torch.zeros((1, 1, 1)),
            pf_entry=cache[0],
            step_idx=0,
            group_indices=groups,
            dataset="lorenz63",
        )

        self.assertEqual(groups, (0, 1, 2, 3))
        expected = torch.sqrt(2.0 * torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
        torch.testing.assert_close(actual, expected)

    def test_four_group_summary_uses_group_mean_std_and_se(self):
        final_metrics = {}
        trajectory_group_values = torch.tensor(
            [
                [1.0, 2.0, 3.0, 4.0],
                [3.0, 4.0, 5.0, 6.0],
            ]
        )

        _add_pf_energy_distance_summary_metrics(
            final_metrics=final_metrics,
            all_results={"pf_energy_distance": trajectory_group_values},
            valid_B_mask=torch.tensor([True, True]),
            enabled=True,
            group_indices=(0, 1, 2, 3),
        )

        self.assertEqual(final_metrics["mean_pf_energy_distance_by_group"], [2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(final_metrics["mean_pf_energy_distance"], 3.5)
        expected_group_std = math.sqrt(5.0 / 3.0)
        self.assertAlmostEqual(final_metrics["std_pf_energy_distance"], expected_group_std)
        self.assertAlmostEqual(final_metrics["se_pf_energy_distance"], expected_group_std / 2.0)
        self.assertAlmostEqual(final_metrics["mean_pf_energy_distance_traj"], 3.5)
        self.assertAlmostEqual(final_metrics["std_pf_energy_distance_traj"], math.sqrt(2.0))
        self.assertEqual(final_metrics["pf_energy_distance_valid_trajectories"], 2)
        self.assertEqual(final_metrics["pf_energy_distance_num_groups"], 4)
        self.assertIsNone(final_metrics["pf_energy_distance_subsample_group"])

    def test_trajectory_fed_requires_all_groups_to_be_finite(self):
        final_metrics = {}
        trajectory_group_values = torch.tensor(
            [
                [1.0, 2.0, float("nan"), 4.0],
                [3.0, 4.0, 5.0, 6.0],
            ]
        )

        _add_pf_energy_distance_summary_metrics(
            final_metrics=final_metrics,
            all_results={"pf_energy_distance": trajectory_group_values},
            valid_B_mask=torch.tensor([True, True]),
            enabled=True,
            group_indices=(0, 1, 2, 3),
        )

        self.assertEqual(final_metrics["pf_energy_distance_valid_trajectories"], 1)
        self.assertAlmostEqual(final_metrics["mean_pf_energy_distance_traj"], 4.5)
        self.assertTrue(math.isnan(final_metrics["std_pf_energy_distance_traj"]))

    def test_non_l63_keeps_selected_single_group(self):
        cache = [{"post_subsamples": torch.zeros((1, 1, 4, 1, 1))}]
        args = SimpleNamespace(dataset="doubling1d", pf_energy_distance_subsample_group=2)

        self.assertEqual(_resolve_pf_energy_distance_groups(cache, args), (2,))


if __name__ == "__main__":
    unittest.main()
