import math
import unittest

import torch

from psef.losses.scoring_rules import (
    compute_ensemble_rank_histogram,
    summarize_rank_histogram_counts_by_trajectory,
)
from psef.training.legacy import (
    _accumulate_rank_histogram_events_,
    _add_rank_trajectory_summary_metrics,
)


class RankHistogramTrajectoryTest(unittest.TestCase):
    def test_rank_events_reconstruct_pooled_counts_from_same_tie_break(self):
        generator = torch.Generator().manual_seed(12)
        ensemble = torch.randn((3, 2, 3, 2), generator=generator)
        truth = ensemble[:, :, 1, :].clone()  # Exercise random tie-breaking.
        ensemble[1, 1, 0, 0] = float("nan")  # Complete-state mask drops this sample.

        default_stats = compute_ensemble_rank_histogram(
            ensemble,
            truth,
            tie_break="random",
            seed=4,
        )
        self.assertNotIn("ranks", default_stats)
        self.assertNotIn("trajectory_indices", default_stats)

        stats = compute_ensemble_rank_histogram(
            ensemble,
            truth,
            tie_break="random",
            seed=4,
            return_rank_events=True,
        )
        torch.testing.assert_close(stats["counts_by_dim"], default_stats["counts_by_dim"])
        torch.testing.assert_close(stats["sample_counts_by_dim"], default_stats["sample_counts_by_dim"])
        self.assertEqual(stats["freq_var"], default_stats["freq_var"])
        counts = torch.zeros((2, 2, 4), dtype=torch.int64)
        sample_counts = torch.zeros((2, 2), dtype=torch.int64)
        _accumulate_rank_histogram_events_(counts, sample_counts, stats)

        torch.testing.assert_close(counts.sum(dim=0), stats["counts_by_dim"])
        torch.testing.assert_close(sample_counts.sum(dim=0), stats["sample_counts_by_dim"])
        torch.testing.assert_close(sample_counts, torch.tensor([[3, 3], [2, 2]]))
        self.assertEqual(stats["ranks"].shape, (5, 2))
        self.assertEqual(stats["trajectory_indices"].tolist(), [0, 1, 0, 0, 1])

    def test_stepwise_and_full_midpoint_events_aggregate_identically(self):
        generator = torch.Generator().manual_seed(31)
        ensemble = torch.randn((4, 3, 5, 2), generator=generator)
        truth = torch.randn((4, 3, 2), generator=generator)
        ensemble[2:, 1] = float("nan")

        full_stats = compute_ensemble_rank_histogram(
            ensemble,
            truth,
            tie_break="midpoint",
            return_rank_events=True,
        )
        full_counts = torch.zeros((3, 2, 6), dtype=torch.int64)
        full_samples = torch.zeros((3, 2), dtype=torch.int64)
        _accumulate_rank_histogram_events_(full_counts, full_samples, full_stats)

        step_counts = torch.zeros_like(full_counts)
        step_samples = torch.zeros_like(full_samples)
        for step in range(ensemble.shape[0]):
            step_stats = compute_ensemble_rank_histogram(
                ensemble[step : step + 1],
                truth[step : step + 1],
                tie_break="midpoint",
                return_rank_events=True,
            )
            _accumulate_rank_histogram_events_(step_counts, step_samples, step_stats)

        torch.testing.assert_close(step_counts, full_counts)
        torch.testing.assert_close(step_samples, full_samples)
        torch.testing.assert_close(step_counts.sum(dim=0), full_stats["counts_by_dim"])
        torch.testing.assert_close(step_samples, torch.tensor([[4, 4], [2, 2], [4, 4]]))

    def test_exact_per_trajectory_rhvar_and_sample_std(self):
        counts = torch.tensor(
            [
                [[2, 0, 0], [0, 1, 1]],
                [[1, 1, 1], [1, 1, 1]],
            ],
            dtype=torch.int64,
        )
        sample_counts = torch.tensor([[2, 2], [3, 3]], dtype=torch.int64)

        stats = summarize_rank_histogram_counts_by_trajectory(counts, sample_counts)
        expected_raw = torch.tensor([5.0 / 36.0, 0.0])
        expected_times_samples = torch.tensor([5.0 / 18.0, 0.0])
        torch.testing.assert_close(stats["freq_var_by_traj"], expected_raw)
        torch.testing.assert_close(stats["total_samples_by_traj"], torch.tensor([2, 3]))
        torch.testing.assert_close(
            stats["freq_var_times_samples_by_traj"],
            expected_times_samples,
        )

        final_metrics = {}
        _add_rank_trajectory_summary_metrics(
            final_metrics,
            [counts[:1], counts[1:]],
            [sample_counts[:1], sample_counts[1:]],
            valid_B_mask=torch.tensor([True, True]),
        )

        self.assertEqual(final_metrics["rank_valid_traj_count"], 2)
        self.assertEqual(final_metrics["rank_total_samples_by_traj"], [2, 3])
        self.assertAlmostEqual(
            final_metrics["mean_rank_freq_var_times_samples"],
            expected_times_samples.mean().item(),
            places=7,
        )
        self.assertAlmostEqual(
            final_metrics["std_rank_freq_var_times_samples"],
            expected_times_samples.std().item(),
            places=7,
        )

    def test_metric_validity_mask_excludes_partial_trajectory(self):
        counts = torch.tensor(
            [
                [[2, 0, 0]],
                [[0, 0, 3]],
            ],
            dtype=torch.int64,
        )
        samples = torch.tensor([[2], [3]], dtype=torch.int64)
        final_metrics = {}

        _add_rank_trajectory_summary_metrics(
            final_metrics,
            [counts],
            [samples],
            valid_B_mask=torch.tensor([True, False]),
        )

        self.assertEqual(final_metrics["rank_valid_traj_count"], 1)
        self.assertTrue(math.isnan(final_metrics["rank_freq_var_by_traj"][1]))
        self.assertEqual(final_metrics["rank_total_samples_by_traj"], [2, 3])
        self.assertAlmostEqual(final_metrics["mean_rank_freq_var_times_samples"], 4.0 / 9.0)
        self.assertTrue(math.isnan(final_metrics["std_rank_freq_var_times_samples"]))


if __name__ == "__main__":
    unittest.main()
