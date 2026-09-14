import multiprocessing as mp
import os
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import torch

from grid_search_benchmark import (
    _build_run_paths,
    _make_search_grid_id,
    _select_best_combo,
    _upsert_csv_row,
)
from psef.filters.localization import dist2coeff, pairwise_distances


def _concurrent_csv_write(csv_path, row_index):
    _upsert_csv_row(
        csv_path,
        {
            "dataset": "concurrency-test",
            "method": "StochasticMap",
            "setting_id": f"setting-{row_index}",
            "value": row_index,
        },
    )
    return row_index


class BenchmarkGridConfigurationTest(unittest.TestCase):
    def test_grid_fingerprint_and_result_paths_change_with_search_grid(self):
        first_id = _make_search_grid_id([1.0], [None], None)
        second_id = _make_search_grid_id([1.0, 1.04], [None], None)
        self.assertNotEqual(first_id, second_id)

        signature = {
            "dataset": "lorenz63",
            "method": "StochasticMap",
            "N": 10,
            "sigma_y": 2.0,
            "obs_fn": "identity",
            "stochastic_map_order": 2,
            "stochastic_map_regularization": 0.0,
            "stochastic_map_width_scale": 2.0,
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            from unittest.mock import patch

            with patch("grid_search_benchmark.SAVE_ROOT", temporary_directory):
                paths = _build_run_paths(signature, "abc123")
                existing_method_paths = _build_run_paths(
                    {**signature, "method": "EnKF"}, "abc123"
                )
        self.assertIn("sidabc123", os.path.basename(paths["results_pt_path"]))
        self.assertNotIn(
            "sidabc123", os.path.basename(existing_method_paths["results_pt_path"])
        )

    def test_selection_rejects_partial_or_low_validity_seed_results(self):
        def combo(score, valid_percents):
            return {
                "aggregated_metrics": {"mean_res1_traj": score},
                "seed_runs": [
                    {
                        "grid_seed": 42 + index,
                        "metrics": {
                            "mean_res1_traj": score,
                            "no_nan_percent": valid_percent,
                        },
                    }
                    for index, valid_percent in enumerate(valid_percents)
                ],
            }

        deceptively_low = combo(0.1, [12.5, 12.5, 12.5, 12.5])
        eligible = combo(0.4, [100.0, 96.0, 92.0, 90.0])
        partial = combo(0.2, [100.0, 100.0, 100.0])
        best, score = _select_best_combo(
            [deceptively_low, partial, eligible],
            "mean_res1_traj",
            expected_seed_runs=4,
            min_valid_percent=90.0,
        )

        self.assertIs(best, eligible)
        self.assertEqual(score, 0.4)
        self.assertFalse(deceptively_low["selection_eligible"])
        self.assertFalse(partial["selection_eligible"])

    def test_l96_localization_uses_periodic_distance_and_preserves_dtype(self):
        distance = pairwise_distances(
            torch.tensor([[0.0]], dtype=torch.float64),
            torch.tensor([[36.0]], dtype=torch.float64),
            domain=torch.tensor([40.0], dtype=torch.float64),
        )
        self.assertAlmostEqual(float(distance.item()), 4.0)
        coefficient = dist2coeff(distance, radius=2.0, tag="GC")
        self.assertEqual(coefficient.dtype, torch.float64)
        self.assertGreaterEqual(float(coefficient.item()), 0.0)


class ConcurrentGridCSVTest(unittest.TestCase):
    def test_parallel_upserts_keep_every_setting(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = os.path.join(temporary_directory, "grid.csv")
            with ProcessPoolExecutor(
                max_workers=4,
                mp_context=mp.get_context("spawn"),
            ) as executor:
                written = list(
                    executor.map(
                        _concurrent_csv_write,
                        [csv_path] * 12,
                        range(12),
                    )
                )

            self.assertEqual(written, list(range(12)))
            dataframe = pd.read_csv(csv_path)
            self.assertEqual(len(dataframe), 12)
            self.assertEqual(
                set(dataframe["setting_id"]),
                {f"setting-{index}" for index in range(12)},
            )
            self.assertFalse(
                any(name.endswith(".tmp") for name in os.listdir(temporary_directory))
            )


if __name__ == "__main__":
    unittest.main()
