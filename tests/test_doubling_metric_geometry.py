import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

import psef.training.legacy as ttu
from psef.losses.scoring_rules import (
    compute_variogram_score,
)


def _circle_embed(values: torch.Tensor) -> torch.Tensor:
    angles = 2.0 * math.pi * torch.remainder(values, 1.0)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


def _doubling_classic_args(streaming_metrics: bool) -> SimpleNamespace:
    observation_indices = torch.tensor([0])
    return SimpleNamespace(
        dataset="doubling1d",
        v="StochasticMap",
        device=torch.device("cpu"),
        N=4,
        ori_dim=1,
        obs_dim=1,
        obs_inds=observation_indices,
        obs_coord_inds=observation_indices,
        obs_has_direct_locs=True,
        sigma_y=0.2,
        sigma_v=0.0,
        sigma_ens=0.1,
        stochastic_map_order=2,
        dt=1.0,
        dt_iter=1,
        no_localization=False,
        pf_verification=False,
        streaming_metrics=streaming_metrics,
        save_test_figures=False,
        test_plot_index=[0],
        test_init_mode="standard",
        test_init_seed=17,
        seed="42",
        test_random_seed=11,
        rank_projection_seed=5,
        rank_tie_break="midpoint",
        disable_tqdm=True,
        vs_p=1.0,
        clamp=60.0,
    )


class DoublingMetricGeometryTest(unittest.TestCase):
    def test_pf_quantile_chord_distance_agrees_in_step_and_trajectory_paths(self):
        ensemble = torch.tensor([[[[0.0], [0.5]]], [[[0.0], [0.5]]]])
        pf_entry = {
            "quantile_probs": torch.tensor([0.25, 0.75]),
            "post_quantiles": torch.tensor([[[[0.25, 0.75]]]]),
            "post_pca_quantiles": torch.tensor([[[[100.0, 200.0]]]]),
            "post_means": torch.zeros((1, 1, 1)),
            "post_covs": torch.ones((1, 1, 1, 1)),
        }
        cached = ttu._prepare_pf_running_metric_cache(pf_entry, torch.device("cpu"), torch.float32)
        step = ttu._compute_dynamic_quantile_sed_from_pf_post_step(
            ensemble[1], cached, 0, dataset="doubling1d", return_details=True,
        )
        trajectory = ttu._compute_dynamic_quantile_sed_from_pf_post(
            ensemble, pf_entry, dataset="doubling1d", return_details=True,
        )
        expected = math.sqrt(2 * math.sqrt(2) - 2)
        self.assertAlmostEqual(step["overall"].item(), expected, places=6)
        torch.testing.assert_close(step["overall"], trajectory["overall"])
        self.assertTrue(torch.isnan(step["pca_mean"]).all())
        self.assertTrue(torch.isnan(trajectory["pca_mean"]).all())

    def test_analysis_is_wrapped_before_pf_metrics_in_both_evaluators(self):
        truth = torch.full((3, 2, 1), 0.125)
        raw_analysis = torch.tensor([[[-0.75], [1.25], [2.0], [-1.0]]]).repeat(2, 1, 1)
        wrapped_analysis = torch.remainder(raw_analysis, 1.0)
        pf_entry = {
            "post_means": torch.full((2, 2, 1), 0.125),
            "post_covs": torch.full((2, 2, 1, 1), 0.015625),
            "quantile_probs": torch.tensor([0.25, 0.75]),
            "post_quantiles": torch.tensor([0.0, 0.25]).expand(2, 2, 1, 2),
        }
        models = [torch.nn.Identity() for _ in range(5)]

        for learned in (True, False):
            for streaming_metrics in (True, False):
                with self.subTest(learned=learned, streaming_metrics=streaming_metrics):
                    args = _doubling_classic_args(streaming_metrics)
                    args.pf_verification = True
                    analysis_name = (
                        "_process_analysis_step" if learned else "stochastic_map_filter_analysis"
                    )
                    with (
                        mock.patch.object(
                            ttu, "_sample_test_initial_ensemble",
                            return_value=wrapped_analysis.clone(),
                        ),
                        mock.patch.object(ttu, "_load_cached_pf_avg_results", return_value=[pf_entry]),
                        mock.patch.object(
                            ttu, analysis_name,
                            side_effect=lambda *a, **kw: (raw_analysis.clone(), None),
                        ),
                        mock.patch.object(ttu, "_forecast_ensemble", wraps=ttu._forecast_ensemble) as forecast,
                    ):
                        if learned:
                            result = ttu.test_model(
                                [truth], models, args,
                                H_info=(lambda states: states[..., :1], None), plot_figures=False,
                            )
                        else:
                            result = ttu.test_ClassicFilter(
                                [truth], args,
                                H_info=(lambda states: states[..., :1], None), plot_figures=False,
                            )

                    self.assertAlmostEqual(result["mean_pf_sed"], 0.0, places=6)
                    self.assertAlmostEqual(result["mean_pf_rmse"], 0.0, places=6)
                    self.assertEqual(forecast.call_count, 2)
                    torch.testing.assert_close(forecast.call_args_list[1].args[1], wrapped_analysis)

    def test_wrapping_analysis_preserves_doubling_forecast_with_same_noise(self):
        args = _doubling_classic_args(streaming_metrics=True)
        args.sigma_v = 0.01
        analysis = torch.tensor([[[-2.0], [-0.75], [1.25], [2.0]]])
        with torch.random.fork_rng():
            torch.manual_seed(17)
            raw_forecast = ttu._forecast_ensemble(args, analysis, 0, ttu._get_forward_fun(args))
            torch.manual_seed(17)
            wrapped_forecast = ttu._forecast_ensemble(
                args, torch.remainder(analysis, 1.0), 0, ttu._get_forward_fun(args)
            )
        torch.testing.assert_close(raw_forecast, wrapped_forecast, rtol=0, atol=0)

    def test_periodic_seam_is_close_for_streaming_rmse_es_and_res(self):
        ensemble = torch.full((1, 4, 1), 0.99, dtype=torch.float64)
        truth = torch.tensor([[0.01]], dtype=torch.float64)

        circle_store = ttu._init_running_test_batch_metrics()
        ttu._record_running_test_batch_step(
            circle_store,
            ensemble,
            truth,
            geometry="circle",
            dataset="doubling1d",
        )
        circle = ttu._finalize_running_test_batch_metrics(
            circle_store,
            batch_size=1,
            device=torch.device("cpu"),
        )

        raw_store = ttu._init_running_test_batch_metrics()
        ttu._record_running_test_batch_step(raw_store, ensemble, truth)
        raw = ttu._finalize_running_test_batch_metrics(
            raw_store,
            batch_size=1,
            device=torch.device("cpu"),
        )

        chord = 2.0 * math.sin(math.pi * 0.02)
        self.assertAlmostEqual(
            float(circle["rmse_steps"][0, 0]), chord / math.sqrt(2.0), places=6
        )
        self.assertAlmostEqual(float(circle["es1_steps"][0, 0]), chord, places=6)
        self.assertAlmostEqual(float(circle["truth_norm_steps"][0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(circle["res1_step_vals"][0, 0]), chord, places=6)

        self.assertLess(float(circle["rmse_steps"][0, 0]), 0.1)
        self.assertGreater(float(raw["rmse_steps"][0, 0]), 0.9)
        self.assertLess(float(circle["res1_step_vals"][0, 0]), 0.2)
        self.assertGreater(float(raw["res1_step_vals"][0, 0]), 90.0)

    def test_every_streaming_grid_metric_matches_manual_circle_embedding(self):
        ensemble = torch.tensor(
            [
                [[0.99], [0.02], [0.48]],
                [[0.18], [0.31], [0.44]],
            ],
            dtype=torch.float64,
        )
        truth = torch.tensor([[0.01], [0.36]], dtype=torch.float64)
        embedded_ensemble = _circle_embed(ensemble)
        embedded_truth = _circle_embed(truth)
        step_ensemble = embedded_ensemble.unsqueeze(0)
        step_truth = embedded_truth.unsqueeze(0)

        store = ttu._init_running_test_batch_metrics()
        ttu._record_running_test_batch_step(
            store,
            ensemble,
            truth,
            dataset="doubling1d",
            vs_p=0.5,
        )

        expected = {
            "rmse": torch.sqrt(
                torch.mean((embedded_ensemble.mean(dim=1) - embedded_truth) ** 2, dim=-1)
            ),
            "rms": torch.sqrt(torch.mean(embedded_truth ** 2, dim=-1)),
            "es1": ttu._compute_energy_score_step(embedded_ensemble, embedded_truth),
            "vs": compute_variogram_score(step_ensemble, step_truth, p=0.5)[0],
            "truth_norm": torch.norm(embedded_truth, p=2, dim=-1),
        }
        for metric_name, expected_value in expected.items():
            with self.subTest(metric=metric_name):
                torch.testing.assert_close(
                    store[metric_name][0],
                    expected_value.to(torch.float32),
                    rtol=1e-5,
                    atol=1e-6,
                )

    def test_trajectory_geometry_helper_supports_stacked_evaluation_shape(self):
        ensemble = torch.tensor(
            [[[[0.99], [0.01]]], [[[0.24], [0.26]]]], dtype=torch.float32
        )
        truth = torch.tensor([[[0.01]], [[0.25]]], dtype=torch.float32)

        metric_ensemble, metric_truth = ttu._prepare_test_metric_geometry(
            ensemble,
            truth,
            dataset="doubling1d",
        )

        self.assertEqual(metric_ensemble.shape, (2, 1, 2, 2))
        self.assertEqual(metric_truth.shape, (2, 1, 2))
        torch.testing.assert_close(metric_ensemble, _circle_embed(ensemble))
        torch.testing.assert_close(metric_truth, _circle_embed(truth))
        torch.testing.assert_close(
            torch.norm(metric_truth, dim=-1), torch.ones((2, 1)), atol=1e-6, rtol=0.0
        )

    def test_classic_streaming_and_trajectory_paths_agree_across_seam(self):
        truth = torch.tensor([[[0.01]]], dtype=torch.float32)
        initial_ensemble = torch.full((1, 4, 1), 0.99, dtype=torch.float32)
        results = []

        for streaming_metrics in (True, False):
            args = _doubling_classic_args(streaming_metrics=streaming_metrics)
            with mock.patch.object(
                ttu,
                "_sample_test_initial_ensemble",
                return_value=initial_ensemble.clone(),
            ):
                result = ttu.test_ClassicFilter(
                    [truth],
                    args,
                    H_info=(lambda states: states[..., :1], None),
                    plot_figures=False,
                )
            results.append(result)

        chord = 2.0 * math.sin(math.pi * 0.02)
        for result in results:
            self.assertEqual(result["metric_geometry"], "unit_circle_chordal")
            self.assertEqual(result["pf_sed_geometry"], "unit_circle_chordal_quantile_ed")
            self.assertAlmostEqual(result["mean_rmse"], chord / math.sqrt(2.0), places=6)
            self.assertAlmostEqual(result["mean_es1"], chord, places=6)
            self.assertAlmostEqual(result["mean_res1_traj"], chord, places=6)
            self.assertEqual(result["rank_valid_traj_count"], 1)
            self.assertEqual(result["rank_total_samples_by_traj"], [1])
            self.assertEqual(len(result["rank_freq_var_by_traj"]), 1)
            self.assertTrue(math.isfinite(result["rank_freq_var_by_traj"][0]))
            self.assertAlmostEqual(
                result["mean_rank_freq_var_times_samples"],
                result["rank_freq_var_by_traj"][0],
                places=7,
            )
            self.assertTrue(math.isnan(result["std_rank_freq_var_times_samples"]))
        self.assertAlmostEqual(results[0]["mean_rmse"], results[1]["mean_rmse"], places=7)
        self.assertAlmostEqual(results[0]["mean_es1"], results[1]["mean_es1"], places=7)
        self.assertAlmostEqual(
            results[0]["mean_res1_traj"], results[1]["mean_res1_traj"], places=7
        )

    def test_learned_streaming_and_trajectory_paths_emit_rank_stats(self):
        truth = torch.tensor([[[0.01]]], dtype=torch.float32)
        initial_ensemble = torch.full((1, 4, 1), 0.99, dtype=torch.float32)
        models = [torch.nn.Identity() for _ in range(5)]

        for streaming_metrics in (True, False):
            args = _doubling_classic_args(streaming_metrics=streaming_metrics)
            args.v = "Learned"
            with mock.patch.object(
                ttu,
                "_sample_test_initial_ensemble",
                return_value=initial_ensemble.clone(),
            ):
                result = ttu.test_model(
                    [truth],
                    models,
                    args,
                    H_info=(lambda states: states[..., :1], None),
                    plot_figures=False,
                )

            self.assertEqual(result["rank_valid_traj_count"], 1)
            self.assertEqual(result["rank_total_samples_by_traj"], [1])
            self.assertEqual(len(result["rank_freq_var_times_samples_by_traj"]), 1)
            self.assertTrue(math.isfinite(result["mean_rank_freq_var_times_samples"]))
            self.assertTrue(math.isnan(result["std_rank_freq_var_times_samples"]))

    def test_all_evaluator_streaming_calls_forward_metric_geometry(self):
        tree = ast.parse(Path(ttu.__file__).read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_record_running_test_batch_step"
        ]

        self.assertEqual(len(calls), 6)
        for call in calls:
            keyword_names = {keyword.arg for keyword in call.keywords}
            self.assertIn("geometry", keyword_names)
            self.assertIn("dataset", keyword_names)

    def test_all_invalid_ensemble_still_uses_circle_truth_reference(self):
        ensemble = torch.full((1, 3, 1), float("nan"))
        truth = torch.tensor([[0.01]])
        store = ttu._init_running_test_batch_metrics()

        ttu._record_running_test_batch_step(
            store,
            ensemble,
            truth,
            geometry="circle",
        )

        self.assertAlmostEqual(float(store["rms"][0][0]), 1.0 / math.sqrt(2.0), places=6)
        self.assertAlmostEqual(float(store["truth_norm"][0][0]), 1.0, places=6)
        self.assertTrue(torch.isnan(store["rmse"][0]).all())


if __name__ == "__main__":
    unittest.main()
