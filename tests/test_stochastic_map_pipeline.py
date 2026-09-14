import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import torch

from config.benchmark_gridsearch_info import (
    get_benchmark_gridsearch_config,
    get_supported_benchmark_methods,
)
from config.cli import get_parameters
from evaluate_benchmark import (
    _build_torch_grid_signature,
    _find_matching_torch_grid_row,
    _get_torch_grid_lookup_args,
    _parse_csv_bool,
)
from grid_search_benchmark import (
    CSV_SETTING_COLUMNS,
    _build_csv_row,
    _build_run_paths,
    _build_setting_signature,
    _get_grid_selection_requirements,
    _make_search_grid_id,
    _make_setting_id,
    _select_best_combo,
)
import psef.training.legacy as ttu


ENSEMBLE_SIZES = (5, 10, 15, 20, 40, 60, 100)


def _signature_args(
    order=2,
    regularization=0.0,
    width_scale=2.0,
    dataset="lorenz96",
    no_localization=False,
):
    if dataset == "lorenz96":
        state_dimension = 40
        observation_indices = torch.arange(0, 40, 4)
        sigma_y = 1.0
        test_steps = 1500
    elif dataset == "lorenz63":
        state_dimension = 3
        observation_indices = torch.tensor([0])
        sigma_y = 2.0
        test_steps = 500
    else:
        state_dimension = 1
        observation_indices = torch.tensor([0])
        sigma_y = 0.2
        test_steps = 200

    return SimpleNamespace(
        dataset=dataset,
        v="StochasticMap",
        N=20,
        sigma_y=sigma_y,
        obs_fn="cos2pi" if dataset == "doubling1d" else "identity",
        obs_inds=observation_indices,
        obs_dim=len(observation_indices),
        obs_fn_out_dim=None,
        obs_fn_seed=None,
        obs_custom_fn_path=None,
        adaptive_sigma_y=False,
        no_localization=no_localization,
        pf_verification=False,
        pf_verification_seed=42,
        pf_N=1_000_000,
        grid_search_num_seeds=4,
        test_steps=test_steps,
        test_traj_num=64,
        seed="42",
        test_random_seed=None,
        seed_obs=None,
        stochastic_map_order=order,
        stochastic_map_regularization=regularization,
        stochastic_map_width_scale=width_scale,
        ori_dim=state_dimension,
    )


def _classic_args(dataset, order=2):
    if dataset == "lorenz96":
        state_dimension = 40
        observation_indices = torch.arange(0, 40, 4)
        sigma_y = 1.0
        dt = 0.15
        dt_iter = 1
    elif dataset == "lorenz63":
        state_dimension = 3
        observation_indices = torch.tensor([0])
        sigma_y = 2.0
        dt = 0.15
        dt_iter = 1
    elif dataset == "doubling1d":
        state_dimension = 1
        observation_indices = torch.tensor([0])
        sigma_y = 0.2
        dt = 1.0
        dt_iter = 1
    else:
        raise ValueError(dataset)

    return SimpleNamespace(
        dataset=dataset,
        v="StochasticMap",
        device=torch.device("cpu"),
        N=5,
        ori_dim=state_dimension,
        obs_dim=len(observation_indices),
        obs_inds=observation_indices,
        obs_coord_inds=observation_indices,
        obs_has_direct_locs=True,
        sigma_y=sigma_y,
        sigma_v=0.0,
        sigma_ens=0.1,
        stochastic_map_order=order,
        dt=dt,
        dt_iter=dt_iter,
        no_localization=False,
        pf_verification=False,
        streaming_metrics=True,
        save_test_figures=False,
        test_plot_index=[0],
        test_init_mode="standard",
        test_init_seed=17,
        seed="42",
        test_random_seed=11,
        rank_projection_seed=5,
        rank_tie_break="midpoint",
        disable_tqdm=True,
        clamp=60.0,
    )


class StochasticMapGridConfigurationTest(unittest.TestCase):
    def test_only_requested_datasets_advertise_stochastic_map(self):
        for dataset in ("doubling1d", "lorenz63", "lorenz96"):
            with self.subTest(dataset=dataset):
                self.assertIn(
                    "StochasticMap", get_supported_benchmark_methods(dataset)
                )

        with self.assertRaises(KeyError):
            get_supported_benchmark_methods("linear")

    def test_low_dimensional_grids_reuse_enkf_inflation_without_localization(self):
        for dataset in ("doubling1d", "lorenz63"):
            for ensemble_size in ENSEMBLE_SIZES:
                with self.subTest(dataset=dataset, N=ensemble_size):
                    reference = get_benchmark_gridsearch_config(
                        dataset, "EnKF", ensemble_size
                    )
                    actual = get_benchmark_gridsearch_config(
                        dataset, "StochasticMap", ensemble_size
                    )
                    self.assertEqual(actual["infl_range"], reference["infl_range"])
                    self.assertEqual(actual["loc_radius_range"], [None])
                    self.assertFalse(actual["use_localization"])
                    self.assertIsNone(actual["localization_fn"])

    def test_l96_reuses_letkf_numeric_grid_but_marks_hard_cutoff(self):
        for ensemble_size in ENSEMBLE_SIZES:
            with self.subTest(N=ensemble_size):
                reference = get_benchmark_gridsearch_config(
                    "lorenz96", "LETKF", ensemble_size
                )
                actual = get_benchmark_gridsearch_config(
                    "lorenz96", "StochasticMap", ensemble_size
                )
                self.assertEqual(actual["infl_range"], reference["infl_range"])
                self.assertEqual(
                    actual["loc_radius_range"], reference["loc_radius_range"]
                )
                self.assertTrue(actual["use_localization"])
                self.assertEqual(actual["localization_fn"], "hard-cutoff")

    def test_force_no_localization_collapses_l96_map_radius_grid(self):
        actual = get_benchmark_gridsearch_config(
            "lorenz96",
            "StochasticMap",
            ensemble_size=20,
            force_no_localization=True,
        )
        self.assertEqual(actual["loc_radius_range"], [None])
        self.assertFalse(actual["use_localization"])
        self.assertIsNone(actual["localization_fn"])


class StochasticMapGridIdentityTest(unittest.TestCase):
    def test_doubling_circle_metric_is_versioned_in_grid_identity(self):
        doubling = _build_torch_grid_signature(
            _signature_args(dataset="doubling1d")
        )
        lorenz = _build_torch_grid_signature(_signature_args(dataset="lorenz63"))

        self.assertEqual(
            doubling["metric_geometry"], "unit-circle-embedding-v1"
        )
        self.assertNotIn("metric_geometry", lorenz)

    def test_doubling_pf_grid_uses_the_current_chordal_reference_metric(self):
        args = _signature_args(dataset="doubling1d", no_localization=True)
        args.pf_verification = True
        signature = _build_torch_grid_signature(args)
        self.assertEqual(signature["search_metric"], "PF-SED")
        self.assertEqual(signature["metric_geometry"], "unit-circle-embedding-v1")

    def test_map_fit_settings_do_not_change_existing_method_identity(self):
        first_args = _signature_args(regularization=0.0)
        second_args = _signature_args(regularization=10.0)
        first_args.v = "EnKF"
        second_args.v = "EnKF"

        first = _build_setting_signature(
            args=first_args,
            localization_fn="GC",
            search_metric_label="RES1-traj",
            effective_no_localization=False,
        )
        second = _build_setting_signature(
            args=second_args,
            localization_fn="GC",
            search_metric_label="RES1-traj",
            effective_no_localization=False,
        )

        self.assertEqual(first, second)
        self.assertNotIn("stochastic_map_order", first)
        self.assertNotIn("stochastic_map_regularization", first)
        self.assertNotIn("stochastic_map_width_scale", first)
        self.assertEqual(_make_setting_id(first), _make_setting_id(second))

    def test_map_settings_change_grid_fingerprint_but_none_preserves_legacy_hash(self):
        legacy = _make_search_grid_id(
            [1.0, 1.05], [0.001, 1.0], "GC"
        )
        explicit_none = _make_search_grid_id(
            [1.0, 1.05],
            [0.001, 1.0],
            "GC",
            stochastic_map_order=None,
        )
        order_two = _make_search_grid_id(
            [1.0, 1.05],
            [0.001, 1.0],
            "hard-cutoff",
            stochastic_map_order=2,
            stochastic_map_regularization=1.0,
            stochastic_map_width_scale=2.0,
        )
        regularization_two = _make_search_grid_id(
            [1.0, 1.05],
            [0.001, 1.0],
            "hard-cutoff",
            stochastic_map_order=2,
            stochastic_map_regularization=2.0,
            stochastic_map_width_scale=2.0,
        )
        width_three = _make_search_grid_id(
            [1.0, 1.05],
            [0.001, 1.0],
            "hard-cutoff",
            stochastic_map_order=2,
            stochastic_map_regularization=1.0,
            stochastic_map_width_scale=3.0,
        )

        self.assertEqual(legacy, explicit_none)
        self.assertNotEqual(order_two, regularization_two)
        self.assertNotEqual(order_two, width_three)

    def test_ridge_is_part_of_signature_setting_id_path_and_csv_row(self):
        signatures = []
        setting_ids = []
        paths = []
        rows = []

        with tempfile.TemporaryDirectory() as temporary_directory, mock.patch(
            "grid_search_benchmark.SAVE_ROOT", temporary_directory
        ):
            for regularization in (0.0, 1.0):
                order = 2
                args = _signature_args(order=order, regularization=regularization)
                grid_cfg = get_benchmark_gridsearch_config(
                    args.dataset, args.v, args.N
                )
                grid_id = _make_search_grid_id(
                    grid_cfg["infl_range"],
                    grid_cfg["loc_radius_range"],
                    grid_cfg["localization_fn"],
                    stochastic_map_order=order,
                    stochastic_map_regularization=args.stochastic_map_regularization,
                    stochastic_map_width_scale=args.stochastic_map_width_scale,
                )
                signature = _build_setting_signature(
                    args=args,
                    localization_fn=grid_cfg["localization_fn"],
                    search_metric_label="RES1-traj",
                    effective_no_localization=False,
                    search_grid_id=grid_id,
                )
                setting_id = _make_setting_id(signature)
                run_paths = _build_run_paths(signature, setting_id)
                row = _build_csv_row(
                    signature=signature,
                    setting_id=setting_id,
                    run_paths=run_paths,
                    best_combo=None,
                    best_score=float("inf"),
                    metric_keys=[],
                    grid_seed_values=[42, 43],
                )
                signatures.append(signature)
                setting_ids.append(setting_id)
                paths.append(run_paths)
                rows.append(row)

        self.assertEqual(signatures[0]["stochastic_map_order"], 2)
        self.assertEqual(signatures[1]["stochastic_map_order"], 2)
        self.assertEqual(signatures[0]["stochastic_map_regularization"], 0.0)
        self.assertEqual(signatures[0]["stochastic_map_width_scale"], 2.0)
        self.assertNotEqual(signatures[0]["search_grid_id"], signatures[1]["search_grid_id"])
        self.assertNotEqual(setting_ids[0], setting_ids[1])
        self.assertIn(f"_order2_reg0_width2_sid{setting_ids[0]}", paths[0]["results_pt_path"])
        self.assertIn(f"_order2_reg1_width2_sid{setting_ids[1]}", paths[1]["results_pt_path"])
        self.assertEqual(rows[0]["stochastic_map_order"], 2)
        self.assertEqual(rows[1]["stochastic_map_order"], 2)
        self.assertEqual(rows[0]["stochastic_map_regularization"], 0.0)
        self.assertEqual(rows[0]["stochastic_map_width_scale"], 2.0)
        self.assertIn("stochastic_map_order", CSV_SETTING_COLUMNS)
        self.assertIn("stochastic_map_regularization", CSV_SETTING_COLUMNS)
        self.assertIn("stochastic_map_width_scale", CSV_SETTING_COLUMNS)

    def test_evaluation_lookup_signature_uses_the_same_order_identity(self):
        order_two = _build_torch_grid_signature(_signature_args(order=2))
        regularization_two = _build_torch_grid_signature(
            _signature_args(order=2, regularization=2.0)
        )

        self.assertEqual(order_two["stochastic_map_order"], 2)
        self.assertEqual(order_two["stochastic_map_regularization"], 0.0)
        self.assertEqual(order_two["stochastic_map_width_scale"], 2.0)
        self.assertNotEqual(
            order_two["search_grid_id"], regularization_two["search_grid_id"]
        )
        self.assertNotEqual(
            _make_setting_id(order_two), _make_setting_id(regularization_two)
        )

    def test_pf_evaluation_can_reuse_res1_tuned_signature(self):
        args = _signature_args(dataset="lorenz63", no_localization=True)
        args.pf_verification = True
        args.benchmark_reuse_pf_tuning = False
        args.benchmark_reuse_res1_tuning = True
        args.benchmark_tuning_pf_seed = 42
        args.benchmark_tuning_pf_N = 1_000
        args.benchmark_tuning_seed = 42

        lookup_args = _get_torch_grid_lookup_args(args)

        self.assertIsNot(lookup_args, args)
        self.assertTrue(args.pf_verification)
        self.assertFalse(lookup_args.pf_verification)
        self.assertEqual(lookup_args.pf_verification_seed, 42)
        self.assertEqual(lookup_args.pf_N, 1_000)

    def test_csv_bool_parser_accepts_numeric_boolean_columns(self):
        self.assertTrue(_parse_csv_bool(1.0))
        self.assertFalse(_parse_csv_bool(0.0))

    def test_evaluation_csv_lookup_selects_the_requested_ridge(self):
        rows = []
        signatures = {}
        for order, regularization in ((2, 0.0), (2, 1.0), (2, 2.0)):
            signature = _build_torch_grid_signature(
                _signature_args(order=order, regularization=regularization)
            )
            setting_id = _make_setting_id(signature)
            rows.append(
                _build_csv_row(
                    signature=signature,
                    setting_id=setting_id,
                    run_paths={"results_pt_path": "result.pt", "log_path": "run.log"},
                    best_combo={
                        "infl": 1.0 + regularization / 100.0,
                        "loc_radius": float(order),
                        "csv_metrics": {},
                    },
                    best_score=0.1,
                    metric_keys=[],
                    grid_seed_values=[42, 43, 44, 45],
                )
            )
            signatures[(order, regularization)] = (signature, setting_id)

        signature, setting_id = signatures[(2, 2.0)]
        row, match_source = _find_matching_torch_grid_row(
            pd.DataFrame(rows), signature=signature, setting_id=setting_id
        )
        self.assertEqual(match_source, "settings+setting_id")
        self.assertEqual(int(row["stochastic_map_order"]), 2)
        self.assertEqual(float(row["stochastic_map_regularization"]), 2.0)
        self.assertAlmostEqual(float(row["best_infl"]), 1.02)

    def test_cli_accepts_stochastic_map_order(self):
        argv = [
            "program",
            "--dataset",
            "lorenz63",
            "--device",
            "cpu",
            "--v",
            "StochasticMap",
            "--stochastic_map_order",
            "2",
            "--stochastic_map_regularization",
            "0.25",
            "--stochastic_map_width_scale",
            "1.5",
            "--stochastic_map_newton_iterations",
            "120",
            "--no_localization",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = get_parameters()
        self.assertEqual(args.stochastic_map_order, 2)
        self.assertEqual(args.stochastic_map_regularization, 0.25)
        self.assertEqual(args.stochastic_map_width_scale, 1.5)
        self.assertEqual(args.stochastic_map_newton_iterations, 120)

    def test_cli_map_fit_settings_match_paper_defaults(self):
        argv = [
            "program",
            "--dataset",
            "lorenz63",
            "--device",
            "cpu",
            "--v",
            "StochasticMap",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = get_parameters()
        self.assertEqual(args.stochastic_map_regularization, 0.0)
        self.assertEqual(args.stochastic_map_width_scale, 2.0)
        self.assertEqual(args.stochastic_map_newton_iterations, 30)

    def test_cli_rejects_nonpositive_newton_iterations(self):
        argv = [
            "program",
            "--dataset",
            "lorenz63",
            "--device",
            "cpu",
            "--v",
            "StochasticMap",
            "--stochastic_map_newton_iterations",
            "0",
        ]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaisesRegex(ValueError, "must be >= 1"):
                get_parameters()

    def test_cli_accepts_explicit_default_benchmark_parameters(self):
        argv = [
            "program",
            "--dataset",
            "doubling1d",
            "--device",
            "cpu",
            "--v",
            "StochasticMap",
            "--benchmark_use_default_parameters",
        ]
        with mock.patch.object(sys, "argv", argv):
            args = get_parameters()
        self.assertTrue(args.benchmark_use_default_parameters)
        self.assertEqual(args.stochastic_map_regularization, 0.0)

    def test_default_benchmark_parameters_reject_tuning_lookup_flags(self):
        argv = [
            "program",
            "--dataset",
            "doubling1d",
            "--device",
            "cpu",
            "--v",
            "StochasticMap",
            "--benchmark_use_default_parameters",
            "--benchmark_strict_tuning_lookup",
        ]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                get_parameters()

    def test_cli_rejects_nonfinite_or_negative_regularization(self):
        for regularization in ("nan", "inf", "-0.1"):
            with self.subTest(regularization=regularization):
                argv = [
                    "program",
                    "--dataset",
                    "lorenz63",
                    "--device",
                    "cpu",
                    "--v",
                    "StochasticMap",
                    "--stochastic_map_regularization",
                    regularization,
                ]
                with mock.patch.object(sys, "argv", argv):
                    with self.assertRaisesRegex(ValueError, "finite and >= 0"):
                        get_parameters()

    def test_cli_rejects_nonpositive_or_nonfinite_width_scale(self):
        for width_scale in ("nan", "inf", "0", "-0.1"):
            with self.subTest(width_scale=width_scale):
                argv = [
                    "program",
                    "--dataset",
                    "lorenz63",
                    "--device",
                    "cpu",
                    "--v",
                    "StochasticMap",
                    "--stochastic_map_width_scale",
                    width_scale,
                ]
                with mock.patch.object(sys, "argv", argv):
                    with self.assertRaisesRegex(ValueError, "finite and > 0"):
                        get_parameters()


class StochasticMapGridSelectionTest(unittest.TestCase):
    def test_method_specific_selection_requirements(self):
        stochastic_map = SimpleNamespace(v="StochasticMap")
        enkf = SimpleNamespace(v="EnKF")

        self.assertEqual(
            _get_grid_selection_requirements(stochastic_map, 4), (4, 100.0)
        )
        self.assertEqual(_get_grid_selection_requirements(enkf, 4), (None, None))

    def test_failed_partial_or_nonfinite_map_seed_cannot_win(self):
        def combo(score, seed_metrics):
            return {
                "aggregated_metrics": {"mean_res1_traj": score},
                "seed_runs": [
                    {"grid_seed": 42 + index, "metrics": metrics}
                    for index, metrics in enumerate(seed_metrics)
                ],
            }

        failed_seed = combo(
            0.01,
            [
                {"mean_res1_traj": 0.01, "no_nan_percent": 100.0},
                None,
            ],
        )
        reported_error = combo(
            0.015,
            [
                {"mean_res1_traj": 0.015, "no_nan_percent": 100.0},
                {"mean_res1_traj": 0.015, "no_nan_percent": 100.0},
            ],
        )
        reported_error["seed_runs"][1]["error"] = "map fit failed"
        partial_seed_set = combo(
            0.02,
            [{"mean_res1_traj": 0.02, "no_nan_percent": 100.0}],
        )
        nonfinite_target = combo(
            0.03,
            [
                {"mean_res1_traj": 0.03, "no_nan_percent": 100.0},
                {"mean_res1_traj": float("nan"), "no_nan_percent": 100.0},
            ],
        )
        incomplete_trajectory_set = combo(
            0.04,
            [
                {"mean_res1_traj": 0.04, "no_nan_percent": 100.0},
                {"mean_res1_traj": 0.04, "no_nan_percent": 99.999},
            ],
        )
        eligible = combo(
            0.5,
            [
                {"mean_res1_traj": 0.5, "no_nan_percent": 100.0},
                {"mean_res1_traj": 0.5, "no_nan_percent": 100.0},
            ],
        )

        candidates = [
            failed_seed,
            reported_error,
            partial_seed_set,
            nonfinite_target,
            incomplete_trajectory_set,
            eligible,
        ]
        best, score = _select_best_combo(
            candidates,
            "mean_res1_traj",
            expected_seed_runs=2,
            min_valid_percent=100.0,
        )

        self.assertIs(best, eligible)
        self.assertEqual(score, 0.5)
        self.assertTrue(eligible["selection_eligible"])
        for rejected in candidates[:-1]:
            self.assertFalse(rejected["selection_eligible"])


class StochasticMapClassicDispatcherTest(unittest.TestCase):
    class AnalysisReached(RuntimeError):
        pass

    def _capture_dispatch(self, dataset, loc_radius):
        args = _classic_args(dataset)
        state_dimension = args.ori_dim
        batch = torch.zeros((2, 1, state_dimension), dtype=torch.float32)
        if dataset == "lorenz96":
            batch[0, 0] = torch.linspace(-1.0, 1.0, state_dimension)
            batch[1, 0] = batch[0, 0] + 0.01
        elif dataset == "lorenz63":
            batch[:, 0] = torch.tensor([[1.0, 2.0, 3.0], [1.1, 2.1, 3.1]])
        else:
            batch[:, 0, 0] = torch.tensor([0.98, 0.01])

        observation_indices = args.obs_inds
        if dataset == "doubling1d":
            observation_operator = lambda states: torch.cos(
                2.0 * torch.pi * states[..., observation_indices]
            )
        else:
            observation_operator = lambda states: states[..., observation_indices]

        captured = {}

        def fake_analysis(**kwargs):
            captured.update(kwargs)
            raise self.AnalysisReached

        with mock.patch.object(
            ttu, "stochastic_map_filter_analysis", side_effect=fake_analysis
        ):
            with self.assertRaises(self.AnalysisReached):
                ttu.test_ClassicFilter(
                    [batch],
                    args,
                    H_info=(observation_operator, None),
                    plot_figures=False,
                    infl=1.15,
                    loc_radius=loc_radius,
                )
        return captured

    def test_l96_dispatch_passes_order_inflation_radius_and_periodic_geometry(self):
        captured = self._capture_dispatch("lorenz96", loc_radius=3.0)

        self.assertEqual(captured["map_order"], 2)
        self.assertEqual(captured["inflation_factor"], 1.15)
        self.assertEqual(captured["localization_radius"], 3.0)
        self.assertEqual(captured["geometry"], "euclidean")
        self.assertEqual(captured["newton_iterations"], 30)
        self.assertEqual(captured["state_observation_distances"].shape, (40, 10))
        self.assertEqual(captured["state_state_distances"].shape, (40, 40))
        self.assertAlmostEqual(
            float(captured["state_state_distances"][0, 39]), 1.0
        )

    def test_low_dimensional_dispatch_disables_radius_and_selects_circle(self):
        l63 = self._capture_dispatch("lorenz63", loc_radius=3.0)
        doubling = self._capture_dispatch("doubling1d", loc_radius=3.0)

        self.assertIsNone(l63["localization_radius"])
        self.assertEqual(l63["geometry"], "euclidean")
        self.assertIsNone(doubling["localization_radius"])
        self.assertEqual(doubling["geometry"], "circle")


if __name__ == "__main__":
    unittest.main()
