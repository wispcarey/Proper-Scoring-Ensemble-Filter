import os
import math
import copy
import torch
import pandas as pd
import numpy as np
import time

# Force a non-GUI backend before importing modules that may import matplotlib.
# Batch benchmark runs save figures to disk and should not touch Qt/Wayland.
os.environ.setdefault("MPLBACKEND", "Agg")

from config.benchmark_gridsearch_info import get_benchmark_gridsearch_config
from config.cli import get_parameters
from grid_search_benchmark import (
    GRID_FINGERPRINT_METHODS,
    _build_setting_signature,
    _format_numeric_token,
    _get_search_metric_info,
    _make_search_grid_id,
    _make_setting_id,
    _serialize_obs_inds,
)
from psef.utils.legacy import build_observation_operator, get_dataloader, redirect_output, should_redirect_output
from psef.training.legacy import (
    get_test_initialization_config,
    get_test_initialization_tag,
    print_test_results,
    test_ClassicFilter,
)


def _safe_int_or_none(value):
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "" or stripped.lower() == "none":
            return None
        return int(stripped)
    return int(value)


def _resolve_benchmark_output_folder(args):
    """Resolve benchmark outputs, grouping StochasticMap by dataset."""
    if getattr(args, "benchmark_output_dir", None):
        return os.fspath(args.benchmark_output_dir)
    method_tag = str(args.v)
    if method_tag == "StochasticMap":
        method_tag += (
            f"_order{int(args.stochastic_map_order)}"
            f"_reg{_format_numeric_token(args.stochastic_map_regularization)}"
            f"_width{_format_numeric_token(args.stochastic_map_width_scale)}"
        )
    folder_basename = f"benchmark_{args.dataset}_{args.sigma_y}_{method_tag}"
    legacy_folder = os.path.join("save", folder_basename)
    init_mode = get_test_initialization_config(args)["mode"]
    if init_mode == "standard":
        if str(args.v) == "StochasticMap":
            return os.path.join("save", f"benchmark_{args.dataset}", folder_basename)
        return legacy_folder

    # Observation functions share a method in the L63 robustness matrix.  Put
    # them in separate folders so identity/arctan/square cannot overwrite one
    # another while keeping both the experiment type and shift mode visible.
    obs_fn = str(getattr(args, "obs_fn", "unknown") or "unknown")
    return os.path.join(
        "save",
        "initial_condition_shift",
        init_mode,
        f"benchmark_{args.dataset}_{args.sigma_y}_{obs_fn}_{method_tag}",
    )


TORCH_GRID_LOOKUP_COLUMNS = [
    "dataset",
    "method",
    "N",
    "sigma_y",
    "obs_fn",
    "obs_inds",
    "obs_dim",
    "obs_fn_out_dim",
    "obs_fn_seed",
    "obs_custom_fn_path",
    "adaptive_sigma_y",
    "no_localization",
    "localization_fn",
    "pf_verification",
    "pf_verification_seed",
    "pf_N",
    "search_metric",
    "grid_search_num_seeds",
    "test_steps",
    "test_traj_num",
    "seed",
    "test_random_seed",
    "seed_obs",
]
TORCH_GRID_BOOL_COLUMNS = {
    "adaptive_sigma_y",
    "no_localization",
    "pf_verification",
    "tuning_searches_regularization",
}
TORCH_GRID_INT_COLUMNS = {
    "N",
    "stochastic_map_order",
    "obs_dim",
    "obs_fn_out_dim",
    "obs_fn_seed",
    "pf_verification_seed",
    "pf_N",
    "grid_search_num_seeds",
    "test_steps",
    "test_traj_num",
    "seed",
    "test_random_seed",
    "seed_obs",
}
TORCH_GRID_FLOAT_COLUMNS = {
    "sigma_y",
    "stochastic_map_regularization",
    "stochastic_map_width_scale",
}


def _build_torch_grid_signature(args):
    grid_cfg = get_benchmark_gridsearch_config(
        dataset=args.dataset,
        method=args.v,
        ensemble_size=args.N,
        force_no_localization=bool(getattr(args, "no_localization", False)),
    )
    _, search_metric_label = _get_search_metric_info(args)
    search_grid_id = None
    if str(args.v) in GRID_FINGERPRINT_METHODS:
        search_grid_id = _make_search_grid_id(
            infl_values=grid_cfg["infl_range"],
            loc_values=grid_cfg["loc_radius_range"],
            localization_fn=grid_cfg.get("localization_fn"),
            stochastic_map_order=(
                int(args.stochastic_map_order)
                if str(args.v) == "StochasticMap"
                else None
            ),
            stochastic_map_regularization=(
                float(args.stochastic_map_regularization)
                if str(args.v) == "StochasticMap"
                else None
            ),
            stochastic_map_width_scale=(
                float(args.stochastic_map_width_scale)
                if str(args.v) == "StochasticMap"
                else None
            ),
        )
    return _build_setting_signature(
        args=args,
        localization_fn=grid_cfg.get("localization_fn"),
        search_metric_label=search_metric_label,
        effective_no_localization=(grid_cfg.get("localization_fn") is None),
        search_grid_id=search_grid_id,
    )


def _get_torch_grid_lookup_args(args):
    """Build lookup-only args without changing the evaluation's PF behavior."""
    reuse_pf_tuning = bool(getattr(args, "benchmark_reuse_pf_tuning", False))
    reuse_res1_tuning = bool(
        getattr(args, "benchmark_reuse_res1_tuning", False)
    )
    if not reuse_pf_tuning and not reuse_res1_tuning:
        return args

    lookup_args = copy.copy(args)
    lookup_args.pf_verification = reuse_pf_tuning
    lookup_args.pf_verification_seed = getattr(args, "benchmark_tuning_pf_seed", 42)
    lookup_args.pf_N = int(getattr(args, "benchmark_tuning_pf_N", 1_000_000))
    lookup_args.seed = getattr(args, "benchmark_tuning_seed", 42)
    return lookup_args


def _csv_cell_is_missing(value):
    if value is None:
        return True
    if pd.isna(value):
        return True
    if isinstance(value, str) and value.strip().lower() in {"", "nan", "none"}:
        return True
    return False


def _parse_csv_bool(value):
    if _csv_cell_is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        if numeric == 1.0:
            return True
        if numeric == 0.0:
            return False
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no"}:
        return False
    raise ValueError(f"Unsupported boolean value in torch-grid CSV: {value}")


def _normalize_lookup_value(column, value):
    if column == "obs_inds":
        return _serialize_obs_inds(value)
    if column in TORCH_GRID_BOOL_COLUMNS:
        return None if value is None else bool(value)
    if column in TORCH_GRID_INT_COLUMNS:
        return _safe_int_or_none(value)
    if column in TORCH_GRID_FLOAT_COLUMNS:
        return None if value is None else float(value)
    return None if value is None else str(value)


def _row_matches_lookup_signature(row, lookup_values):
    for column, expected in lookup_values.items():
        if column not in row.index:
            return False
        actual = row[column]
        if column == "obs_inds":
            actual_norm = "" if _csv_cell_is_missing(actual) else str(actual).strip()
            if actual_norm != expected:
                return False
            continue
        if column in TORCH_GRID_BOOL_COLUMNS:
            if _parse_csv_bool(actual) != expected:
                return False
            continue
        if column in TORCH_GRID_INT_COLUMNS:
            actual_int = None if _csv_cell_is_missing(actual) else _safe_int_or_none(actual)
            if actual_int != expected:
                return False
            continue
        if column in TORCH_GRID_FLOAT_COLUMNS:
            actual_float = None if _csv_cell_is_missing(actual) else float(actual)
            if actual_float is None or expected is None:
                if actual_float != expected:
                    return False
            elif not math.isclose(actual_float, expected, rel_tol=0.0, abs_tol=1e-12):
                return False
            continue
        actual_text = None if _csv_cell_is_missing(actual) else str(actual)
        if actual_text != expected:
            return False
    return True


def _find_matching_torch_grid_row(df, signature, setting_id):
    lookup_columns = list(TORCH_GRID_LOOKUP_COLUMNS)
    if "stochastic_map_order" in signature:
        lookup_columns.append("stochastic_map_order")
    if "stochastic_map_regularization" in signature:
        lookup_columns.append("stochastic_map_regularization")
    if "stochastic_map_width_scale" in signature:
        lookup_columns.append("stochastic_map_width_scale")
    if "metric_geometry" in signature:
        lookup_columns.append("metric_geometry")
    if "search_grid_id" in signature:
        lookup_columns.append("search_grid_id")
    for column in (
    ):
        if column in signature:
            lookup_columns.append(column)
    missing_columns = [column for column in lookup_columns if column not in df.columns]
    if missing_columns:
        raise KeyError(
            "Torch-grid CSV is missing required setting columns: "
            + ", ".join(missing_columns)
        )

    lookup_values = {
        column: _normalize_lookup_value(column, signature.get(column))
        for column in lookup_columns
    }
    mask = df.apply(lambda row: _row_matches_lookup_signature(row, lookup_values), axis=1)
    matches = df.loc[mask].copy()
    if matches.empty:
        if "setting_id" in df.columns:
            setting_id_matches = df[df["setting_id"].astype(str) == str(setting_id)].copy()
            if not setting_id_matches.empty:
                return setting_id_matches.iloc[0], "setting_id"
        lookup_summary = ", ".join(
            f"{column}={lookup_values[column]!r}" for column in lookup_columns
        )
        raise KeyError(
            f"No torch grid-search row matched the current setting in CSV. "
            f"Expected {{{lookup_summary}}} with setting_id={setting_id}."
        )

    if "setting_id" in matches.columns:
        exact_matches = matches[matches["setting_id"].astype(str) == str(setting_id)]
        if not exact_matches.empty:
            return exact_matches.iloc[0], "settings+setting_id"

    return matches.iloc[0], "settings"


def _apply_tuned_stochastic_map_regularization(args, dataset_csv_path=None):
    """Load a searched ridge before building paths and the exact CSV signature."""
    if str(getattr(args, "v", "")) != "StochasticMap":
        return None

    csv_path = dataset_csv_path or os.path.join(
        "save", "torch_grid_search", f"{args.dataset}.csv"
    )
    if not os.path.exists(csv_path):
        return None

    df = pd.read_csv(csv_path)
    required_result_columns = {
        "tuning_searches_regularization",
        "best_regularization",
    }
    if not required_result_columns.issubset(df.columns):
        return None

    searched_mask = df["tuning_searches_regularization"].apply(
        lambda value: _parse_csv_bool(value) is True
    )
    candidates = df.loc[searched_mask].copy()
    if candidates.empty:
        return None

    lookup_args = _get_torch_grid_lookup_args(args)
    signature = _build_torch_grid_signature(lookup_args)
    lookup_columns = list(TORCH_GRID_LOOKUP_COLUMNS)
    for column in (
        "stochastic_map_order",
        "stochastic_map_width_scale",
        "metric_geometry",
    ):
        if column in signature:
            lookup_columns.append(column)

    missing_columns = [column for column in lookup_columns if column not in candidates]
    if missing_columns:
        return None
    lookup_values = {
        column: _normalize_lookup_value(column, signature.get(column))
        for column in lookup_columns
    }
    matches = candidates.loc[
        candidates.apply(
            lambda row: _row_matches_lookup_signature(row, lookup_values), axis=1
        )
    ].copy()
    if matches.empty:
        return None

    matches["_regularization_numeric"] = pd.to_numeric(
        matches["best_regularization"], errors="coerce"
    )
    matches = matches[
        matches["_regularization_numeric"].notna()
        & np.isfinite(matches["_regularization_numeric"])
        & (matches["_regularization_numeric"] >= 0.0)
    ]
    if matches.empty:
        return None

    if "best_search_metric" in matches:
        matches["_score_numeric"] = pd.to_numeric(
            matches["best_search_metric"], errors="coerce"
        )
        finite_scores = matches[np.isfinite(matches["_score_numeric"])]
        if not finite_scores.empty:
            matches = finite_scores.sort_values("_score_numeric")

    selected_regularization = float(matches.iloc[0]["_regularization_numeric"])
    args.stochastic_map_regularization = selected_regularization
    print(
        "Loaded searched stochastic-map regularization "
        f"{selected_regularization:g} from {csv_path}."
    )
    return selected_regularization

def get_benchmarks(args, source='torch'):
    """Load the matching paper benchmark inflation and localization parameters."""
    if source != 'torch':
        raise ValueError("Benchmark tuning parameters come from the released torch-grid CSVs.")
    dataset_csv_path = os.path.join("save", "torch_grid_search", f"{args.dataset}.csv")
    if not os.path.exists(dataset_csv_path):
        raise FileNotFoundError(f"Benchmark CSV not found: {dataset_csv_path}")

    lookup_args = _get_torch_grid_lookup_args(args)
    signature = _build_torch_grid_signature(lookup_args)
    setting_id = _make_setting_id(signature)
    df = pd.read_csv(dataset_csv_path)
    row, match_source = _find_matching_torch_grid_row(df=df, signature=signature, setting_id=setting_id)
    infl = row.get("best_infl", np.nan)
    loc_radius = row.get("best_loc_radius", np.nan)

    print(
        f"Loading benchmarks from: {dataset_csv_path} "
        f"(match={match_source}, setting_id={setting_id}, sigma_y={signature['sigma_y']})"
    )
    if lookup_args is not args:
        tuning_objective = (
            "PF-based" if lookup_args.pf_verification else "RES1-based"
        )
        print(
            f"Benchmark tuning lookup reused {tuning_objective} settings: "
            f"seed={lookup_args.seed}, pf_N={lookup_args.pf_N}, "
            f"pf_seed={lookup_args.pf_verification_seed}; "
            f"runtime PF verification={bool(getattr(args, 'pf_verification', False))}."
        )
    return infl, loc_radius


def _run_classical_benchmark(args):

    if not bool(
        getattr(args, "benchmark_use_default_parameters", False)
    ):
        _apply_tuned_stochastic_map_regularization(args)

    folder_name = _resolve_benchmark_output_folder(args)
    if not os.path.isdir(folder_name):
        os.makedirs(folder_name)

    # redirect output
    with redirect_output(save_output=should_redirect_output(args), save_folder=folder_name, filename="test_output.txt"):
        if args.seed is not None and args.seed != "None":
            torch.manual_seed(int(args.seed))

        # H_info
        H_info = build_observation_operator(args)

        test_loader = get_dataloader(args, test_only=True)

        print(f"Test on {args.test_traj_num} trajectories with the length {args.test_steps} and ensemble size {args.N}. Observation noise sigma_y={args.sigma_y}.\n"
              f"Method: {args.v}")
        if str(args.v) == "StochasticMap":
            print(
                f"Stochastic map order: {int(args.stochastic_map_order)}; "
                "regularization: "
                f"{float(args.stochastic_map_regularization)}; "
                "RBF width scale: "
                f"{float(args.stochastic_map_width_scale)}"
            )

        # --- Retrieve Optimal Parameters ---
        default_infl = 1.0
        default_loc_radius = None
        infl = default_infl
        loc_radius = default_loc_radius

        if bool(getattr(args, "benchmark_use_default_parameters", False)):
            print(
                "Benchmark CSV lookup disabled -> "
                f"Inflation: {default_infl}; Localization Radius: {default_loc_radius}"
            )

        else:
            try:
                infl_loaded, loc_radius_loaded = get_benchmarks(args, source='torch')
                if (
                    getattr(args, "benchmark_strict_tuning_lookup", False)
                    and (infl_loaded is None or pd.isna(infl_loaded))
                ):
                    raise ValueError("Matched torch-grid row has no finite best_infl value.")
                if infl_loaded is not None and pd.notna(infl_loaded):
                    infl = float(infl_loaded)
                if loc_radius_loaded is not None and pd.notna(loc_radius_loaded):
                    loc_radius = float(loc_radius_loaded)
                print(f"Loaded from Torch Grid Search -> Inflation: {infl}; Localization Radius: {loc_radius}")
            except FileNotFoundError:
                if getattr(args, "benchmark_strict_tuning_lookup", False):
                    raise
                print(f"Warning: torch benchmark file for dataset={args.dataset} is missing. "
                      f"Using default infl={default_infl}, loc={default_loc_radius}.")
            except Exception as e:
                if getattr(args, "benchmark_strict_tuning_lookup", False):
                    raise
                print(f"Warning: failed to load torch benchmark ({e}). "
                      f"Using default infl={default_infl}, loc={default_loc_radius}.")

        print(f"Using Inflation: {infl}; Localization Radius: {loc_radius}")

        # test
        t_start = time.time()
        loss_list_nn = []
        save_suffix = str(getattr(args, 'suffix', '') or '')
        init_tag = get_test_initialization_tag(args)
        if init_tag:
            save_suffix += f"_{init_tag}"

        test_results = \
            test_ClassicFilter(test_loader,
                            args,
                            H_info=H_info,
                            plot_figures=args.save_test_figures,
                            fig_name=f'{folder_name}/test_{args.N}_0{save_suffix}',
                            infl=infl,
                            loc_radius=loc_radius,
                            # save_pdf=True
                            )
        print_test_results(test_results)
        t_inference = time.time() - t_start
        print(f"Inference finished with time {t_inference: .2f}s.")

        # save results
        tensor_dict = {
            'nn': {
                'mean_rmse': test_results.get('mean_rmse', float('nan')),
                'std_rmse': test_results.get('std_rmse', float('nan')),
                'mean_rrmse': test_results.get('mean_rrmse', float('nan')),
                'std_rrmse': test_results.get('std_rrmse', float('nan')),
                'rank_freq_var': test_results.get('rank_freq_var', float('nan')),
                'rank_freq_range': test_results.get('rank_freq_range', float('nan')),
                'rank_total_samples': test_results.get('rank_total_samples', 0),
                'rank_num_state_dims': test_results.get('rank_num_state_dims', 0),
                'rank_freq_var_by_dim': test_results.get('rank_freq_var_by_dim', []),
                'rank_freq_var_by_traj': test_results.get('rank_freq_var_by_traj', []),
                'rank_total_samples_by_traj': test_results.get('rank_total_samples_by_traj', []),
                'rank_freq_var_times_samples_by_traj': test_results.get(
                    'rank_freq_var_times_samples_by_traj', []
                ),
                'rank_valid_traj_count': test_results.get('rank_valid_traj_count', 0),
                'mean_rank_freq_var_times_samples': test_results.get(
                    'mean_rank_freq_var_times_samples', float('nan')
                ),
                'std_rank_freq_var_times_samples': test_results.get(
                    'std_rank_freq_var_times_samples', float('nan')
                ),
                'mean_es1': test_results.get('mean_es1', float('nan')),
                'std_es1': test_results.get('std_es1', float('nan')),
                'mean_vs': test_results.get('mean_vs', float('nan')),
                'std_vs': test_results.get('std_vs', float('nan')),
                'mean_res1': test_results.get('mean_res1', float('nan')),
                'std_res1': test_results.get('std_res1', float('nan')),
                'mean_pf_crps': test_results.get('mean_pf_crps', float('nan')),
                'std_pf_crps': test_results.get('std_pf_crps', float('nan')),
                'mean_pf_crps_state_avg': test_results.get('mean_pf_crps_state_avg', float('nan')),
                'std_pf_crps_state_avg': test_results.get('std_pf_crps_state_avg', float('nan')),
                'mean_pf_crps_pca_avg': test_results.get('mean_pf_crps_pca_avg', float('nan')),
                'std_pf_crps_pca_avg': test_results.get('std_pf_crps_pca_avg', float('nan')),
                'mean_pf_crps_state_dim1': test_results.get('mean_pf_crps_state_dim1', float('nan')),
                'std_pf_crps_state_dim1': test_results.get('std_pf_crps_state_dim1', float('nan')),
                'mean_pf_crps_state_dim2': test_results.get('mean_pf_crps_state_dim2', float('nan')),
                'std_pf_crps_state_dim2': test_results.get('std_pf_crps_state_dim2', float('nan')),
                'mean_pf_crps_state_dim3': test_results.get('mean_pf_crps_state_dim3', float('nan')),
                'std_pf_crps_state_dim3': test_results.get('std_pf_crps_state_dim3', float('nan')),
                'mean_pf_crps_pca_dim1': test_results.get('mean_pf_crps_pca_dim1', float('nan')),
                'std_pf_crps_pca_dim1': test_results.get('std_pf_crps_pca_dim1', float('nan')),
                'mean_pf_crps_pca_dim2': test_results.get('mean_pf_crps_pca_dim2', float('nan')),
                'std_pf_crps_pca_dim2': test_results.get('std_pf_crps_pca_dim2', float('nan')),
                'mean_pf_crps_pca_dim3': test_results.get('mean_pf_crps_pca_dim3', float('nan')),
                'std_pf_crps_pca_dim3': test_results.get('std_pf_crps_pca_dim3', float('nan')),
                'mean_pf_rcrps': test_results.get('mean_pf_rcrps', float('nan')),
                'std_pf_rcrps': test_results.get('std_pf_rcrps', float('nan')),
                'valid_percent': test_results.get('no_nan_percent', 0.0),
                'pf_cov_diff': test_results.get('mean_pf_cov_diff', float('nan')),
                'pf_rcov_diff': test_results.get('mean_pf_rcov_diff', float('nan')),
                'pf_rmse': test_results.get('mean_pf_rmse', float('nan')),
                'pf_rrmse': test_results.get('mean_pf_rrmse', float('nan')),
                'mean_pf_energy_distance': test_results.get('mean_pf_energy_distance', float('nan')),
                'std_pf_energy_distance': test_results.get('std_pf_energy_distance', float('nan')),
                'se_pf_energy_distance': test_results.get('se_pf_energy_distance', float('nan')),
                'mean_pf_energy_distance_traj': test_results.get('mean_pf_energy_distance_traj', float('nan')),
                'std_pf_energy_distance_traj': test_results.get('std_pf_energy_distance_traj', float('nan')),
                'pf_energy_distance_valid_trajectories': test_results.get(
                    'pf_energy_distance_valid_trajectories', 0
                ),
                'mean_pf_energy_distance_by_group': test_results.get('mean_pf_energy_distance_by_group', None),
                'std_pf_energy_distance_by_group': test_results.get('std_pf_energy_distance_by_group', None),
                'se_pf_energy_distance_by_group': test_results.get('se_pf_energy_distance_by_group', None),
                'pf_energy_distance_valid_trajectories_by_group': test_results.get('pf_energy_distance_valid_trajectories_by_group', None),
                'pf_energy_distance_subsample_groups': test_results.get('pf_energy_distance_subsample_groups', None),
                'pf_energy_distance_num_groups': test_results.get('pf_energy_distance_num_groups', 0),
                'pf_energy_distance_subsample_group': test_results.get('pf_energy_distance_subsample_group', None),
                'loc_diff_dist': getattr(args, 'diff_dist', None),
                'mean_assim_time_w':test_results.get('assim_step_time_mean_weighted', float('nan')),
                'std_assim_time_w':test_results.get('assim_step_time_std_weighted', float('nan')),
                'mean_assim_time':test_results.get('assim_step_time_mean', float('nan')),
                'std_assim_time':test_results.get('assim_step_time_std', float('nan')),
            },
            'cp_load_path': getattr(args, 'cp_load_path', None),
            'sigma_y': getattr(args, 'sigma_y', None),
            'test_initialization': get_test_initialization_config(args),
            'time': t_inference,
            'test_results': test_results,
        }
        if str(args.v) == "StochasticMap":
            tensor_dict['stochastic_map_order'] = int(args.stochastic_map_order)
            tensor_dict['stochastic_map_regularization'] = float(
                args.stochastic_map_regularization
            )
            tensor_dict['stochastic_map_width_scale'] = float(
                args.stochastic_map_width_scale
            )
            tensor_dict['stochastic_map_newton_iterations'] = int(
                args.stochastic_map_newton_iterations
            )

        torch.save(tensor_dict, os.path.join(folder_name, f"output_records_{args.N}{save_suffix}.pt"))


from psef.utils.legacy import load_checkpoint, setup_optimizer_and_scheduler
from psef.training.legacy import (
    print_test_results_v2, set_models, test_linear_sampling_error, test_model_v2,
)
def _is_linear_uncertainty_request(args):
    return args.dataset == "linear" and args.v == "linear_sampling_error"


def _run_linear_evaluation(args):
    if args.v in ["EnKF", "LETKF"]:
        folder_name = os.path.join("save", f"benchmark_{args.dataset}_{args.sigma_y}_{args.v}")
        if not os.path.isdir(folder_name):
            os.makedirs(folder_name)
    else:
        folder_name = os.path.dirname(args.cp_load_path)
        if args.cp_load_path == "no":
            raise ValueError("The parameter cp_load_path is invalid.")

    with redirect_output(save_output=should_redirect_output(args), save_folder=folder_name, filename="test_output.txt"):
        if args.seed is not None and args.seed != "None":
            torch.manual_seed(int(args.seed))

        _, test_loader = get_dataloader(args)

        print(
            f"Test on {args.test_traj_num} trajectories with the length {args.test_steps} "
            f"and ensemble size {args.N}. Observation noise sigma_y={args.sigma_y}."
        )

        model_list = set_models(args)
        optimizer, scheduler = setup_optimizer_and_scheduler(model_list, args)
        if args.cp_load_path != "no":
            load_checkpoint(
                model_list,
                None,
                None,
                filename=args.cp_load_path,
                use_data_parallel=args.use_data_parallel,
            )

        print("Test NN Results")
        t_start = time.time()
        test_results = test_model_v2(
            test_loader,
            model_list,
            args,
            plot_figures=args.save_test_figures,
            fig_name=f'{folder_name}/test_{args.N}_0',
            save_pdf=False,
            infl=1,
            loc_radius=5,
        )
        print_test_results_v2(test_results)
        t_inference = time.time() - t_start
        print(f"Inference finished with time {t_inference: .2f}s.")

        tensor_dict = {
            'nn': {
                'mean_rmse': test_results.get('mean_rmse', float('nan')),
                'std_rmse': test_results.get('std_rmse', float('nan')),
                'mean_rrmse': test_results.get('mean_rrmse', float('nan')),
                'std_rrmse': test_results.get('std_rrmse', float('nan')),
                'mean_es1': test_results.get('mean_es1', float('nan')),
                'std_es1': test_results.get('std_es1', float('nan')),
                'mean_res1': test_results.get('mean_res1', float('nan')),
                'std_res1': test_results.get('std_res1', float('nan')),
                'mean_w2_diff': test_results.get('mean_w2_diff', float('nan')),
                'std_w2_diff': test_results.get('std_w2_diff', float('nan')),
                'valid_percent': test_results.get('no_nan_percent', 0.0),
                'min_m_norm': test_results.get('min_m_norm', float('nan')),
                'max_m_norm': test_results.get('max_m_norm', float('nan')),
                'loc_diff_dist': getattr(args, 'diff_dist', None),
                'mean_assim_time_w': test_results.get('assim_step_time_mean_weighted', float('nan')),
                'std_assim_time_w': test_results.get('assim_step_time_std_weighted', float('nan')),
                'mean_assim_time': test_results.get('assim_step_time_mean', float('nan')),
                'std_assim_time': test_results.get('assim_step_time_std', float('nan')),
            },
            'cp_load_path': getattr(args, 'cp_load_path', None),
            'sigma_y': getattr(args, 'sigma_y', None),
            'time': t_inference,
            'test_results': test_results,
        }

        torch.save(tensor_dict, os.path.join(folder_name, f"output_records_{args.N}.pt"))

def _run_linear_uncertainty(args):
    folder_name = os.path.join("save", f"linear_unc_{args.sigma_y}")
    os.makedirs(folder_name, exist_ok=True)
    os.makedirs(os.path.join("save", "benchmark"), exist_ok=True)

    with redirect_output(save_output=should_redirect_output(args), save_folder=folder_name, filename="test_output.txt"):
        if args.seed is not None and args.seed != "None":
            torch.manual_seed(int(args.seed))

        test_loader = get_dataloader(args, test_only=True)
        num_resamples = 100

        print(
            f"Test inherent linear sampling error on {args.test_traj_num} trajectories "
            f"with length {args.test_steps} and ensemble size {args.N}. "
            f"Averaging over {num_resamples} resamples per step. "
            f"Observation noise sigma_y={args.sigma_y}."
        )

        test_results = test_linear_sampling_error(test_loader, args, num_resamples)
        print_test_results_v2(test_results)

        torch.save(
            test_results,
            os.path.join(
                "save",
                "benchmark",
                f"linear_inherent_unc_N{args.N}_resample{num_resamples}_len{args.test_steps}_10rand.pt",
            ),
        )

def main():
    args = get_parameters()
    if _is_linear_uncertainty_request(args):
        _run_linear_uncertainty(args)
    elif args.dataset == "linear":
        _run_linear_evaluation(args)
    else:
        _run_classical_benchmark(args)

if __name__ == "__main__":
    main()
