import numpy as np
import time
import os
import re
import hashlib
import json
import warnings
from contextlib import nullcontext

import torch
import torch.nn as nn
import math
from config.dataset_info import DATASET_INFO

from psef.utils.legacy import L63, L96, rk4, DoublingMap1D
from psef.utils.legacy import AverageMeter, mystery_operator, get_mean_std, get_test_noise_generator
from psef.utils.legacy import post_process, mean0
from psef.plotting.visualization import (
    plot_particle_trajectories_with_histograms,
    plot_particle_trajectories,
    plot_and_test_point_clouds,
    plot_and_test_point_clouds_ring,
    plot_pf_initial_distribution,
    plot_linear_kalman_vs_method_2d,
    _compute_axis_limits,
    _compute_zoomed_ranges_from_fixed_3d,
)
from psef.filters.localization import dist2coeff, create_loc_mat, pairwise_distances
from psef.losses.scoring_rules import (
    PAPER_LOSSES,
    compute_circle_energy_score,
    compute_circle_energy_distance,
    unit_circle_embedding,
    compute_biased_energy_distance,
    compute_variogram_score,
    summarize_rank_histogram_counts_by_dim,
    summarize_rank_histogram_counts_by_trajectory,
    compute_loss,
    compute_es,
    compute_projected_quantile_crps_components,
    compute_ensemble_rank_histogram,
    wasserstein2_multivariate_gaussian,
)
from psef.models.architectures import (
    NaiveNetwork,
    SetTransformer,
    Simple_MLP,
    init_last_linear_constant_output,
)
from psef.filters.benchmark_analysis import ensemble_kalman_filter_analysis, bootstrap_particle_filter_analysis, PF_WEIGHT_VERSION
from psef.filters.stochastic_map_filter import build_stochastic_map_structure_plan, stochastic_map_filter_analysis
from typing import Optional, List, Tuple, Dict, Any

from tqdm.auto import tqdm

L63_FIXED_LIMITS_3D = {
    "xlim": (-22.0, 22.0),
    "ylim": (-30.0, 30.0),
    "zlim": (0.0, 52.0),
}
DYNAMIC_FIXED_LIMITS_3D = {
    "lorenz63": L63_FIXED_LIMITS_3D,
    "lorenz96": {"xlim": (-15.0, 15.0), "ylim": (-15.0, 15.0), "zlim": (-15.0, 15.0)},
}
PF_CRPS_STATE_DIMS = 3
PF_CRPS_PCA_DIMS = 3
PF_POST_SUBSAMPLE_PARTICLE_THRESHOLD = 10_000
PF_POST_SUBSAMPLE_NUM_GROUPS = 4
PF_POST_SUBSAMPLE_GROUP_SIZE = 1_000


def _sample_true_obs_noise_like(ref_tensor: torch.Tensor, test_noise_gen: torch.Generator) -> torch.Tensor:
    """Sample noise for true-observation generation from the dedicated test generator."""
    noise = torch.randn(
        ref_tensor.shape,
        generator=test_noise_gen,
        device='cpu',
        dtype=torch.float32,
    )
    return noise.to(device=ref_tensor.device, dtype=ref_tensor.dtype)


def _get_dataset_default_obs_fn(dataset: str) -> str:
    """Get default obs_fn for dataset; fallback to identity."""
    dataset_key = str(dataset or "").lower()
    dataset_cfg = DATASET_INFO.get(dataset_key, {})
    return str(dataset_cfg.get("obs_fn", "identity") or "identity").lower()


def _resolve_obs_fn_for_pf_paths(args) -> str:
    """Resolve effective obs_fn used by PF path naming."""
    default_obs_fn = _get_dataset_default_obs_fn(getattr(args, "dataset", ""))
    obs_fn = str(getattr(args, "obs_fn", "default") or "default").lower()
    if obs_fn == "default":
        return default_obs_fn
    return obs_fn


def _get_dataset_plot_schedule(args) -> Tuple[int, int, Optional[int]]:
    """Return dataset-aware default snapshot plotting schedule."""
    dataset_key = str(getattr(args, "dataset", "")).lower()
    dataset_cfg = DATASET_INFO.get(dataset_key, {})

    start_step = getattr(args, "test_snapshot_start_step", None)
    if start_step is None:
        start_step = dataset_cfg.get("test_plot_start_step", 100)

    step_interval = getattr(args, "test_snapshot_interval", None)
    if step_interval is None:
        step_interval = dataset_cfg.get("test_plot_step_interval", 100)

    end_step = getattr(args, "test_snapshot_end_step", None)
    if end_step is not None:
        end_step = max(1, int(end_step))

    return max(1, int(start_step)), max(1, int(step_interval)), end_step


def _resolve_test_figure_prefix(
    args,
    fig_name: str,
    default_fig_name: Optional[str] = None,
    legacy_default_builder: Optional[Any] = None,
) -> str:
    """
    Resolve the output prefix for saved test/eval figures.

    - Default behavior: insert <test_figure_subdir>/ under the original fig_name directory.
      Example: save/foo/test_20_0 -> save/foo/figures/test_20_0
    - If test_figure_subdir == "": preserve the legacy fig_name behavior.
    - If legacy_default_builder is provided and fig_name is left at its default name,
      it is used only in the legacy mode above.
    """
    raw_fig_name = str(fig_name or default_fig_name or "figure")
    subdir = getattr(args, "test_figure_subdir", "figures")
    subdir = "" if subdir is None else str(subdir)

    if subdir == "":
        if (
            legacy_default_builder is not None
            and default_fig_name is not None
            and raw_fig_name == str(default_fig_name)
        ):
            return str(legacy_default_builder())
        return raw_fig_name

    normalized_fig_name = os.path.normpath(raw_fig_name)
    prefix_dir = os.path.dirname(normalized_fig_name)
    prefix_name = os.path.basename(normalized_fig_name)
    if prefix_name in {"", ".", os.path.sep}:
        prefix_name = str(default_fig_name or "figure")

    if prefix_dir in {"", "."}:
        output_dir = os.path.join(".", subdir)
    else:
        output_dir = os.path.join(prefix_dir, subdir)
    os.makedirs(output_dir, exist_ok=True)
    return os.path.join(output_dir, prefix_name)


def _pf_obs_fn_suffix(args) -> str:
    """
    Return obs_fn suffix for PF files/folders.
    - Default obs_fn for dataset => empty suffix.
    - Non-default obs_fn => _{obs_fn}.
    """
    default_obs_fn = _get_dataset_default_obs_fn(getattr(args, "dataset", ""))
    obs_fn = _resolve_obs_fn_for_pf_paths(args)
    if obs_fn == default_obs_fn:
        return ""
    safe_obs_fn = re.sub(r"[^0-9a-zA-Z._-]+", "-", obs_fn).strip("-")
    if safe_obs_fn == "":
        return ""
    return f"_{safe_obs_fn}"


def _build_pf_cache_filename(
    args,
    batch_size: int,
    traj_len: int,
    avg: bool = False,
    seed: Optional[int] = None,
) -> str:
    """Build PF cache filename with obs_fn suffix policy."""
    obs_suffix = _pf_obs_fn_suffix(args)
    base = (
        f"pf_results_sigma_y_{args.sigma_y}_batch_{batch_size}_len_{traj_len}_pfN_{args.pf_N}"
    )
    if avg:
        return f"{base}_avg{obs_suffix}.pt"
    seed_value = args.seed if seed is None else seed
    return f"{base}_{seed_value}{obs_suffix}.pt"


def _safe_pf_obs_fn_name(args) -> str:
    obs_fn = _resolve_obs_fn_for_pf_paths(args)
    safe_obs_fn = re.sub(r"[^0-9a-zA-Z._-]+", "-", str(obs_fn)).strip("-")
    return safe_obs_fn if safe_obs_fn else "unknown"


def _build_pf_cache_dir(args) -> str:
    cache_dir = os.path.join("data", str(args.dataset), f"pf_{_safe_pf_obs_fn_name(args)}")
    init_tag = get_test_initialization_tag(args)
    if init_tag:
        cache_dir = os.path.join(cache_dir, init_tag)
    return cache_dir


def _validate_pf_verification_cache(
    payload, path, first_batch, expected_batches=None, allow_legacy=False,
):
    """Reject obsolete BPF weights or incompatible trajectory/reference shapes."""
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"Invalid PF verification cache: {path}")
    if expected_batches is not None and len(payload) != expected_batches:
        raise ValueError(
            f"PF cache batch count mismatch in {path}: expected {expected_batches}, "
            f"found {len(payload)}. Use the matching test dataset and batch size."
        )
    time_steps, batch_size, state_dim = first_batch.shape
    legacy_warning_emitted = False
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid PF verification cache entry in {path} (batch {index}).")
        version = entry.get("pf_weight_version")
        if version is None and allow_legacy:
            if not legacy_warning_emitted:
                warnings.warn(
                    f"Using archived PF reference without weight-version metadata: {path}. "
                    "These particles may predate the corrected BPF weights; results reproduce "
                    "the archived reference and are not a corrected BPF comparison.",
                    UserWarning,
                    stacklevel=2,
                )
                legacy_warning_emitted = True
        elif version != PF_WEIGHT_VERSION:
            legacy_hint = (
                " For intentional archived-reference reproduction only, explicitly set "
                "--allow_legacy_pf_cache."
                if version is None else ""
            )
            raise ValueError(
                f"Outdated PF weights in {path} (batch {index}). Regenerate with "
                f"gen_pf_results.py; required pf_weight_version={PF_WEIGHT_VERSION}. "
                f"Reanalyzing an old cache cannot correct its posterior particles.{legacy_hint}"
            )
        means = entry.get("post_means", entry.get("means"))
        if (
            not torch.is_tensor(means)
            or means.ndim != 3
            or means.shape[0] != time_steps - 1
            or means.shape[2] != state_dim
            or not 0 < means.shape[1] <= batch_size
            or (index < len(payload) - 1 and means.shape[1] != batch_size)
        ):
            raise ValueError(
                f"PF posterior shape mismatch in {path} (batch {index}); expected "
                f"[T-1, B, D]=[{time_steps - 1}, {batch_size}, {state_dim}] "
                "with an optional shorter final batch."
            )
        cached_shape = tuple(means.shape)
        covs = entry.get("post_covs", entry.get("covs"))
        if covs is not None and (
            not torch.is_tensor(covs) or tuple(covs.shape) != cached_shape + (state_dim,)
        ):
            raise ValueError(f"PF posterior covariance shape mismatch in {path} (batch {index}).")
        quantiles = entry.get("post_quantiles")
        if quantiles is not None:
            probs = entry.get("quantile_probs")
            if (
                not torch.is_tensor(quantiles)
                or quantiles.ndim != 4
                or tuple(quantiles.shape[:3]) != cached_shape
                or not torch.is_tensor(probs)
                or probs.ndim != 1
                or probs.numel() != quantiles.shape[-1]
            ):
                raise ValueError(f"PF posterior quantile shape mismatch in {path} (batch {index}).")
        samples = entry.get("post_subsamples")
        if samples is not None and (
            not torch.is_tensor(samples)
            or samples.ndim != 5
            or tuple(samples.shape[:2]) != cached_shape[:2]
            or samples.shape[-1] != state_dim
            or samples.shape[2] <= 0
            or samples.shape[3] <= 0
        ):
            raise ValueError(f"PF posterior subsample shape mismatch in {path} (batch {index}).")


def _load_cached_pf_avg_results(loader, args):
    """
    Load PF cache used for verification.

    - If args.pf_verification_seed is None: load the averaged PF cache.
    - Otherwise: load the per-seed PF cache for that seed.
    """
    first_batch_for_shape = next(iter(loader))
    traj_len = first_batch_for_shape.shape[0]
    batch_size = first_batch_for_shape.shape[1]
    cache_dir = _build_pf_cache_dir(args)
    pf_verification_seed = getattr(args, "pf_verification_seed", 42)
    use_avg_cache = pf_verification_seed is None
    cache_filename = _build_pf_cache_filename(
        args,
        batch_size=batch_size,
        traj_len=traj_len,
        avg=use_avg_cache,
        seed=pf_verification_seed,
    )
    cache_filepath = os.path.join(cache_dir, cache_filename)

    if not os.path.exists(cache_filepath):
        cache_desc = "averaged" if use_avg_cache else f"seed={pf_verification_seed}"
        raise FileNotFoundError(
            f"Required PF verification cache ({cache_desc}) not found: {cache_filepath}. "
            f"(obs_fn={_resolve_obs_fn_for_pf_paths(args)}, "
            f"default_obs_fn={_get_dataset_default_obs_fn(args.dataset)}) "
            f"Please run generate_and_cache_pf_results() first."
        )
    print(f"Loading cached PF results ({'avg' if use_avg_cache else f'seed={pf_verification_seed}'}) from: {cache_filepath}")

    # New PF caches can contain several GiB of posterior subsamples.  Load the
    # archive on CPU (memory-mapped when supported), keep only that large field
    # there, and move the compact summary tensors used by existing verification
    # code to the requested device.
    try:
        cached_data = torch.load(
            cache_filepath,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    except (TypeError, RuntimeError, ValueError):
        try:
            cached_data = torch.load(cache_filepath, map_location="cpu", weights_only=True)
        except TypeError:
            cached_data = torch.load(cache_filepath, map_location="cpu")

    _validate_pf_verification_cache(
        cached_data,
        cache_filepath,
        first_batch_for_shape,
        expected_batches=len(loader) if hasattr(loader, "__len__") else None,
        allow_legacy=bool(getattr(args, "allow_legacy_pf_cache", False)),
    )
    expected_init_config = get_test_initialization_config(args)
    if expected_init_config["mode"] == "random":
        if not isinstance(cached_data, list) or not cached_data:
            raise ValueError(
                f"Random-initialization PF cache has invalid contents: {cache_filepath}"
            )
        expected_num_trajectories = int(expected_init_config["num_trajectories"])
        expected_state_dim = int(expected_init_config["state_dim"])
        if int(first_batch_for_shape.shape[-1]) != expected_state_dim:
            raise ValueError(
                "PF verification loader state dimension does not match the requested "
                "random-initialization plan."
            )
        if batch_size <= 0:
            raise ValueError("PF verification loader has an empty first batch.")
        expected_num_batches = math.ceil(expected_num_trajectories / batch_size)
        if len(cached_data) != expected_num_batches:
            raise ValueError(
                "PF cache batch count does not match the requested random-initialization "
                f"plan: expected {expected_num_batches}, found {len(cached_data)} "
                f"in {cache_filepath}."
            )

        expected_plan = _make_test_initialization_plan(
            args,
            num_trajectories=expected_num_trajectories,
            state_dim=expected_state_dim,
        )
        trajectory_start = 0
        for batch_index, entry in enumerate(cached_data):
            cached_init_config = (
                entry.get("test_initialization_config")
                if isinstance(entry, dict)
                else None
            )
            if cached_init_config != expected_init_config:
                raise ValueError(
                    "PF cache initialization metadata does not match the requested "
                    f"fixed-seed random plan (batch={batch_index}, file={cache_filepath})."
                )
            expected_batch_size = min(
                batch_size,
                expected_num_trajectories - trajectory_start,
            )
            expected_shape = (
                expected_batch_size,
                1,
                expected_state_dim,
            )
            cached_offset = entry.get("test_initialization_offset")
            cached_multiplier = entry.get("test_initialization_std_multiplier")
            if (
                not torch.is_tensor(cached_offset)
                or tuple(cached_offset.shape) != expected_shape
                or not torch.is_tensor(cached_multiplier)
                or tuple(cached_multiplier.shape) != expected_shape
            ):
                raise ValueError(
                    "PF cache initialization parameters have invalid shapes for the "
                    f"requested plan (batch={batch_index}, expected={expected_shape}, "
                    f"file={cache_filepath})."
                )

            trajectory_end = trajectory_start + expected_batch_size
            expected_offset = expected_plan["offsets"][
                trajectory_start:trajectory_end
            ].to(dtype=cached_offset.dtype)
            expected_offset = _clamp_to_open_interval(
                expected_offset,
                expected_init_config["mean_offset_low"],
                expected_init_config["mean_offset_high"],
            ).unsqueeze(1)
            expected_multiplier = expected_plan["std_multipliers"][
                trajectory_start:trajectory_end
            ].to(dtype=cached_multiplier.dtype)
            expected_multiplier = _clamp_to_open_interval(
                expected_multiplier,
                expected_init_config["std_multiplier_low"],
                expected_init_config["std_multiplier_high"],
            ).unsqueeze(1)
            if not torch.equal(cached_offset.cpu(), expected_offset.cpu()):
                raise ValueError(
                    "PF cache mean offsets do not match the requested fixed-seed "
                    f"random plan (batch={batch_index}, file={cache_filepath})."
                )
            if not torch.equal(cached_multiplier.cpu(), expected_multiplier.cpu()):
                raise ValueError(
                    "PF cache std multipliers do not match the requested fixed-seed "
                    f"random plan (batch={batch_index}, file={cache_filepath})."
                )
            trajectory_start = trajectory_end

        if trajectory_start != expected_num_trajectories:
            raise ValueError(
                "PF cache initialization parameters do not cover every requested "
                f"trajectory in {cache_filepath}."
            )

    if use_avg_cache and isinstance(cached_data, list):
        # Independent raw draws do not have an elementwise averaged meaning.
        # New averaged caches omit this key; also sanitize any avg file made by
        # an older analyzer that copied one seed's field through unchanged.
        for entry in cached_data:
            if isinstance(entry, dict):
                entry.pop("post_subsamples", None)

    def _move_value(value, parent_key=None):
        if torch.is_tensor(value):
            if parent_key == "post_subsamples":
                return value
            return value.to(device=args.device)
        if isinstance(value, dict):
            return {key: _move_value(item, parent_key=key) for key, item in value.items()}
        if isinstance(value, list):
            return [_move_value(item, parent_key=parent_key) for item in value]
        if isinstance(value, tuple):
            return tuple(_move_value(item, parent_key=parent_key) for item in value)
        return value

    return _move_value(cached_data)


def _setup_mixed_precision(args):
    """
    Configure mixed precision runtime once per process.

    Default is fp32 (disabled). Low precision modes are enabled only on CUDA.
    """
    if getattr(args, "_precision_runtime_configured", False):
        return

    precision = str(getattr(args, "precision", "fp32")).lower()
    device_is_cuda = isinstance(args.device, torch.device) and args.device.type == "cuda"

    args._amp_enabled = False
    args._amp_dtype = None
    args._grad_scaler = None

    if precision == "fp32":
        pass
    elif precision == "bf16":
        if device_is_cuda:
            args._amp_enabled = True
            args._amp_dtype = torch.bfloat16
            print("[INFO] AMP enabled with bf16 on CUDA.")
        else:
            print("[WARN] bf16 mixed precision is only enabled for CUDA in this project. Falling back to fp32.")
    elif precision == "fp16":
        if device_is_cuda:
            args._amp_enabled = True
            args._amp_dtype = torch.float16
            args._grad_scaler = torch.cuda.amp.GradScaler(enabled=True)
            print("[INFO] AMP enabled with fp16 on CUDA (GradScaler active).")
        else:
            print("[WARN] fp16 mixed precision requires CUDA. Falling back to fp32.")
    else:
        print(f"[WARN] Unknown precision '{precision}'. Falling back to fp32.")

    args._precision_runtime_configured = True


def _autocast_context(args):
    if getattr(args, "_amp_enabled", False):
        return torch.autocast(device_type="cuda", dtype=args._amp_dtype, enabled=True)
    return nullcontext()


def _backward_and_step(loss, optimizer, all_trainable_params, args):
    scaler = getattr(args, "_grad_scaler", None)
    if scaler is not None:
        scaler.scale(loss).backward()
        if all_trainable_params:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(all_trainable_params, max_norm=getattr(args, 'grad_clip_norm', 1.0))
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if all_trainable_params:
            nn.utils.clip_grad_norm_(all_trainable_params, max_norm=getattr(args, 'grad_clip_norm', 1.0))
        optimizer.step()


def _build_observation_plot_tensor(args, batch_v, obs_y_list):
    """Map observation-space tensors to state-space layout for plotting when possible."""
    obs_tensor = torch.stack(obs_y_list).squeeze(2)
    observations = torch.full_like(batch_v, float('nan'), device=batch_v.device)

    obs_coord_inds = getattr(args, 'obs_coord_inds', None)
    obs_inds = getattr(args, 'obs_inds', None)
    target_inds = obs_coord_inds if obs_coord_inds is not None else obs_inds

    if target_inds is not None:
        target_inds = torch.as_tensor(target_inds, device=batch_v.device, dtype=torch.long)
        if target_inds.numel() == obs_tensor.shape[-1]:
            observations[:, :, target_inds] = obs_tensor
        else:
            print(
                f"Warning: cannot scatter observations for plotting because "
                f"obs_dim={obs_tensor.shape[-1]} != number of coordinate indices={target_inds.numel()}."
            )
    else:
        print("Warning: no observation coordinate indices available; plotting observations as NaN.")

    return observations


def _sigma_y_sq_per_traj(sigma_y, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalize sigma_y into a per-trajectory variance vector with shape [B]."""
    sigma_y_tensor = torch.as_tensor(sigma_y, device=device, dtype=dtype)

    if sigma_y_tensor.ndim >= 1 and sigma_y_tensor.shape[0] == batch_size:
        sigma_y_vec = sigma_y_tensor.reshape(batch_size, -1)[:, 0]
        return sigma_y_vec * sigma_y_vec

    flat = sigma_y_tensor.reshape(-1)
    if flat.numel() == 1:
        return (flat[0] * flat[0]).expand(batch_size)
    if flat.numel() == batch_size:
        return flat * flat

    print(
        f"Warning: sigma_y shape {tuple(sigma_y_tensor.shape)} is not aligned with batch size {batch_size}. "
        "Falling back to sigma_y[0] for all trajectories."
    )
    return (flat[0] * flat[0]).expand(batch_size)


def _compute_traj_snr_var_from_hvalues(h_values: torch.Tensor, sigma_y) -> torch.Tensor:
    """
    Compute per-trajectory SNR_var from clean observation-space trajectories.

    Args:
        h_values: [T, B, d_obs], where h_values[t, b] = h(v_t^b).
        sigma_y: Scalar or per-trajectory observation noise std.

    Returns:
        Tensor with shape [B], each entry is SNR_var for one trajectory.
    """
    if h_values.ndim != 3:
        raise ValueError(f"h_values must have shape [T, B, d_obs], but got {tuple(h_values.shape)}.")

    _, batch_size, d_obs = h_values.shape
    mean_h = torch.nanmean(h_values, dim=0, keepdim=True)
    signal_var = torch.nanmean(torch.sum((h_values - mean_h) ** 2, dim=-1), dim=0)

    sigma_y_sq = _sigma_y_sq_per_traj(
        sigma_y=sigma_y,
        batch_size=batch_size,
        device=h_values.device,
        dtype=h_values.dtype,
    )
    denom = float(d_obs) * sigma_y_sq

    eps = torch.finfo(h_values.dtype).eps if torch.is_floating_point(h_values) else 1e-12
    snr_var = signal_var / torch.clamp(denom, min=eps)
    invalid = ~torch.isfinite(signal_var) | ~torch.isfinite(denom)
    snr_var = snr_var.masked_fill(invalid, float('nan'))
    return snr_var


def _select_plot_batch_index(ens_tensor: torch.Tensor) -> int:
    """Pick a trajectory index with the fewest NaN time steps for visualization."""
    if ens_tensor.ndim != 4 or ens_tensor.shape[1] == 0:
        return 0
    nan_per_step = torch.isnan(ens_tensor).any(dim=(2, 3))  # [T, B]
    nan_counts = nan_per_step.sum(dim=0)
    return int(torch.argmin(nan_counts).item())


def _get_pf_cached_post_means(entry: Dict[str, Any]) -> Optional[torch.Tensor]:
    if "post_means" in entry:
        return entry["post_means"]
    return entry.get("means", None)


def _get_pf_cached_post_covs(entry: Dict[str, Any]) -> Optional[torch.Tensor]:
    if "post_covs" in entry:
        return entry["post_covs"]
    return entry.get("covs", None)


def _get_pf_cached_mode_means(entry: Dict[str, Any], mode: str) -> Optional[torch.Tensor]:
    mode_key = str(mode).lower()
    if mode_key == "post":
        return _get_pf_cached_post_means(entry)
    if mode_key == "prior":
        return entry.get("prior_means", None)
    return entry.get(f"{mode_key}_means", None)


def _get_pf_cached_mode_covs(entry: Dict[str, Any], mode: str) -> Optional[torch.Tensor]:
    mode_key = str(mode).lower()
    if mode_key == "post":
        return _get_pf_cached_post_covs(entry)
    if mode_key == "prior":
        return entry.get("prior_covs", None)
    return entry.get(f"{mode_key}_covs", None)


def _get_pf_mode_pca_directions_from_covs(
    entry: Dict[str, Any],
    mode: str,
    max_dims: int = 3,
) -> Optional[torch.Tensor]:
    """
    Reconstruct PCA directions from cached PF covariances for a given mode.

    Returns:
        torch.Tensor with shape [Tm1, B, D, k], where k=min(max_dims, D),
        or None if the requested covariances are unavailable.
    """
    covs = _get_pf_cached_mode_covs(entry, mode)
    if covs is None or covs.ndim != 4:
        return None
    Tm1, B, D, D2 = covs.shape
    if D != D2 or D <= 0:
        return None

    k = min(int(max_dims), int(D))
    cov_flat = covs.to(torch.float32).reshape(-1, D, D)
    cov_flat = 0.5 * (cov_flat + cov_flat.transpose(-1, -2))
    _, eigvecs = torch.linalg.eigh(cov_flat)  # ascending eigenvalues
    eigvecs_desc = torch.flip(eigvecs, dims=(-1,))  # descending
    dirs = eigvecs_desc[:, :, :k]
    return dirs.view(Tm1, B, D, k)


def _get_pf_post_pca_directions_from_covs(entry: Dict[str, Any], max_dims: int = 3) -> Optional[torch.Tensor]:
    """
    Reconstruct PCA directions from cached PF post covariances.

    Returns:
        torch.Tensor with shape [Tm1, B, D, k], where k=min(max_dims, D),
        or None if post covariances are unavailable.
    """
    return _get_pf_mode_pca_directions_from_covs(entry, mode="post", max_dims=max_dims)


def _get_pf_cached_mode_pca_transform(
    entry: Dict[str, Any],
    mode: str,
    range_idx: int,
    bidx: int,
    max_dims: int = 2,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Return (mean, basis) for cached PF PCA coordinates at one step/batch item.

    - mean: [D]
    - basis: [D, k], k<=max_dims
    """
    means = _get_pf_cached_mode_means(entry, mode)
    dirs = _get_pf_mode_pca_directions_from_covs(entry, mode, max_dims=max_dims)
    if means is None or dirs is None:
        return None, None
    if means.ndim != 3 or dirs.ndim != 4:
        return None, None
    if not (0 <= range_idx < means.shape[0] and 0 <= bidx < means.shape[1]):
        return None, None
    if not (0 <= range_idx < dirs.shape[0] and 0 <= bidx < dirs.shape[1]):
        return None, None
    return means[range_idx, bidx], dirs[range_idx, bidx]


def _empty_pf_sed_breakdown(
    batch_size: int,
    device: torch.device,
    max_state_dims: int = PF_CRPS_STATE_DIMS,
    max_pca_dims: int = PF_CRPS_PCA_DIMS,
) -> Dict[str, torch.Tensor]:
    return {
        "overall": torch.full((batch_size,), float("nan"), device=device, dtype=torch.float32),
        "state_mean": torch.full((batch_size,), float("nan"), device=device, dtype=torch.float32),
        "pca_mean": torch.full((batch_size,), float("nan"), device=device, dtype=torch.float32),
        "state_dims": torch.full((batch_size, max_state_dims), float("nan"), device=device, dtype=torch.float32),
        "pca_dims": torch.full((batch_size, max_pca_dims), float("nan"), device=device, dtype=torch.float32),
    }


def _append_pf_sed_breakdown(all_results: Dict[str, torch.Tensor], pf_sed_breakdown: Dict[str, torch.Tensor]) -> None:
    all_results['pf_sed'] = torch.cat((all_results['pf_sed'], pf_sed_breakdown['overall']))
    all_results['pf_sed_state_mean'] = torch.cat((all_results['pf_sed_state_mean'], pf_sed_breakdown['state_mean']))
    all_results['pf_sed_pca_mean'] = torch.cat((all_results['pf_sed_pca_mean'], pf_sed_breakdown['pca_mean']))
    all_results['pf_sed_state_dims'] = torch.cat((all_results['pf_sed_state_dims'], pf_sed_breakdown['state_dims']), dim=0)
    all_results['pf_sed_pca_dims'] = torch.cat((all_results['pf_sed_pca_dims'], pf_sed_breakdown['pca_dims']), dim=0)


def _get_mean_std_or_nan(data_tensor: torch.Tensor) -> Tuple[float, float]:
    finite_mask = torch.isfinite(data_tensor)
    if not finite_mask.any():
        return float('nan'), float('nan')
    return get_mean_std(data_tensor[finite_mask])


def _safe_relative_ratio(numerator: torch.Tensor, denominator: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    denom_safe = torch.clamp(denominator, min=eps)
    ratio = numerator / denom_safe
    invalid = (~torch.isfinite(numerator)) | (~torch.isfinite(denominator)) | (denominator <= eps)
    return ratio.masked_fill(invalid, float("nan"))


def _compute_relative_metric_variants(
    step_metric: torch.Tensor,
    step_reference: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Return:
    - stepwise relative metric [T, B]: divide per step, preserve time dimension
    - trajwise relative metric [B]: divide trajectory-mean numerator by trajectory-mean denominator
    """
    step_rel = _safe_relative_ratio(step_metric, step_reference)
    traj_metric = torch.mean(step_metric, dim=0)
    traj_reference = torch.mean(step_reference, dim=0)
    traj_rel = _safe_relative_ratio(traj_metric, traj_reference)
    return step_rel, traj_rel


def _append_metric_step_matrix(
    existing_matrix: Optional[torch.Tensor],
    batch_step_values: torch.Tensor,
) -> torch.Tensor:
    """Append [T, B] step metrics as rows [B, T] so they can be masked by trajectory later."""
    if batch_step_values.ndim != 2:
        raise ValueError(f"batch_step_values must be [T,B], got {tuple(batch_step_values.shape)}")
    batch_rows = batch_step_values.transpose(0, 1).to(torch.float32)
    if existing_matrix is None:
        return batch_rows
    if existing_matrix.shape[1] != batch_rows.shape[1]:
        raise ValueError(
            f"Step metric length mismatch: existing T={existing_matrix.shape[1]} vs new T={batch_rows.shape[1]}"
        )
    return torch.cat((existing_matrix, batch_rows), dim=0)


def _get_masked_traj_metric_mean_std(
    values: Optional[torch.Tensor],
    valid_B_mask: Optional[torch.Tensor],
) -> Tuple[float, float]:
    if values is None or not torch.is_tensor(values) or values.numel() == 0:
        return float("nan"), float("nan")
    use_values = values
    if valid_B_mask is not None and values.shape[0] == valid_B_mask.shape[0]:
        use_values = values[valid_B_mask]
    return _get_mean_std_or_nan(use_values)


def _get_masked_step_metric_mean_std(
    step_matrix: Optional[torch.Tensor],
    valid_B_mask: Optional[torch.Tensor],
) -> Tuple[float, float]:
    if step_matrix is None or not torch.is_tensor(step_matrix) or step_matrix.numel() == 0:
        return float("nan"), float("nan")
    use_values = step_matrix
    if valid_B_mask is not None and step_matrix.shape[0] == valid_B_mask.shape[0]:
        use_values = step_matrix[valid_B_mask]
    return _get_mean_std_or_nan(use_values.reshape(-1))


def _add_relative_metric_summary_metrics(
    final_metrics: Dict[str, Any],
    all_results: Dict[str, Any],
    valid_B_mask: Optional[torch.Tensor],
    metric_key: str,
) -> None:
    step_mean, step_std = _get_masked_step_metric_mean_std(all_results.get(f"{metric_key}_step"), valid_B_mask)
    traj_mean, traj_std = _get_masked_traj_metric_mean_std(all_results.get(metric_key), valid_B_mask)

    final_metrics[f"mean_{metric_key}_step"] = step_mean
    final_metrics[f"std_{metric_key}_step"] = step_std
    final_metrics[f"mean_{metric_key}_traj"] = traj_mean
    final_metrics[f"std_{metric_key}_traj"] = traj_std

    # Backward-compatible aliases keep the historical traj-level definition.
    final_metrics[f"mean_{metric_key}"] = traj_mean
    final_metrics[f"std_{metric_key}"] = traj_std


def _add_pf_sed_summary_metrics(
    final_metrics: Dict[str, Any],
    all_results: Dict[str, torch.Tensor],
    valid_B_mask: Optional[torch.Tensor],
) -> None:
    if valid_B_mask is None:
        pf_total = all_results['pf_sed']
        pf_state_mean = all_results['pf_sed_state_mean']
        pf_pca_mean = all_results['pf_sed_pca_mean']
        pf_state_dims = all_results['pf_sed_state_dims']
        pf_pca_dims = all_results['pf_sed_pca_dims']
    else:
        pf_total = all_results['pf_sed'][valid_B_mask]
        pf_state_mean = all_results['pf_sed_state_mean'][valid_B_mask]
        pf_pca_mean = all_results['pf_sed_pca_mean'][valid_B_mask]
        pf_state_dims = all_results['pf_sed_state_dims'][valid_B_mask]
        pf_pca_dims = all_results['pf_sed_pca_dims'][valid_B_mask]

    final_metrics['mean_pf_sed'], final_metrics['std_pf_sed'] = _get_mean_std_or_nan(pf_total)
    final_metrics['mean_pf_sed_state_avg'], final_metrics['std_pf_sed_state_avg'] = _get_mean_std_or_nan(pf_state_mean)
    final_metrics['mean_pf_sed_pca_avg'], final_metrics['std_pf_sed_pca_avg'] = _get_mean_std_or_nan(pf_pca_mean)

    for d_idx in range(PF_CRPS_STATE_DIMS):
        mean_key = f'mean_pf_sed_state_dim{d_idx + 1}'
        std_key = f'std_pf_sed_state_dim{d_idx + 1}'
        final_metrics[mean_key], final_metrics[std_key] = _get_mean_std_or_nan(pf_state_dims[:, d_idx])

    for d_idx in range(PF_CRPS_PCA_DIMS):
        mean_key = f'mean_pf_sed_pca_dim{d_idx + 1}'
        std_key = f'std_pf_sed_pca_dim{d_idx + 1}'
        final_metrics[mean_key], final_metrics[std_key] = _get_mean_std_or_nan(pf_pca_dims[:, d_idx])

    # Backward-compatible aliases for downstream code still expecting CRPS key names.
    final_metrics['mean_pf_crps'] = final_metrics['mean_pf_sed']
    final_metrics['std_pf_crps'] = final_metrics['std_pf_sed']
    final_metrics['mean_pf_crps_state_avg'] = final_metrics['mean_pf_sed_state_avg']
    final_metrics['std_pf_crps_state_avg'] = final_metrics['std_pf_sed_state_avg']
    final_metrics['mean_pf_crps_pca_avg'] = final_metrics['mean_pf_sed_pca_avg']
    final_metrics['std_pf_crps_pca_avg'] = final_metrics['std_pf_sed_pca_avg']
    for d_idx in range(PF_CRPS_STATE_DIMS):
        final_metrics[f'mean_pf_crps_state_dim{d_idx + 1}'] = final_metrics[f'mean_pf_sed_state_dim{d_idx + 1}']
        final_metrics[f'std_pf_crps_state_dim{d_idx + 1}'] = final_metrics[f'std_pf_sed_state_dim{d_idx + 1}']
    for d_idx in range(PF_CRPS_PCA_DIMS):
        final_metrics[f'mean_pf_crps_pca_dim{d_idx + 1}'] = final_metrics[f'mean_pf_sed_pca_dim{d_idx + 1}']
        final_metrics[f'std_pf_crps_pca_dim{d_idx + 1}'] = final_metrics[f'std_pf_sed_pca_dim{d_idx + 1}']


def _compute_dynamic_quantile_sed_from_pf_post(
    ens_tensor: torch.Tensor,
    pf_entry: Dict[str, Any],
    max_state_dims: int = PF_CRPS_STATE_DIMS,
    max_pca_dims: int = PF_CRPS_PCA_DIMS,
    return_details: bool = False,
    dataset: Optional[str] = None,
) -> Any:
    """
    Compute dynamic quantile-based SED for one batch.

    Uses cached PF POST quantiles as truth and current ensemble particles as estimate.
    Returns either:
    - trajectory-level total SED averaged over time, shape [B], or
    - a dict with per-trajectory state/PCA breakdowns when `return_details=True`.
    """
    empty_output = _empty_pf_sed_breakdown(
        batch_size=int(ens_tensor.shape[1]),
        device=ens_tensor.device,
        max_state_dims=max_state_dims,
        max_pca_dims=max_pca_dims,
    )
    if ens_tensor.ndim != 4 or ens_tensor.shape[0] <= 1:
        return empty_output if return_details else empty_output["overall"]

    q_probs = pf_entry.get("quantile_probs", None)
    post_quantiles = pf_entry.get("post_quantiles", None)
    if q_probs is None or post_quantiles is None:
        return empty_output if return_details else empty_output["overall"]

    ens_post = ens_tensor[1:]  # align with PF post cache indexed by assimilation steps
    q_probs = torch.as_tensor(q_probs, device=ens_post.device, dtype=torch.float32)
    post_quantiles = torch.as_tensor(post_quantiles, device=ens_post.device, dtype=torch.float32)
    post_pca_quantiles = pf_entry.get("post_pca_quantiles", None)
    if post_pca_quantiles is not None:
        post_pca_quantiles = torch.as_tensor(post_pca_quantiles, device=ens_post.device, dtype=torch.float32)
    pca_dirs = _get_pf_post_pca_directions_from_covs(pf_entry, max_dims=max_pca_dims)
    if pca_dirs is not None:
        pca_dirs = pca_dirs.to(device=ens_post.device, dtype=ens_post.dtype)

    t_use = min(int(ens_post.shape[0]), int(post_quantiles.shape[0]))
    b_use = min(int(ens_post.shape[1]), int(post_quantiles.shape[1]))
    out = _empty_pf_sed_breakdown(
        batch_size=int(ens_post.shape[1]),
        device=ens_post.device,
        max_state_dims=max_state_dims,
        max_pca_dims=max_pca_dims,
    )
    if t_use <= 0 or b_use <= 0:
        return out if return_details else out["overall"]

    ens_use = ens_post[:t_use, :b_use]
    q_state_use = post_quantiles[:t_use, :b_use]
    pca_offsets_use = None

    q_pca_use = None
    dirs_use = None
    post_means = _get_pf_cached_post_means(pf_entry)
    if post_means is not None:
        post_means = torch.as_tensor(post_means, device=ens_post.device, dtype=ens_post.dtype)
    if dataset != "doubling1d" and post_pca_quantiles is not None and pca_dirs is not None and post_means is not None:
        t_use_pca = min(int(t_use), int(post_pca_quantiles.shape[0]), int(pca_dirs.shape[0]))
        b_use_pca = min(int(b_use), int(post_pca_quantiles.shape[1]), int(pca_dirs.shape[1]))
        t_use_pca = min(int(t_use_pca), int(post_means.shape[0]))
        b_use_pca = min(int(b_use_pca), int(post_means.shape[1]))
        if t_use_pca > 0 and b_use_pca > 0:
            ens_use = ens_post[:t_use_pca, :b_use_pca]
            q_state_use = post_quantiles[:t_use_pca, :b_use_pca]
            q_pca_use = post_pca_quantiles[:t_use_pca, :b_use_pca]
            dirs_use = pca_dirs[:t_use_pca, :b_use_pca]
            pca_offsets_use = post_means[:t_use_pca, :b_use_pca]

    try:
        crps_components = compute_projected_quantile_crps_components(
            ens_states=ens_use,
            state_truth_quantiles=q_state_use,
            quantile_probs=q_probs,
            pca_truth_quantiles=q_pca_use,
            pca_directions=dirs_use,
            pca_projection_offsets=pca_offsets_use,
            max_state_dims=max_state_dims,
            max_pca_dims=max_pca_dims,
            geometry="circle" if dataset == "doubling1d" else None,
        )
    except Exception as exc:
        print(f"Warning: failed to compute quantile SED from PF cache ({exc}). Returning NaN.")
        return out if return_details else out["overall"]

    overall_b = torch.nanmean(crps_components["overall_mean"], dim=0).to(torch.float32)
    state_mean_b = torch.nanmean(crps_components["state_mean"], dim=0).to(torch.float32)
    pca_mean_b = torch.nanmean(crps_components["pca_mean"], dim=0).to(torch.float32)

    b_eff = int(overall_b.shape[0])
    out["overall"][:b_eff] = overall_b
    out["state_mean"][:b_eff] = state_mean_b
    out["pca_mean"][:b_eff] = pca_mean_b

    state_scores = crps_components["state_scores"]
    if state_scores.shape[0] > 0:
        state_dim_scores = torch.nanmean(state_scores, dim=1).transpose(0, 1).to(torch.float32)
        out["state_dims"][:b_eff, :state_dim_scores.shape[1]] = state_dim_scores

    pca_scores = crps_components["pca_scores"]
    if pca_scores.shape[0] > 0:
        pca_dim_scores = torch.nanmean(pca_scores, dim=1).transpose(0, 1).to(torch.float32)
        out["pca_dims"][:b_eff, :pca_dim_scores.shape[1]] = pca_dim_scores

    return out if return_details else out["overall"]


def _compute_energy_score_step(
    ens_step: torch.Tensor,
    true_step: torch.Tensor,
    norm_p: float = 1,
) -> torch.Tensor:
    """Compute ES for one time step with inputs [B,N,D] and [B,D]."""
    if ens_step.ndim != 3 or true_step.ndim != 2:
        raise ValueError(
            f"Expected ens_step [B,N,D] and true_step [B,D], got "
            f"{tuple(ens_step.shape)} and {tuple(true_step.shape)}"
        )

    B, N, _ = ens_step.shape
    if true_step.shape[0] != B:
        raise ValueError(
            f"Batch mismatch: ens_step batch={B}, true_step batch={true_step.shape[0]}"
        )
    if N <= 1:
        return torch.zeros(B, device=ens_step.device, dtype=ens_step.dtype)

    true_expanded = true_step.unsqueeze(1)
    dist_to_true = torch.norm(ens_step - true_expanded, p=2, dim=-1)
    if norm_p != 1:
        dist_to_true = torch.pow(dist_to_true, norm_p)
    term_obs = torch.mean(dist_to_true, dim=1)

    pairwise_dist = torch.cdist(ens_step, ens_step, p=2)
    if norm_p != 1:
        pairwise_dist = torch.pow(pairwise_dist, norm_p)
    term_pair_expectation = torch.mean(pairwise_dist, dim=(1, 2))

    return term_obs - 0.5 * term_pair_expectation


def _prepare_pf_running_metric_cache(
    pf_entry: Dict[str, Any],
    device: torch.device,
    ens_dtype: torch.dtype,
    max_pca_dims: int = PF_CRPS_PCA_DIMS,
) -> Dict[str, Optional[torch.Tensor]]:
    """Materialize PF cache tensors once per batch for running test metrics."""
    out: Dict[str, Optional[torch.Tensor]] = {
        "q_probs": None,
        "post_quantiles": None,
        "post_pca_quantiles": None,
        "pca_dirs": None,
        "post_means": None,
    }

    q_probs = pf_entry.get("quantile_probs", None)
    post_quantiles = pf_entry.get("post_quantiles", None)
    if q_probs is None or post_quantiles is None:
        return out

    out["q_probs"] = torch.as_tensor(q_probs, device=device, dtype=torch.float32)
    out["post_quantiles"] = torch.as_tensor(post_quantiles, device=device, dtype=torch.float32)

    post_pca_quantiles = pf_entry.get("post_pca_quantiles", None)
    if post_pca_quantiles is not None:
        out["post_pca_quantiles"] = torch.as_tensor(post_pca_quantiles, device=device, dtype=torch.float32)

    pca_dirs = _get_pf_post_pca_directions_from_covs(pf_entry, max_dims=max_pca_dims)
    if pca_dirs is not None:
        out["pca_dirs"] = pca_dirs.to(device=device, dtype=ens_dtype)

    post_means = _get_pf_cached_post_means(pf_entry)
    if post_means is not None:
        out["post_means"] = torch.as_tensor(post_means, device=device, dtype=ens_dtype)

    return out


def _compute_dynamic_quantile_sed_from_pf_post_step(
    ens_step: torch.Tensor,
    pf_metric_cache: Dict[str, Optional[torch.Tensor]],
    step_idx: int,
    max_state_dims: int = PF_CRPS_STATE_DIMS,
    max_pca_dims: int = PF_CRPS_PCA_DIMS,
    return_details: bool = False,
    dataset: Optional[str] = None,
) -> Any:
    """Stepwise version of PF-SED used by running test metrics."""
    out = _empty_pf_sed_breakdown(
        batch_size=int(ens_step.shape[0]),
        device=ens_step.device,
        max_state_dims=max_state_dims,
        max_pca_dims=max_pca_dims,
    )
    if ens_step.ndim != 3:
        return out if return_details else out["overall"]
    if not torch.isfinite(ens_step).all(dim=(1, 2)).any():
        return out if return_details else out["overall"]

    q_probs = pf_metric_cache.get("q_probs", None)
    post_quantiles = pf_metric_cache.get("post_quantiles", None)
    if q_probs is None or post_quantiles is None:
        return out if return_details else out["overall"]

    if not (0 <= int(step_idx) < int(post_quantiles.shape[0])):
        return out if return_details else out["overall"]

    b_use = min(int(ens_step.shape[0]), int(post_quantiles.shape[1]))
    if b_use <= 0:
        return out if return_details else out["overall"]

    ens_use = ens_step[:b_use].unsqueeze(0)
    q_state_use = post_quantiles[step_idx:step_idx + 1, :b_use]
    q_pca_use = None
    dirs_use = None
    pca_offsets_use = None

    post_pca_quantiles = pf_metric_cache.get("post_pca_quantiles", None)
    pca_dirs = pf_metric_cache.get("pca_dirs", None)
    post_means = pf_metric_cache.get("post_means", None)
    if (
        dataset != "doubling1d"
        and post_pca_quantiles is not None
        and pca_dirs is not None
        and post_means is not None
        and 0 <= int(step_idx) < int(post_pca_quantiles.shape[0])
        and 0 <= int(step_idx) < int(pca_dirs.shape[0])
        and 0 <= int(step_idx) < int(post_means.shape[0])
    ):
        b_use_pca = min(
            b_use,
            int(post_pca_quantiles.shape[1]),
            int(pca_dirs.shape[1]),
            int(post_means.shape[1]),
        )
        if b_use_pca > 0:
            ens_use = ens_step[:b_use_pca].unsqueeze(0)
            q_state_use = post_quantiles[step_idx:step_idx + 1, :b_use_pca]
            q_pca_use = post_pca_quantiles[step_idx:step_idx + 1, :b_use_pca]
            dirs_use = pca_dirs[step_idx:step_idx + 1, :b_use_pca]
            pca_offsets_use = post_means[step_idx:step_idx + 1, :b_use_pca]

    try:
        crps_components = compute_projected_quantile_crps_components(
            ens_states=ens_use,
            state_truth_quantiles=q_state_use,
            quantile_probs=q_probs,
            pca_truth_quantiles=q_pca_use,
            pca_directions=dirs_use,
            pca_projection_offsets=pca_offsets_use,
            max_state_dims=max_state_dims,
            max_pca_dims=max_pca_dims,
            geometry="circle" if dataset == "doubling1d" else None,
        )
    except Exception as exc:
        print(f"Warning: failed to compute stepwise quantile SED from PF cache ({exc}). Returning NaN.")
        return out if return_details else out["overall"]

    overall_b = crps_components["overall_mean"][0].to(torch.float32)
    state_mean_b = crps_components["state_mean"][0].to(torch.float32)
    pca_mean_b = crps_components["pca_mean"][0].to(torch.float32)

    b_eff = int(overall_b.shape[0])
    out["overall"][:b_eff] = overall_b
    out["state_mean"][:b_eff] = state_mean_b
    out["pca_mean"][:b_eff] = pca_mean_b

    state_scores = crps_components["state_scores"]
    if state_scores.shape[0] > 0:
        state_dim_scores = state_scores[:, 0, :].transpose(0, 1).to(torch.float32)
        out["state_dims"][:b_eff, :state_dim_scores.shape[1]] = state_dim_scores

    pca_scores = crps_components["pca_scores"]
    if pca_scores.shape[0] > 0:
        pca_dim_scores = pca_scores[:, 0, :].transpose(0, 1).to(torch.float32)
        out["pca_dims"][:b_eff, :pca_dim_scores.shape[1]] = pca_dim_scores

    return out if return_details else out["overall"]


def _init_running_test_batch_metrics() -> Dict[str, List[torch.Tensor]]:
    return {
        "rmse": [],
        "rms": [],
        "es1": [],
        "vs": [],
        "truth_norm": [],
        "pf_sed": [],
        "pf_sed_state_mean": [],
        "pf_sed_pca_mean": [],
        "pf_sed_state_dims": [],
        "pf_sed_pca_dims": [],
    }


def _record_running_test_batch_step(
    metric_store: Dict[str, List[torch.Tensor]],
    ens_step: torch.Tensor,
    true_step: torch.Tensor,
    pf_sed_breakdown: Optional[Dict[str, torch.Tensor]] = None,
    vs_p: float = 1.0,
    geometry: Optional[str] = None,
    dataset: Optional[str] = None,
) -> None:
    """Record one step of test metrics without storing the full trajectory ensemble."""
    if ens_step.ndim != 3 or true_step.ndim != 2:
        raise ValueError(
            f"Expected ens_step [B,N,D] and true_step [B,D], got "
            f"{tuple(ens_step.shape)} and {tuple(true_step.shape)}"
        )

    metric_ens_step, metric_true_step = _prepare_test_metric_geometry(
        ens_states=ens_step,
        true_states=true_step,
        geometry=geometry,
        dataset=dataset,
    )
    step_ens = metric_ens_step.unsqueeze(0)
    step_truth = metric_true_step.unsqueeze(0)
    finite_rows = torch.isfinite(ens_step).all(dim=(1, 2))
    if not finite_rows.any():
        nan_vec = torch.full((ens_step.shape[0],), float("nan"), device=ens_step.device, dtype=torch.float32)
        rms_step = torch.sqrt(torch.mean(metric_true_step ** 2, dim=-1))
        truth_norm_step = torch.norm(metric_true_step, p=2, dim=-1)

        metric_store["rmse"].append(nan_vec)
        metric_store["rms"].append(rms_step.to(torch.float32))
        metric_store["es1"].append(nan_vec)
        metric_store["vs"].append(nan_vec)
        metric_store["truth_norm"].append(truth_norm_step.to(torch.float32))

        if pf_sed_breakdown is not None:
            metric_store["pf_sed"].append(pf_sed_breakdown["overall"].to(torch.float32))
            metric_store["pf_sed_state_mean"].append(pf_sed_breakdown["state_mean"].to(torch.float32))
            metric_store["pf_sed_pca_mean"].append(pf_sed_breakdown["pca_mean"].to(torch.float32))
            metric_store["pf_sed_state_dims"].append(pf_sed_breakdown["state_dims"].to(torch.float32))
            metric_store["pf_sed_pca_dims"].append(pf_sed_breakdown["pca_dims"].to(torch.float32))
        return

    ens_mean = torch.mean(metric_ens_step, dim=1)
    rmse_step = torch.sqrt(torch.mean((ens_mean - metric_true_step) ** 2, dim=-1))
    rms_step = torch.sqrt(torch.mean(metric_true_step ** 2, dim=-1))
    if geometry == "circle" or dataset == "doubling1d":
        es1_step = compute_circle_energy_score(ens_step, true_step).to(torch.float32)
    else:
        es1_step = _compute_energy_score_step(
            ens_step=metric_ens_step,
            true_step=metric_true_step,
            norm_p=1,
        ).to(torch.float32)
    vs_step = compute_variogram_score(step_ens, step_truth, p=vs_p)[0].to(torch.float32)
    truth_norm_step = torch.norm(metric_true_step, p=2, dim=-1)

    metric_store["rmse"].append(rmse_step.to(torch.float32))
    metric_store["rms"].append(rms_step.to(torch.float32))
    metric_store["es1"].append(es1_step)
    metric_store["vs"].append(vs_step)
    metric_store["truth_norm"].append(truth_norm_step.to(torch.float32))

    if pf_sed_breakdown is not None:
        metric_store["pf_sed"].append(pf_sed_breakdown["overall"].to(torch.float32))
        metric_store["pf_sed_state_mean"].append(pf_sed_breakdown["state_mean"].to(torch.float32))
        metric_store["pf_sed_pca_mean"].append(pf_sed_breakdown["pca_mean"].to(torch.float32))
        metric_store["pf_sed_state_dims"].append(pf_sed_breakdown["state_dims"].to(torch.float32))
        metric_store["pf_sed_pca_dims"].append(pf_sed_breakdown["pca_dims"].to(torch.float32))


def _finalize_running_test_batch_metrics(
    metric_store: Dict[str, List[torch.Tensor]],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Convert stepwise metric lists back into the trajectory-level summaries used by test code."""
    def _stack_steps(key: str) -> torch.Tensor:
        values = metric_store.get(key, [])
        if len(values) == 0:
            return torch.empty((0, batch_size), device=device, dtype=torch.float32)
        return torch.stack(values, dim=0).to(device=device, dtype=torch.float32)

    def _stack_steps_with_tail(key: str, tail_shape: Tuple[int, ...]) -> torch.Tensor:
        values = metric_store.get(key, [])
        if len(values) == 0:
            return torch.empty((0, batch_size, *tail_shape), device=device, dtype=torch.float32)
        return torch.stack(values, dim=0).to(device=device, dtype=torch.float32)

    rmse_steps = _stack_steps("rmse")
    rms_steps = _stack_steps("rms")
    es1_steps = _stack_steps("es1")
    vs_steps = _stack_steps("vs")
    truth_norm_steps = _stack_steps("truth_norm")

    rrmse_step_vals, rrmse_val = _compute_relative_metric_variants(
        step_metric=rmse_steps,
        step_reference=rms_steps,
    )
    res1_step_vals, res1_val = _compute_relative_metric_variants(
        step_metric=es1_steps,
        step_reference=truth_norm_steps,
    )

    pf_sed_steps = _stack_steps("pf_sed")
    if pf_sed_steps.shape[0] > 0:
        pf_sed_breakdown = _empty_pf_sed_breakdown(
            batch_size=batch_size,
            device=device,
            max_state_dims=PF_CRPS_STATE_DIMS,
            max_pca_dims=PF_CRPS_PCA_DIMS,
        )
        pf_sed_breakdown["overall"] = torch.nanmean(pf_sed_steps, dim=0)
        pf_sed_breakdown["state_mean"] = torch.nanmean(_stack_steps("pf_sed_state_mean"), dim=0)
        pf_sed_breakdown["pca_mean"] = torch.nanmean(_stack_steps("pf_sed_pca_mean"), dim=0)
        pf_sed_breakdown["state_dims"] = torch.nanmean(
            _stack_steps_with_tail("pf_sed_state_dims", (PF_CRPS_STATE_DIMS,)),
            dim=0,
        )
        pf_sed_breakdown["pca_dims"] = torch.nanmean(
            _stack_steps_with_tail("pf_sed_pca_dims", (PF_CRPS_PCA_DIMS,)),
            dim=0,
        )
    else:
        pf_sed_breakdown = _empty_pf_sed_breakdown(
            batch_size=batch_size,
            device=device,
            max_state_dims=PF_CRPS_STATE_DIMS,
            max_pca_dims=PF_CRPS_PCA_DIMS,
        )

    return {
        "rmse_steps": rmse_steps,
        "rms_steps": rms_steps,
        "rrmse_step_vals": rrmse_step_vals,
        "rrmse_val": rrmse_val,
        "rmse_val": torch.mean(rmse_steps, dim=0),
        "rms_val": torch.mean(rms_steps, dim=0),
        "es1_steps": es1_steps,
        "es1_val": torch.mean(es1_steps, dim=0),
        "vs_steps": vs_steps,
        "vs_val": torch.mean(vs_steps, dim=0),
        "truth_norm_steps": truth_norm_steps,
        "res1_step_vals": res1_step_vals,
        "res1_val": res1_val,
        "pf_sed_breakdown": pf_sed_breakdown,
    }


def _get_pf_cached_range_int(entry: Dict[str, Any], mode: str, range_idx: int, bidx: int, pad_int: int = 5) -> Optional[torch.Tensor]:
    key_int = f"{mode}_range_int"
    if key_int in entry:
        tensor = entry[key_int]
        if tensor.ndim == 4 and 0 <= range_idx < tensor.shape[0] and 0 <= bidx < tensor.shape[1]:
            return tensor[range_idx, bidx]

    key_q = f"{mode}_range_q01_q99"
    if key_q in entry:
        q_tensor = entry[key_q]
        if q_tensor.ndim == 4 and 0 <= range_idx < q_tensor.shape[0] and 0 <= bidx < q_tensor.shape[1]:
            qvals = q_tensor[range_idx, bidx].to(torch.float32)
            low = torch.floor(qvals[:, 0]) - int(pad_int)
            high = torch.ceil(qvals[:, 1]) + int(pad_int)
            return torch.stack((low, high), dim=-1).to(torch.int32)
    return None


def _get_pf_cached_pca_range_int(entry: Dict[str, Any], mode: str, range_idx: int, bidx: int, pad_int: int = 5) -> Optional[torch.Tensor]:
    def _validate_and_slice_pca_range(v: torch.Tensor) -> Optional[torch.Tensor]:
        arr = torch.as_tensor(v)
        if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
            return None
        arr2 = arr[:2, :2]
        arr2_f = arr2.to(torch.float32)
        if not torch.isfinite(arr2_f).all():
            return None
        if not torch.all(arr2_f[:, 1] > arr2_f[:, 0]):
            return None
        return arr2.to(torch.int32)

    key_int = f"{mode}_pca_range_int"
    if key_int in entry:
        tensor = entry[key_int]
        if torch.is_tensor(tensor) and tensor.ndim == 4 and 0 <= range_idx < tensor.shape[0] and 0 <= bidx < tensor.shape[1]:
            parsed = _validate_and_slice_pca_range(tensor[range_idx, bidx])
            if parsed is not None:
                return parsed

    key_q = f"{mode}_pca_range_q01_q99"
    if key_q in entry:
        q_tensor = entry[key_q]
        if torch.is_tensor(q_tensor) and q_tensor.ndim == 4 and 0 <= range_idx < q_tensor.shape[0] and 0 <= bidx < q_tensor.shape[1]:
            qvals = torch.as_tensor(q_tensor[range_idx, bidx]).to(torch.float32)
            if qvals.ndim == 2 and qvals.shape[0] >= 2 and qvals.shape[1] >= 2 and torch.isfinite(qvals[:2, :2]).all():
                low = torch.floor(qvals[:2, 0]) - int(pad_int)
                high = torch.ceil(qvals[:2, 1]) + int(pad_int)
                if torch.all(high > low):
                    return torch.stack((low, high), dim=-1).to(torch.int32)
    return None


def _get_pf_cached_quantile_block(
    entry: Dict[str, Any],
    key: str,
    range_idx: int,
    bidx: int,
) -> Optional[torch.Tensor]:
    if key not in entry:
        return None
    tensor = entry[key]
    if tensor.ndim < 4:
        return None
    if not (0 <= range_idx < tensor.shape[0] and 0 <= bidx < tensor.shape[1]):
        return None
    return tensor[range_idx, bidx]


def _resolve_snapshot_steps_for_plot(args, total_steps: int) -> List[int]:
    if total_steps <= 1:
        return []
    snapshot_steps = getattr(args, "test_snapshot_steps", None)
    if snapshot_steps is None:
        start_step, step_interval, end_step = _get_dataset_plot_schedule(args)
        effective_end = total_steps - 1 if end_step is None else min(total_steps - 1, int(end_step))
        snapshot_steps = list(range(start_step, effective_end + 1, step_interval))
        if len(snapshot_steps) == 0:
            snapshot_steps = [max(1, total_steps - 1)]
    valid = []
    for step in snapshot_steps:
        s = int(step)
        if 1 <= s < total_steps and s not in valid:
            valid.append(s)
    return valid


def _plot_pf_style_projections_from_cache(
    args,
    ens_post_tensor: torch.Tensor,
    ens_prior_tensor: Optional[torch.Tensor],
    true_tensor: torch.Tensor,
    pf_entry: Dict[str, Any],
    fig_name: str,
    plot_batch_indices: List[int],
    batch_start_index: int = 0,
    global_index_naming: bool = False,
):
    if ens_post_tensor.ndim != 4 or ens_post_tensor.shape[0] <= 1 or ens_post_tensor.shape[1] == 0:
        return
    if ens_prior_tensor is None or ens_prior_tensor.ndim != 4 or ens_prior_tensor.shape[0] <= 1:
        return

    plot_steps = _resolve_snapshot_steps_for_plot(args, total_steps=ens_post_tensor.shape[0])
    if len(plot_steps) == 0:
        return

    for bidx in plot_batch_indices:
        if not (0 <= int(bidx) < ens_post_tensor.shape[1]):
            continue
        b = int(bidx)
        idx_tag = f"g{batch_start_index + b}" if global_index_naming else f"b{b}"
        for step_label in plot_steps:
            prior_cloud = ens_prior_tensor[step_label, b:b + 1, :, :]
            post_cloud = ens_post_tensor[step_label, b:b + 1, :, :]
            true_state = true_tensor[step_label, b, :].detach().cpu()
            range_idx = step_label - 1
            prior_range_int = _get_pf_cached_range_int(
                pf_entry, mode="prior", range_idx=range_idx, bidx=b,
                pad_int=int(getattr(args, "pf_range_pad_int", 5))
            )
            post_range_int = _get_pf_cached_range_int(
                pf_entry, mode="post", range_idx=range_idx, bidx=b,
                pad_int=int(getattr(args, "pf_range_pad_int", 5))
            )
            prior_pca_range_int = _get_pf_cached_pca_range_int(
                pf_entry, mode="prior", range_idx=range_idx, bidx=b,
                pad_int=int(getattr(args, "pf_range_pad_int", 5))
            )
            post_pca_range_int = _get_pf_cached_pca_range_int(
                pf_entry, mode="post", range_idx=range_idx, bidx=b,
                pad_int=int(getattr(args, "pf_range_pad_int", 5))
            )
            q_probs = pf_entry.get("quantile_probs", None)
            prior_quantiles = _get_pf_cached_quantile_block(pf_entry, "prior_quantiles", range_idx=range_idx, bidx=b)
            post_quantiles = _get_pf_cached_quantile_block(pf_entry, "post_quantiles", range_idx=range_idx, bidx=b)
            prior_pca_quantiles = _get_pf_cached_quantile_block(pf_entry, "prior_pca_quantiles", range_idx=range_idx, bidx=b)
            post_pca_quantiles = _get_pf_cached_quantile_block(pf_entry, "post_pca_quantiles", range_idx=range_idx, bidx=b)
            prior_pca_mean, prior_pca_basis = _get_pf_cached_mode_pca_transform(
                pf_entry, mode="prior", range_idx=range_idx, bidx=b, max_dims=2
            )
            post_pca_mean, post_pca_basis = _get_pf_cached_mode_pca_transform(
                pf_entry, mode="post", range_idx=range_idx, bidx=b, max_dims=2
            )
            prefix = f"{fig_name}_{idx_tag}_step{step_label}"
            plot_and_test_point_clouds(
                args=args,
                prior_tensor=prior_cloud.detach().cpu(),
                posterior_tensor=post_cloud.detach().cpu(),
                num_samples_plot=min(1000000, int(getattr(args, "pf_N", post_cloud.shape[2]))),
                prefix=prefix,
                plot_indices=[0],
                history_traj=true_tensor[1:step_label + 1, b:b + 1, :].detach().cpu(),
                true_state=true_state,
                legend_in_figure=getattr(args, "legend_in_figure", False),
                prior_range_int=None if prior_range_int is None else prior_range_int.detach().cpu(),
                post_range_int=None if post_range_int is None else post_range_int.detach().cpu(),
                prior_pca_range_int=None if prior_pca_range_int is None else prior_pca_range_int.detach().cpu(),
                post_pca_range_int=None if post_pca_range_int is None else post_pca_range_int.detach().cpu(),
                quantile_probs=None if q_probs is None else torch.as_tensor(q_probs).detach().cpu(),
                prior_quantiles=None if prior_quantiles is None else prior_quantiles.detach().cpu()[:3],
                post_quantiles=None if post_quantiles is None else post_quantiles.detach().cpu()[:3],
                prior_pca_quantiles=None if prior_pca_quantiles is None else prior_pca_quantiles.detach().cpu(),
                post_pca_quantiles=None if post_pca_quantiles is None else post_pca_quantiles.detach().cpu(),
                scatter_size_scale=float(getattr(args, "test_pf_scatter_scale", 1.8)),
                prior_pca_source_tensor=prior_cloud.detach().cpu(),
                posterior_pca_source_tensor=post_cloud.detach().cpu(),
                prior_pca_mean=None if prior_pca_mean is None else prior_pca_mean.detach().cpu(),
                post_pca_mean=None if post_pca_mean is None else post_pca_mean.detach().cpu(),
                prior_pca_basis=None if prior_pca_basis is None else prior_pca_basis.detach().cpu(),
                post_pca_basis=None if post_pca_basis is None else post_pca_basis.detach().cpu(),
            )


def _safe_int_seed(seed_like, default: int = 0) -> int:
    """Convert seed-like value to int with a stable fallback."""
    if seed_like is None:
        return int(default)
    if isinstance(seed_like, str):
        sval = seed_like.strip().lower()
        if sval in {"", "none", "null"}:
            return int(default)
    try:
        return int(seed_like)
    except Exception:
        return int(default)


def _resolve_plot_batch_indices(args, batch_size: int, nan_counts: Optional[torch.Tensor] = None) -> List[int]:
    """
    Resolve batch indices for plotting from args.test_plot_index.

    Supported forms:
    - "adaptive": choose one index with fewest NaN steps
    - int/list/tuple of ints: use those indices (after bounds filtering)
    """
    if batch_size <= 0:
        return []

    cfg = getattr(args, "test_plot_index", [0])
    if isinstance(cfg, str) and cfg.lower() == "adaptive":
        if nan_counts is not None and nan_counts.numel() == batch_size:
            return [int(torch.argmin(nan_counts).item())]
        return [0]

    if isinstance(cfg, int):
        requested = [int(cfg)]
    elif isinstance(cfg, (list, tuple)):
        requested = [int(x) for x in cfg]
    else:
        requested = [0]

    valid = []
    for idx in requested:
        if 0 <= idx < batch_size and idx not in valid:
            valid.append(idx)

    if len(valid) == 0:
        print(
            f"Warning: no valid plot indices in test_plot_index={cfg} for batch_size={batch_size}. "
            "Falling back to [0]."
        )
        return [0]
    return valid


def _normalize_global_plot_indices(args) -> Tuple[str, List[int]]:
    """
    Normalize args.test_plot_index into either:
    - ("adaptive", [])
    - ("global", [global_idx0, global_idx1, ...])
    """
    cfg = getattr(args, "test_plot_index", [0])
    if isinstance(cfg, str) and cfg.lower() == "adaptive":
        return "adaptive", []

    if isinstance(cfg, int):
        requested = [int(cfg)]
    elif isinstance(cfg, (list, tuple)):
        requested = []
        for x in cfg:
            try:
                requested.append(int(x))
            except Exception:
                continue
    else:
        requested = [0]

    valid = []
    for idx in requested:
        if idx >= 0 and idx not in valid:
            valid.append(idx)

    if len(valid) == 0:
        print(f"Warning: invalid global test_plot_index={cfg}. Falling back to [0].")
        valid = [0]

    return "global", valid


def _resolve_global_plot_indices_for_batch(
    global_indices: List[int],
    batch_start_index: int,
    batch_size: int,
) -> List[int]:
    """Map global trajectory indices to local batch indices for current batch."""
    if batch_size <= 0:
        return []
    local = []
    batch_end = batch_start_index + batch_size
    for gidx in global_indices:
        if batch_start_index <= gidx < batch_end:
            lidx = int(gidx - batch_start_index)
            if lidx not in local:
                local.append(lidx)
    return local


def _get_lowdim_snapshot_indices(
    total_steps: int,
    start_step: int = 100,
    step_interval: int = 100,
    end_step: Optional[int] = None,
    step_offset: int = 0,
    explicit_step_labels: Optional[List[int]] = None,
):
    """Select snapshot indices using 1-based step labels."""
    if total_steps <= 0:
        return []

    min_label = max(1 + step_offset, int(start_step))
    max_label = total_steps + step_offset
    if end_step is not None:
        max_label = min(max_label, int(end_step))
    if min_label > max_label:
        min_label = max_label

    if explicit_step_labels is not None and len(explicit_step_labels) > 0:
        labels = []
        for lbl in explicit_step_labels:
            try:
                lbl_i = int(lbl)
            except (TypeError, ValueError):
                continue
            if min_label <= lbl_i <= max_label:
                labels.append(lbl_i)
        if len(labels) == 0:
            labels = [max_label]
    else:
        interval = max(1, int(step_interval))
        labels = list(range(min_label, max_label + 1, interval))
        if len(labels) == 0:
            labels = [max_label]

    # De-duplicate while preserving order.
    dedup_labels = []
    for lbl in labels:
        if lbl not in dedup_labels:
            dedup_labels.append(lbl)

    selected = []
    for lbl in dedup_labels:
        idx = lbl - 1 - step_offset
        if 0 <= idx < total_steps:
            selected.append((idx, lbl))
    return selected


def _plot_last_three_steps_ring(
    args,
    ens_traj,
    true_traj,
    observations,
    fig_name,
    step_offset: int = 0,
    plot_history: bool = False,
    legend_in_figure: bool = True,
    point_color: str = "red",
    snapshot_steps: Optional[List[int]] = None,
):
    """Use ring-mapped visualization for selected 3 low-dim slices."""
    T = ens_traj.shape[0]
    start_step, step_interval, end_step = _get_dataset_plot_schedule(args)
    selected_steps = _get_lowdim_snapshot_indices(
        T,
        start_step=start_step,
        step_interval=step_interval,
        end_step=end_step,
        step_offset=step_offset,
        explicit_step_labels=snapshot_steps,
    )
    for t_idx, step_label in selected_steps:
        obs_t = observations[t_idx]
        obs_input = obs_t if torch.isfinite(obs_t.reshape(-1)[:1]).all() else None
        history_traj = true_traj[: t_idx + 1].unsqueeze(1)  # [t+1, 1, d]

        plot_and_test_point_clouds_ring(
            args=args,
            tensor=ens_traj[t_idx : t_idx + 1],   # [1, N, d]
            num_samples_plot=min(ens_traj.shape[1], 10000),
            prefix=f"{fig_name}_slice_step{step_label}",
            point_color=point_color,
            observation=obs_input,
            true_state=true_traj[t_idx],
            plot_history=plot_history,
            plot_indices=[0],
            history_traj=history_traj,
            legend_in_figure=legend_in_figure,
        )


def _plot_last_three_steps_lowdim_generic(
    ens_traj,
    true_traj,
    observations,
    fig_name,
    save_pdf=False,
    step_offset: int = 0,
    legend_in_figure: bool = True,
    ens_color: str = 'tab:red',
    dataset: Optional[str] = None,
    snapshot_steps: Optional[List[int]] = None,
    snapshot_start_step: int = 100,
    snapshot_step_interval: int = 100,
    snapshot_end_step: Optional[int] = None,
):
    """Plot ensemble/true/obs snapshots for selected steps (dim <= 3, non-ring datasets)."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D

    T, _, D = ens_traj.shape
    ens_color = str(ens_color or 'tab:red')
    ens_color_lower = ens_color.lower()
    density_cmap = 'Blues' if 'blue' in ens_color_lower else 'Reds'
    density_threshold = 1000
    selected_steps = _get_lowdim_snapshot_indices(
        T,
        start_step=snapshot_start_step,
        step_interval=snapshot_step_interval,
        end_step=snapshot_end_step,
        step_offset=step_offset,
        explicit_step_labels=snapshot_steps,
    )
    if len(selected_steps) == 0:
        return
    legend_labels = []

    def _add_label(label: str) -> None:
        if label not in legend_labels:
            legend_labels.append(label)

    if D == 3:
        dataset_key = str(dataset or "").lower()
        projection_specs = [
            ("xy", 0, 1, "x", "y"),
            ("yz", 1, 2, "y", "z"),
            ("xz", 0, 2, "x", "z"),
        ]
        if dataset_key in DYNAMIC_FIXED_LIMITS_3D:
            fixed_limits_xyz = DYNAMIC_FIXED_LIMITS_3D[dataset_key]
        else:
            ens_all = ens_traj.reshape(-1, D)
            finite_all = torch.isfinite(ens_all).all(dim=1)
            ens_all_np = ens_all[finite_all].numpy() if finite_all.any() else None
            if ens_all_np is not None and ens_all_np.shape[0] > 0:
                fixed_limits_xyz = {
                    "xlim": _compute_axis_limits(ens_all_np[:, 0]),
                    "ylim": _compute_axis_limits(ens_all_np[:, 1]),
                    "zlim": _compute_axis_limits(ens_all_np[:, 2]),
                }
            else:
                fixed_limits_xyz = {
                    "xlim": (-1.0, 1.0),
                    "ylim": (-1.0, 1.0),
                    "zlim": (-1.0, 1.0),
                }
        for t_idx, step_label in selected_steps:
            ens_t = ens_traj[t_idx]
            valid = torch.isfinite(ens_t).all(dim=1)
            ens_t = ens_t[valid]
            ens_np = ens_t.numpy() if ens_t.shape[0] > 0 else None

            has_true = torch.isfinite(true_traj[t_idx, :3]).all()
            has_obs = torch.isfinite(observations[t_idx, :3]).all()
            true_np = true_traj[t_idx, :3].numpy() if has_true else None
            obs_np = observations[t_idx, :3].numpy() if has_obs else None

            adaptive_limits_xyz = fixed_limits_xyz
            if ens_np is not None and ens_np.shape[0] > 0:
                adaptive_limits_xyz = _compute_zoomed_ranges_from_fixed_3d(
                    points_xyz=ens_np,
                    fixed_limits=fixed_limits_xyz,
                    num_splits=10,
                )

            for range_mode in ["fixed", "adaptive"]:
                fig, axes = plt.subplots(1, len(projection_specs), figsize=(12.0, 3.8), squeeze=False)
                axes = axes[0]
                curr_limits_xyz = fixed_limits_xyz if range_mode == "fixed" else adaptive_limits_xyz

                for pidx, (plane_tag, dim_x, dim_y, x_label, y_label) in enumerate(projection_specs):
                    ax = axes[pidx]

                    if plane_tag == "xy":
                        xlim = curr_limits_xyz["xlim"]
                        ylim = curr_limits_xyz["ylim"]
                    elif plane_tag == "yz":
                        xlim = curr_limits_xyz["ylim"]
                        ylim = curr_limits_xyz["zlim"]
                    else:
                        xlim = curr_limits_xyz["xlim"]
                        ylim = curr_limits_xyz["zlim"]

                    if ens_np is not None:
                        xy = ens_np[:, [dim_x, dim_y]]

                        ax.scatter(
                            xy[:, 0],
                            xy[:, 1],
                            s=9,
                            alpha=0.35,
                            c=ens_color,
                            edgecolors='none',
                            zorder=3,
                            label='Ensemble',
                        )
                        _add_label('Ensemble')

                    if true_np is not None:
                        ax.scatter(
                            true_np[dim_x],
                            true_np[dim_y],
                            marker='x',
                            s=140,
                            c='black',
                            linewidth=2.0,
                            zorder=2,
                            label='True state',
                        )
                        _add_label('True state')

                    if obs_np is not None:
                        ax.scatter(
                            obs_np[dim_x],
                            obs_np[dim_y],
                            marker='*',
                            s=120,
                            c='orange',
                            edgecolors='black',
                            linewidth=0.5,
                            label='Obs',
                        )
                        _add_label('Obs')

                    ax.set_xlim(xlim)
                    ax.set_ylim(ylim)
                    if legend_in_figure:
                        ax.set_xlabel(x_label)
                        ax.set_ylabel(y_label)
                        ax.set_title(f"{plane_tag} | step={step_label} | {range_mode}")

                if legend_in_figure:
                    axes[0].legend(loc='best', fontsize=8)
                fig.tight_layout()
                fig.savefig(f"{fig_name}_slice_step{step_label}_{range_mode}.png", dpi=150, bbox_inches='tight')
                if save_pdf:
                    fig.savefig(f"{fig_name}_slice_step{step_label}_{range_mode}.pdf", bbox_inches='tight')
                plt.close(fig)
    else:
        fig, axes = plt.subplots(1, len(selected_steps), figsize=(5 * len(selected_steps), 4))
        if len(selected_steps) == 1:
            axes = [axes]

        for ax, (t_idx, step_label) in zip(axes, selected_steps):
            ens_t = ens_traj[t_idx]
            valid = torch.isfinite(ens_t).all(dim=1)
            ens_t = ens_t[valid]

            if D == 2:
                if ens_t.shape[0] > 0:
                    if ens_t.shape[0] < density_threshold:
                        ax.scatter(ens_t[:, 0], ens_t[:, 1], s=12, alpha=0.45, c=ens_color, label='Ensemble')
                        _add_label('Ensemble')
                    else:
                        ax.hexbin(
                            ens_t[:, 0].numpy(),
                            ens_t[:, 1].numpy(),
                            gridsize=45,
                            bins='log',
                            mincnt=1,
                            cmap=density_cmap,
                            linewidths=0.0,
                            alpha=0.9,
                        )
                        _add_label('Ensemble density')
                if torch.isfinite(true_traj[t_idx, :2]).all():
                    ax.scatter(true_traj[t_idx, 0], true_traj[t_idx, 1],
                               marker='x', s=140, c='black', linewidth=2.0, zorder=2, label='True state')
                    _add_label('True state')
                if torch.isfinite(observations[t_idx, :2]).all():
                    ax.scatter(observations[t_idx, 0], observations[t_idx, 1],
                               marker='*', s=120, c='orange', edgecolors='black', linewidth=0.5, label='Obs')
                    _add_label('Obs')
                if legend_in_figure:
                    ax.set_xlabel("dim0")
                    ax.set_ylabel("dim1")
                ax.set_aspect('equal', adjustable='box')
            else:  # D == 1
                if ens_t.shape[0] > 0:
                    ax.scatter(ens_t[:, 0], torch.zeros_like(ens_t[:, 0]), s=8, alpha=0.35, c=ens_color, label='Ensemble')
                    _add_label('Ensemble')
                if torch.isfinite(true_traj[t_idx, 0]).all():
                    ax.scatter(true_traj[t_idx, 0], 0.0, marker='x', s=140, c='black', linewidth=2.0, zorder=2, label='True state')
                    _add_label('True state')
                if torch.isfinite(observations[t_idx, 0]).all():
                    ax.scatter(observations[t_idx, 0], 0.0, marker='*', s=120, c='orange', edgecolors='black', linewidth=0.5, label='Obs')
                    _add_label('Obs')
                if legend_in_figure:
                    ax.set_xlabel("dim0")
                    ax.set_yticks([])

            if legend_in_figure:
                ax.set_title(f"step={step_label}")
            if legend_in_figure and ax is axes[0]:
                ax.legend(loc='best', fontsize=8)
        fig.tight_layout()

    if D != 3:
        fig.savefig(f"{fig_name}_slice_steps.png", dpi=150, bbox_inches='tight')
        if save_pdf:
            fig.savefig(f"{fig_name}_slice_steps.pdf", bbox_inches='tight')
        plt.close(fig)

    if not legend_in_figure and len(legend_labels) > 0:
        handles = []
        labels = []
        for label in legend_labels:
            if label == 'Ensemble':
                handles.append(Line2D([0], [0], marker='o', linestyle='None',
                                      markerfacecolor=ens_color, markeredgecolor='none', markersize=7))
            elif label == 'Ensemble density':
                handles.append(mpatches.Patch(facecolor=ens_color, alpha=0.9, edgecolor='none'))
            elif label == 'True state':
                handles.append(Line2D([0], [0], marker='x', linestyle='None',
                                      color='black', markeredgecolor='black', markersize=10))
            elif label == 'Obs':
                handles.append(Line2D([0], [0], marker='*', linestyle='None',
                                      markerfacecolor='orange', markeredgecolor='black', markersize=11))
            else:
                continue
            labels.append(label)

        if len(handles) > 0:
            fig_leg, ax_leg = plt.subplots(figsize=(max(4.5, 2.2 * len(handles)), 1.35))
            ax_leg.axis('off')
            ax_leg.legend(handles, labels, loc='center', ncol=len(handles), frameon=True, fontsize=10)
            fig_leg.tight_layout(pad=0.1)
            fig_leg.savefig(f"{fig_name}_slice_steps_legend.png", dpi=150, bbox_inches='tight')
            if save_pdf:
                fig_leg.savefig(f"{fig_name}_slice_steps_legend.pdf", bbox_inches='tight')
            plt.close(fig_leg)


def _plot_lowdim_traj_summary(
    ens_traj,
    ref_traj,
    observations,
    fig_name,
    save_pdf=False,
    legend_in_figure: bool = True,
    ens_color: str = 'tab:red',
):
    """Plot trajectory-level summaries for dim <= 3 against a reference trajectory."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    D = ref_traj.shape[-1]
    dim_indices = list(range(D))

    plot_particle_trajectories_with_histograms(
        particles=ens_traj,
        true_traj=ref_traj,
        observation=observations,
        dim_indices=dim_indices,
        start_time=0,
        end_time=ens_traj.shape[0],
        mode='quantile',
        save_fig=True,
        save_pdf=save_pdf,
        save_name=fig_name + "_trajdims",
        hist_step=1,
        fontsize=16,
        legend_in_figure=legend_in_figure,
        ensemble_color=ens_color,
    )

    ens_mean = ens_traj.mean(dim=1)
    legend_labels = ['Reference', 'Ensemble mean']
    if D == 3:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(ref_traj[:, 0], ref_traj[:, 1], ref_traj[:, 2], c='black', linewidth=1.6, label='Reference')
        ax.plot(ens_mean[:, 0], ens_mean[:, 1], ens_mean[:, 2], c=ens_color, linewidth=1.2, label='Ensemble mean')
        valid_obs = torch.isfinite(observations[:, :3]).all(dim=1)
        if valid_obs.any():
            obs = observations[valid_obs, :3]
            ax.scatter(obs[:, 0], obs[:, 1], obs[:, 2], c='orange', s=10, alpha=0.8, label='Obs')
            legend_labels.append('Obs')
        if legend_in_figure:
            ax.set_title("Trajectory 3D View")
            ax.legend(loc='best', fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{fig_name}_traj3d.png", dpi=150, bbox_inches='tight')
        if save_pdf:
            fig.savefig(f"{fig_name}_traj3d.pdf", bbox_inches='tight')
        plt.close(fig)
    elif D == 2:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot(ref_traj[:, 0], ref_traj[:, 1], c='black', linewidth=1.6, label='Reference')
        ax.plot(ens_mean[:, 0], ens_mean[:, 1], c=ens_color, linewidth=1.2, label='Ensemble mean')
        valid_obs = torch.isfinite(observations[:, :2]).all(dim=1)
        if valid_obs.any():
            obs = observations[valid_obs, :2]
            ax.scatter(obs[:, 0], obs[:, 1], c='orange', s=12, alpha=0.8, label='Obs')
            legend_labels.append('Obs')
        if legend_in_figure:
            ax.set_xlabel("dim0")
            ax.set_ylabel("dim1")
            ax.set_title("Trajectory 2D View")
            ax.legend(loc='best', fontsize=8)
        fig.tight_layout()
        fig.savefig(f"{fig_name}_traj2d.png", dpi=150, bbox_inches='tight')
        if save_pdf:
            fig.savefig(f"{fig_name}_traj2d.pdf", bbox_inches='tight')
        plt.close(fig)

    if not legend_in_figure and D in [2, 3]:
        handles = []
        labels = []
        seen = set()
        for label in legend_labels:
            if label in seen:
                continue
            seen.add(label)
            if label == 'Reference':
                handles.append(Line2D([0], [0], color='black', linewidth=1.6))
            elif label == 'Ensemble mean':
                handles.append(Line2D([0], [0], color=ens_color, linewidth=1.2))
            elif label == 'Obs':
                handles.append(Line2D([0], [0], marker='o', linestyle='None',
                                      markerfacecolor='orange', markeredgecolor='none', markersize=7))
            else:
                continue
            labels.append(label)
        if len(handles) > 0:
            fig_leg, ax_leg = plt.subplots(figsize=(max(4.5, 2.2 * len(handles)), 1.35))
            ax_leg.axis('off')
            ax_leg.legend(handles, labels, loc='center', ncol=len(handles), frameon=True, fontsize=10)
            fig_leg.tight_layout(pad=0.1)
            fig_leg.savefig(f"{fig_name}_traj_summary_legend.png", dpi=150, bbox_inches='tight')
            if save_pdf:
                fig_leg.savefig(f"{fig_name}_traj_summary_legend.pdf", bbox_inches='tight')
            plt.close(fig_leg)


def _plot_test_visualizations(
    args,
    ens_tensor,
    true_tensor,
    observations,
    fig_name,
    save_pdf=False,
    comparison_tensor=None,
    step_offset: int = 0,
    plot_batch_indices: Optional[List[int]] = None,
    batch_start_index: int = 0,
    global_index_naming: bool = False,
    ens_color: str = 'tab:red',
    ring_plot_history: bool = False,
    enable_highdim_slices: bool = False,
):
    """Dispatch visualization strategy by state dimension.

    Args:
        true_tensor: ground-truth trajectory used for per-step snapshots (e.g., black X).
        comparison_tensor: reference trajectory used for ensemble-mean trajectory comparison.
            If None, falls back to true_tensor.
    """
    if ens_tensor.ndim != 4 or ens_tensor.shape[1] == 0:
        return
    if comparison_tensor is None:
        comparison_tensor = true_tensor

    if plot_batch_indices is None:
        nan_per_step = torch.isnan(ens_tensor).any(dim=(2, 3))  # [T, B]
        nan_counts = nan_per_step.sum(dim=0)
        plot_bidx_list = _resolve_plot_batch_indices(
            args=args,
            batch_size=ens_tensor.shape[1],
            nan_counts=nan_counts,
        )
    else:
        plot_bidx_list = []
        for idx in plot_batch_indices:
            i = int(idx)
            if 0 <= i < ens_tensor.shape[1] and i not in plot_bidx_list:
                plot_bidx_list.append(i)
        if len(plot_bidx_list) == 0:
            return

    if args.ori_dim <= 3:
        multi_bidx = len(plot_bidx_list) > 1 or global_index_naming
        ring_point_color = "blue" if "blue" in str(ens_color).lower() else "red"
        dataset_key = str(getattr(args, "dataset", "")).lower()
        snapshot_steps = getattr(args, "test_snapshot_steps", None)
        snapshot_start_step, snapshot_step_interval, snapshot_end_step = _get_dataset_plot_schedule(args)
        for bidx in plot_bidx_list:
            ens_traj = ens_tensor[:, bidx, :, :].detach().cpu()
            true_traj = true_tensor[:, bidx, :].detach().cpu()
            compare_traj = comparison_tensor[:, bidx, :].detach().cpu()
            obs_traj = observations[:, bidx, :].detach().cpu()
            idx_tag = f"g{batch_start_index + bidx}" if global_index_naming else f"b{bidx}"
            fig_name_b = f"{fig_name}_{idx_tag}" if multi_bidx else fig_name

            if args.dataset in {"doubling1d", "complex2d"}:
                _plot_last_three_steps_ring(
                    args,
                    ens_traj,
                    true_traj,
                    obs_traj,
                    fig_name=fig_name_b,
                    step_offset=step_offset,
                    plot_history=ring_plot_history,
                    legend_in_figure=getattr(args, "legend_in_figure", False),
                    point_color=ring_point_color,
                    snapshot_steps=snapshot_steps,
                )
            else:
                _plot_last_three_steps_lowdim_generic(
                    ens_traj=ens_traj,
                    true_traj=true_traj,
                    observations=obs_traj,
                    fig_name=fig_name_b,
                    save_pdf=save_pdf,
                    step_offset=step_offset,
                    legend_in_figure=getattr(args, "legend_in_figure", False),
                    ens_color=ens_color,
                    dataset=dataset_key,
                    snapshot_steps=snapshot_steps,
                    snapshot_start_step=snapshot_start_step,
                    snapshot_step_interval=snapshot_step_interval,
                    snapshot_end_step=snapshot_end_step,
                )

            _plot_lowdim_traj_summary(
                ens_traj=ens_traj,
                ref_traj=compare_traj,
                observations=obs_traj,
                fig_name=fig_name_b,
                save_pdf=save_pdf,
                legend_in_figure=getattr(args, "legend_in_figure", False),
                ens_color=ens_color,
            )
        return

    # High-dimensional fallback: use selected batch index/indices.
    num_dims_plot = 4
    dim_indices_plot = list(range(min(args.ori_dim, num_dims_plot)))
    multi_bidx = len(plot_bidx_list) > 1 or global_index_naming
    for bidx in plot_bidx_list:
        idx_tag = f"g{batch_start_index + bidx}" if global_index_naming else f"b{bidx}"
        fig_name_b = f"{fig_name}_{idx_tag}" if multi_bidx else fig_name

        if enable_highdim_slices and int(args.ori_dim) >= 3:
            dataset_key = str(getattr(args, "dataset", "")).lower()
            snapshot_steps = getattr(args, "test_snapshot_steps", None)
            snapshot_start_step, snapshot_step_interval, snapshot_end_step = _get_dataset_plot_schedule(args)
            _plot_last_three_steps_lowdim_generic(
                ens_traj=ens_tensor[:, bidx, :, :3],
                true_traj=true_tensor[:, bidx, :3],
                observations=observations[:, bidx, :3],
                fig_name=fig_name_b + "_slice3d",
                save_pdf=save_pdf,
                step_offset=step_offset,
                legend_in_figure=getattr(args, "legend_in_figure", False),
                ens_color=ens_color,
                dataset=dataset_key,
                snapshot_steps=snapshot_steps,
                snapshot_start_step=snapshot_start_step,
                snapshot_step_interval=snapshot_step_interval,
                snapshot_end_step=snapshot_end_step,
            )

        plot_particle_trajectories_with_histograms(
            particles=ens_tensor[:, bidx, :, :],
            true_traj=comparison_tensor[:, bidx, :],
            observation=None,
            dim_indices=dim_indices_plot,
            start_time=0,
            end_time=ens_tensor.shape[0],
            mode='quantile',
            save_fig=True,
            save_pdf=save_pdf,
            save_name=fig_name_b + "_hist",
            hist_step=1,
            fontsize=None,
            legend_in_figure=getattr(args, "legend_in_figure", False),
            ensemble_color=ens_color,
        )
        plot_particle_trajectories(
            particles=ens_tensor[:, bidx, :, :],
            true_traj=comparison_tensor[:, bidx, :],
            observation=observations[:, bidx, :],
            cmap_name='bwr',
            start_time=0,
            end_time=ens_tensor.shape[0],
            main_fig_size=(5, 2),
            save_fig=True,
            save_pdf=save_pdf,
            save_name=fig_name_b + "_traj",
            colorbar_range=args.colorbar_range if hasattr(args, 'colorbar_range') else None,
            plot_vertical_colorbar=False,
            plot_horizontal_colorbar=True,
            legend_in_figure=getattr(args, "legend_in_figure", False),
        )


def _get_forward_fun(args):
    """Selects the model propagator RHS/map for the current dataset."""
    if args.dataset == "lorenz63":
        return L63.forward
    if args.dataset == "lorenz96":
        return L96.forward
    if args.dataset == "doubling1d":
        return DoublingMap1D.forward
    raise NotImplementedError(f"Dataset {args.dataset} not implemented.")


def _forecast_ensemble(args, ens_v_a, step_idx, forward_fun):
    """
    Forecast one assimilation step for an ensemble tensor.

    Args:
        ens_v_a: analysis ensemble, shape [B, N, D].
        step_idx: current time index i.
        forward_fun: dynamics RHS/map selected by _get_forward_fun.
    """
    ens_size = ens_v_a.shape[1]
    ens_v_f_in = ens_v_a.reshape(-1, args.ori_dim)
    sigma_v = 0.0 if args.sigma_v is None else args.sigma_v

    if args.dataset == "doubling1d":
        ens_v_f_in = forward_fun(ens_v_f_in)
        ens_v_f_in = torch.remainder(
            ens_v_f_in + sigma_v * torch.randn_like(ens_v_f_in, device=args.device),
            1.0,
        )
    else:
        for j_iter in range(args.dt_iter):
            t_curr = step_idx * args.dt + j_iter * (args.dt / args.dt_iter)
            ens_v_f_in = rk4(forward_fun, ens_v_f_in, t_curr, args.dt / args.dt_iter)
        ens_v_f_in = ens_v_f_in + sigma_v * torch.randn_like(ens_v_f_in, device=args.device)

    return ens_v_f_in.view(-1, ens_size, args.ori_dim)


def _build_ienks_model_args(args, forward_fun):
    """
    Build model_args for iEnKS with dataset-specific propagator behavior.

    Discrete maps pass a one-step map propagator and ignore rhs.
    """
    if args.dataset == "doubling1d":
        # Discrete one-step map: ignore rhs in iEnKS dispatcher.
        propagator = lambda func, u, t, dt: forward_fun(u)
        model_rhs = None
        steps_between_analyses = 1
        solve_with_pinv = True
    else:
        propagator = rk4
        model_rhs = forward_fun
        steps_between_analyses = args.dt_iter
        solve_with_pinv = False

    return {
        "propagator": propagator,
        "rhs": model_rhs,
        "dt": args.dt / args.dt_iter,
        "steps_between_analyses": steps_between_analyses,
        "solve_with_pinv": solve_with_pinv,
    }


def set_models(args):
    """Build the five checkpoint-compatible components of the paper models."""
    if args.st_type != 'joint':
        raise ValueError("The public models use st_type='joint'.")
    has_loc_geometry = (
        getattr(args, 'num_dist', 0) > 0
        and getattr(args, 'Lvy', None) is not None
        and getattr(args, 'Lyy', None) is not None
    )
    if args.v == 'CorrTerms':
        model = Simple_MLP(args.input_dim, args.obs_dim + args.ori_dim, num_hidden_layers=3).to(args.device)
    elif args.v == 'EtE-LRes':
        model = Simple_MLP(args.input_dim, args.ori_dim, num_hidden_layers=4).to(args.device)
    elif args.v in {'EnKF', 'ESRF', 'LETKF', 'BPF', 'iEnKS-PertObs', 'iEnKS-Sqrt', 'StochasticMap'}:
        model = NaiveNetwork(1)
    else:
        raise ValueError("Neural architecture must be 'EtE-LRes' or 'CorrTerms'.")
    if args.no_localization or args.v == 'EtE-LRes' or not has_loc_geometry:
        local_model = NaiveNetwork(1)
    else:
        local_model = Simple_MLP(args.local_input_dim, args.num_dist, num_hidden_layers=2).to(args.device)
    st_model1 = SetTransformer(
        input_dim=args.ori_dim + args.obs_dim, num_heads=8,
        num_inds=args.st_num_seeds, output_dim=args.st_output_dim * 2,
        hidden_dim=args.hidden_dim, num_layers=3, freeze_WQ=not args.unfreeze_WQ,
    ).to(args.device)
    st_model2 = NaiveNetwork(1)
    if args.v == 'EtE-LRes':
        infl_model = NaiveNetwork(1)
    else:
        infl_model = Simple_MLP(args.ori_dim + 2 * args.st_output_dim, args.ori_dim, num_hidden_layers=2).to(args.device)
    if getattr(args, 'correction_init', 'zero_output') == 'zero_output' and args.v in ['CorrTerms', 'EtE-LRes']:
        init_last_linear_constant_output(model, bias_value=0.0)
    if getattr(args, 'infl_init', 'zero_output') == 'zero_output' and args.v == 'CorrTerms':
        init_last_linear_constant_output(infl_model, bias_value=0.0)
    if getattr(args, 'localization_init', 'large_output') == 'large_output' and not isinstance(local_model, NaiveNetwork):
        init_last_linear_constant_output(local_model, bias_value=8.0)
    if args.use_data_parallel:
        model, infl_model, local_model, st_model1, st_model2 = [
            nn.DataParallel(m) for m in (model, infl_model, local_model, st_model1, st_model2)
        ]
    model_list = [model, infl_model, local_model, st_model1, st_model2]
    if getattr(args, 'print_model_summary', True):
        print(f'Total number of parameters: {sum(p.numel() for m in model_list for p in m.parameters())}')
    return model_list


def _get_model_inputs(args, st_model1, st_model2, ens_v_f, hv, obs_y):
    """Encode the joint forecast state/observation ensemble."""
    N_ens = ens_v_f.shape[1]
    mlp_y_input = obs_y.expand(-1, N_ens, -1)
    ens_nn_output = st_model1(torch.cat([ens_v_f, hv], dim=-1))
    encoded = ens_nn_output.unsqueeze(1).expand(-1, N_ens, -1)
    nn_input = torch.cat([ens_v_f, hv, mlp_y_input, encoded], dim=-1).reshape(-1, args.input_dim)
    if args.v == 'CorrTerms':
        local_nn_input = ens_nn_output
        infl_nn_input = torch.cat([ens_v_f, encoded], dim=-1).reshape(-1, args.ori_dim + 2 * args.st_output_dim)
        return nn_input, local_nn_input, infl_nn_input
    return nn_input, None, None


def _process_analysis_step(args, model_list, ens_v_f, hv, obs_y, ens_i_innov, mean_ens_v_f, mean_hv, sigma_y=None, infl=1.0, loc_radius=None):
    """
    Process the analysis ensemble step.

    Inputs:
        args: Argument parser with config (must contain Lvy/Lyy for EnKF/LETKF loc).
        model_list: List of neural networks.
        ens_v_f: Forecast ensemble (B, N_ens, D_state).
        hv: Observation of forecast ensemble (B, N_ens, d_obs).
        obs_y: Observations (B, d_obs).
        ens_i_innov: Innovation (obs_y - hv) + noise (B, N_ens, d_obs). [Used for EnKF]
        mean_ens_v_f: Mean of forecast ensemble (B, 1, D_state).
        mean_hv: Mean of observation forecast (B, 1, d_obs).
        sigma_y: Observation noise std.
        infl: Multiplicative inflation factor (applied post-analysis).
        loc_radius: Localization radius.

    Outputs:
        ens_v_a: Analyzed ensemble (B, N_ens, D_state).
        loc_nn_output: Localization mask from NN (if applicable, else None).
    """
    if sigma_y is None:
        sigma_y = args.sigma_y

    if isinstance(sigma_y, torch.Tensor):
        sigma_y = sigma_y.detach().to(device=ens_v_f.device, dtype=ens_v_f.dtype)
    else:
        sigma_y = torch.tensor(sigma_y, dtype=ens_v_f.dtype, device=ens_v_f.device)

    model, infl_model, local_model, st_model1, st_model2 = model_list
    B, N_ens, D_state = ens_v_f.shape
    d_obs = hv.shape[2]

    # Handle sigma_y shape
    if sigma_y.ndim == 0:
        sigma_y = sigma_y.expand(B).view(B, 1, 1)
    else:
        sigma_y = sigma_y.view(B, 1, 1)

    loc_nn_output = None

    if args.v == 'CorrTerms':
        nn_input, local_nn_input, infl_nn_input = _get_model_inputs(
            args, st_model1, st_model2, ens_v_f, hv, obs_y
        )

        nn_output = model(nn_input).view(B, N_ens, -1)
        infl_output = infl_model(infl_nn_input).view(B, N_ens, -1)

        Vnn1 = ens_v_f + infl_output
        Vnn2 = ens_v_f - mean_ens_v_f + nn_output[:, :, :D_state]
        Ynn = hv - mean_hv + nn_output[:, :, D_state:]

        R_cov = (sigma_y.view(B, 1, 1) ** 2) * torch.eye(d_obs, device=args.device, dtype=ens_v_f.dtype).unsqueeze(0).repeat(B, 1, 1)

        can_use_loc = (
            (not args.no_localization)
            and args.diff_dist is not None
            and args.Lvy is not None
            and args.Lyy is not None
            and getattr(args, 'num_dist', 0) > 0
        )

        if not can_use_loc:
            K1 = torch.bmm(Vnn2.transpose(1, 2), Ynn)
            K2 = torch.bmm(Ynn.transpose(1, 2), Ynn) + R_cov * (N_ens - 1)
        else:
            loc_nn_output = torch.sigmoid(local_model(local_nn_input)) * args.loc_max_val
            loc_mat_vy = create_loc_mat(loc_nn_output, args.diff_dist, args.Lvy)
            loc_mat_yy = create_loc_mat(loc_nn_output, args.diff_dist, args.Lyy)

            K1 = torch.bmm(Vnn2.transpose(1, 2), Ynn) * loc_mat_vy
            K2 = torch.bmm(Ynn.transpose(1, 2), Ynn) * loc_mat_yy + R_cov * (N_ens - 1)

        K = torch.bmm(K1, torch.inverse(K2))
        current_analyzed_ens_v_a = Vnn1 + torch.bmm(ens_i_innov, K.transpose(1, 2))

    elif args.v == 'EtE-LRes':
        nn_input, _, _ = _get_model_inputs(
            args, st_model1, st_model2, ens_v_f, hv, obs_y
        )
        nn_output = model(nn_input).view(B, N_ens, -1)
        current_analyzed_ens_v_a = ens_v_f + nn_output

    elif args.v == 'EnKF':
        Vnn1 = ens_v_f
        Vnn2 = ens_v_f - mean_ens_v_f
        Ynn = hv - mean_hv

        R_cov = (sigma_y.view(B, 1, 1) ** 2) * torch.eye(d_obs, device=args.device, dtype=ens_v_f.dtype).unsqueeze(0).repeat(B, 1, 1)

        K1 = torch.bmm(Vnn2.transpose(1, 2), Ynn)
        K2_ens = torch.bmm(Ynn.transpose(1, 2), Ynn)

        # Apply Covariance Localization
        if loc_radius is not None and loc_radius > 0:
            if args.Lvy is None or args.Lyy is None:
                raise ValueError("EnKF localization requires pre-computed args.Lvy and args.Lyy")

            rho_vy = dist2coeff(args.Lvy, loc_radius, tag='GC')
            rho_yy = dist2coeff(args.Lyy, loc_radius, tag='GC')

            K1 = K1 * rho_vy.unsqueeze(0)
            K2_ens = K2_ens * rho_yy.unsqueeze(0)

        K2 = K2_ens + R_cov * (N_ens - 1)
        K = torch.bmm(K1, torch.inverse(K2))
        current_analyzed_ens_v_a = Vnn1 + torch.bmm(ens_i_innov, K.transpose(1, 2))

        # Apply Post-Analysis Inflation
        if infl != 1.0:
            ens_mean = current_analyzed_ens_v_a.mean(dim=1, keepdim=True)
            current_analyzed_ens_v_a = ens_mean + infl * (current_analyzed_ens_v_a - ens_mean)

    elif args.v == 'LETKF':
        if args.Lvy is None:
            raise ValueError("LETKF requires args.Lvy for localization distances.")

        # Prepare Anomalies (B, N_ens, D)
        X_b = ens_v_f - mean_ens_v_f
        Y_b = hv - mean_hv

        # Innovation (Mean only, no perturbations for LETKF usually)
        # d_mean: (B, 1, D_obs)
        if mean_hv.shape[1] != 1:
            mean_hv_for_innov = mean_hv.mean(dim=1, keepdim=True)
        else:
            mean_hv_for_innov = mean_hv
        d_mean = obs_y.view(B, 1, d_obs) - mean_hv_for_innov

        # To store the analyzed state for each grid point
        analyzed_cols = []

        # Pre-compute Identity matrix
        eye_N = torch.eye(N_ens, device=args.device).unsqueeze(0) # (1, N, N)

        # Iterate over each state dimension (Grid Point)
        # Using args.ori_dim or D_state (they should be consistent here)
        for k in range(D_state):
            # 1. Identify Local Observations
            # args.Lvy[k] is distance from state k to all obs
            dists = args.Lvy[k] # Shape (d_obs,)
            local_obs_idx = torch.where(dists <= loc_radius)[0]

            # If no local observations, analysis = forecast
            if len(local_obs_idx) == 0:
                analyzed_cols.append(ens_v_f[:, :, k:k+1])
                continue

            # 2. Extract Local Quantities
            # Y_loc: (B, N_ens, n_loc)
            Y_loc = Y_b[:, :, local_obs_idx]

            # d_loc: (B, 1, n_loc)
            d_loc = d_mean[:, :, local_obs_idx]

            # Normalize by R (assuming diagonal sigma)
            # sigma_y is (B, 1, 1), broadcast to (B, 1, n_loc)
            sigma_loc = sigma_y.view(B, 1, 1)
            Y_loc_norm = Y_loc / sigma_loc
            d_loc_norm = d_loc / sigma_loc

            # 3. Compute Transform Matrix T
            # Hessian H = (N-1)I + Y_loc_norm @ Y_loc_norm.T
            # Shape: (B, N_ens, N_ens)
            YRY = torch.bmm(Y_loc_norm, Y_loc_norm.transpose(1, 2))
            H = (N_ens - 1) * eye_N + YRY

            # Pa = H^-1 (Analysis Covariance in Ensemble Space)
            # Use cholesky or standard inverse. Inverse is safer for general batch.
            Pa = torch.inverse(H)

            # 4. Compute Weights
            # Mean weights w_bar: (B, N_ens, 1)
            # w_bar = Pa @ Y_loc_norm @ d_loc_norm.T
            w_bar = torch.bmm(torch.bmm(Pa, Y_loc_norm), d_loc_norm.transpose(1, 2))

            # Perturbation weights W_a: (B, N_ens, N_ens)
            # W_a = sqrt(N-1) * Pa^(1/2)
            # Using Eigendecomposition for square root: Pa = V L V^T -> Pa^0.5 = V L^0.5 V^T
            L, V = torch.linalg.eigh(Pa)
            L = torch.clamp(L, min=1e-10) # Numerical stability
            Pa_sqrt = torch.bmm(V, torch.diag_embed(torch.sqrt(L)))
            Pa_sqrt = torch.bmm(Pa_sqrt, V.transpose(1, 2))

            W_a = math.sqrt(N_ens - 1) * Pa_sqrt

            # 5. Update State
            # T = w_bar + W_a (Broadcasting w_bar to all columns)
            # x_a = x_f_mean + X_b @ T
            # Note: X_b is (B, N_ens, D_state). We need local X_b_k: (B, N_ens, 1)
            # In ensemble space logic:
            # X_a_k = X_b_k.T @ (w_bar + W_a) -> Result (B, 1, N_ens) then transpose back?
            # Let's write explicitly:
            #   Analyzed Ensemble = Mean + Perturbation
            #   Ens_A = (mean_f + X_b^T w_bar) + (X_b^T W_a)
            #   X_b_k: (B, N_ens, 1) -> X_b_k^T: (B, 1, N_ens)

            X_b_k_T = X_b[:, :, k:k+1].transpose(1, 2) # (B, 1, N_ens)

            # Transform matrix T_total: (B, N_ens, N_ens)
            # Adding w_bar to every column of W_a effectively adds the mean update to every member
            T_total = W_a + w_bar

            # Apply transform
            # (B, 1, N_ens) @ (B, N_ens, N_ens) -> (B, 1, N_ens) -> transpose -> (B, N_ens, 1)
            update_k = torch.bmm(X_b_k_T, T_total).transpose(1, 2)

            analyzed_cols.append(mean_ens_v_f[:, :, k:k+1] + update_k)

        current_analyzed_ens_v_a = torch.cat(analyzed_cols, dim=2)

        # Apply Post-Analysis Inflation (Consistent with EnKF branch)
        if infl != 1.0:
            ens_mean = current_analyzed_ens_v_a.mean(dim=1, keepdim=True)
            current_analyzed_ens_v_a = ens_mean + infl * (current_analyzed_ens_v_a - ens_mean)

    else:
        raise NotImplementedError(f"args.v = {args.v} is not implemented.")

    if args.clamp is not None:
        ens_v_a = torch.clamp(current_analyzed_ens_v_a, min=-args.clamp, max=args.clamp)
    else:
        ens_v_a = current_analyzed_ens_v_a

    return ens_v_a, loc_nn_output

def _get_training_loss(args):
    """Resolve one paper objective from the original list or a scalar name."""
    name = args.loss_type
    if isinstance(name, (list, tuple)) and len(name) == 1:
        name = name[0]
    if not isinstance(name, str) or name not in PAPER_LOSSES:
        raise ValueError(f"Training loss must be one of {PAPER_LOSSES}; received {name!r}.")
    weights = getattr(args, "loss_weights", (1.0,))
    if not isinstance(weights, (list, tuple)) or len(weights) != 1 or weights[0] != 1.0:
        raise ValueError("The single paper training objective requires loss_weights=[1.0].")
    if getattr(args, "ignore_first", 0) < 0:
        raise ValueError("ignore_first must be nonnegative.")
    return name


def _posterior_training_loss(ensembles, truth, args, loss_name, *, ignore_first=None, return_sum=False):
    """Average one objective over valid posterior time/trajectory pairs."""
    start = getattr(args, "ignore_first", 0) if ignore_first is None else ignore_first
    ensembles = ensembles[start:]
    truth = truth[start:]
    valid = torch.isfinite(ensembles).all(dim=(2, 3)) & torch.isfinite(truth).all(dim=2)
    count = int(valid.sum().item())
    if count == 0:
        return None, 0
    total = compute_loss(
        ens_tensor=ensembles, batch_v=truth, loss_type=loss_name,
        valid_B_mask=valid, norm_p=1, return_sum=True,
        dataset=getattr(args, "dataset", None),
    )
    return (total if return_sum else total / count), count


class _PosteriorLossAccumulator:
    """Collect a posterior objective stepwise or after the complete trajectory.

    Both modes normalize by the number of valid time/trajectory pairs and
    leave the single batch backward/optimizer update to the trainer.
    """

    def __init__(self, args, loss_name):
        self.args = args
        self.loss_name = loss_name
        self.running = bool(getattr(args, "running_loss", False))
        self.steps = 0
        self.total = None
        self.valid_count = 0
        self.ensembles = []
        self.truth = []

    def append(self, ensemble, truth):
        self.steps += 1
        if not self.running:
            self.ensembles.append(ensemble)
            self.truth.append(truth)
            return
        if self.steps <= getattr(self.args, "ignore_first", 0):
            return
        total, count = _posterior_training_loss(
            ensemble.unsqueeze(0), truth.unsqueeze(0), self.args, self.loss_name,
            ignore_first=0, return_sum=True,
        )
        if total is not None:
            self.total = total if self.total is None else self.total + total
            self.valid_count += count

    def finish(self):
        if self.running:
            if self.total is None:
                return None, 0
            return self.total / self.valid_count, self.valid_count
        if not self.ensembles:
            return None, 0
        return _posterior_training_loss(
            torch.stack(self.ensembles), torch.stack(self.truth), self.args, self.loss_name,
        )


def train_model(epoch, loader, model_list, optimizer, scheduler, args, H_info=None):
    """Train one epoch using a single loss on posterior ensembles.

    Every available analysis step contributes after ``ignore_first``. Ordinary
    TBPTT detaches the propagated ensemble every ``detach_steps`` steps; the
    optimizer updates once after each trajectory batch. ``running_loss``
    selects stepwise loss accumulation; its default is a trajectory loss.
    """
    loss_name = _get_training_loss(args)
    losses = AverageMeter()
    batch_time = AverageMeter()
    forward_fun = _get_forward_fun(args)
    H_fun, _ = mystery_operator((args.ori_dim, args.obs_dim), args.device) if H_info is None else H_info
    _setup_mixed_precision(args)
    all_trainable_params = []
    for module in model_list:
        module.train()
        all_trainable_params.extend(parameter for parameter in module.parameters() if parameter.requires_grad)

    num_empty_batches = 0
    for batch_ind, batch_v_trajectory in enumerate(loader):
        t_start = time.time()
        batch_v_trajectory = batch_v_trajectory.to(device=args.device)
        current_actual_batch_size = batch_v_trajectory.shape[1]
        optimizer.zero_grad()
        average_loss = None
        valid_count = 0
        end_ind_t = len(batch_v_trajectory) - 1

        with _autocast_context(args):
            ens_v_a = batch_v_trajectory[0].unsqueeze(1).repeat(1, args.N, 1)
            ens_v_a = ens_v_a + torch.randn_like(ens_v_a, device=args.device) * args.sigma_ens
            objective = _PosteriorLossAccumulator(args, loss_name)
            for i in range(end_ind_t):
                # Keep the forecast/observation RNG order of the experiment code.
                obs_y = H_fun(batch_v_trajectory[i + 1].unsqueeze(1))
                obs_y = obs_y + args.sigma_y * torch.randn_like(obs_y, device=args.device)
                ens_v_f = _forecast_ensemble(args, ens_v_a, i, forward_fun)
                hv = H_fun(ens_v_f)
                r_noise = mean0(args.sigma_y * torch.randn_like(hv, device=args.device))
                ens_v_a, _ = _process_analysis_step(
                    args, model_list, ens_v_f, hv, obs_y,
                    obs_y - hv - r_noise,
                    ens_v_f.mean(dim=1, keepdim=True), hv.mean(dim=1, keepdim=True),
                )
                objective.append(ens_v_a, batch_v_trajectory[i + 1])
                if args.detach_steps > 0 and (i + 1) % args.detach_steps == 0 and (i + 1) < end_ind_t:
                    ens_v_a = ens_v_a.detach()

            average_loss, valid_count = objective.finish()

        if average_loss is not None:
            losses.update(average_loss.detach().item(), valid_count)
            _backward_and_step(average_loss, optimizer, all_trainable_params, args)
        else:
            num_empty_batches += 1

        batch_time.update(time.time() - t_start)
        total_possible = current_actual_batch_size * max(0, end_ind_t - args.ignore_first)
        valid_percent = valid_count / total_possible * 100 if total_possible > 0 else 100.0
        if (batch_ind + 1) % args.print_batch == 0:
            print(f'Training epoch : [{epoch}][{batch_ind + 1}/{len(loader)}]\t'
                  f'Batch time {batch_time.val:.3f} (Avg: {batch_time.avg:.3f})\t'
                  f'Loss {losses.val:.3f} (Avg: {losses.avg:.3f})\t'
                  f'LR: {optimizer.param_groups[0]["lr"]:.2e}\tValid %: {valid_percent:.2f}%')

    if num_empty_batches == len(loader) and len(loader) > 0:
        print(f"Warning: all batches in epoch {epoch} have no valid posterior loss samples.")
    scheduler.step()
    return losses.avg if losses.count > 0 else float('nan')


def generate_and_cache_pf_results(
    loader,
    args,
    H_info,
    check_disk: bool = True,
    calculate_es1: bool = True,
    save_figure: bool = False,
):
    """
    Runs a particle filter, saves results (means, covariances) to a cache file,
    and computes performance metrics (RMSE, VS, optional ES1).

    NEW IN THIS VERSION:
    - Records BOTH prior (forecast) and posterior (analysis) ensemble statistics in the cache:
        {'prior_means', 'prior_covs', 'post_means', 'post_covs'}
    - Saves timestep-0 initialization figures before the first forecast/update.
    - For 3D PF datasets, saves combined prior/posterior projection plots
      (adaptive + fixed ranges, including a fixed-range 3D scatter).
    - For ring datasets ('doubling1d', 'complex2d'), it also saves no-history counterparts.

    If calculate_es1 is False, ES1 keys are omitted from the output.

    Args:
        loader (torch.utils.data.DataLoader): DataLoader providing dataset batches (shape: T x B x D).
        args (argparse.Namespace): Script arguments (expects fields used below).
        H_info (tuple): (H_fun, H) observation operator function and matrix; if None, uses mystery_operator.
        check_disk (bool): If True, skips an existing cache only if its weight version is current.
        calculate_es1 (bool): If True, calculates ES1 and RES1 metrics.
        save_figure (bool): If True, saves prior/posterior figures at selected steps.

    Returns:
        dict: A dictionary containing performance metrics. ES1-related keys exist only if calculate_es1=True.
    """

    # --- Model and Observation Initialization ---
    forward_fun = _get_forward_fun(args)
    test_noise_gen = get_test_noise_generator(args)
    test_init_plan = _make_test_initialization_plan(args, args.device)
    print(f"Test initialization: {describe_test_initialization(args)}")

    if H_info is None:
        H_fun, H = mystery_operator((args.ori_dim, args.obs_dim), args.device)
    else:
        H_fun, H = H_info

    # --- Cache Filepath Generation ---
    first_batch_for_shape = next(iter(loader))
    traj_len = first_batch_for_shape.shape[0]
    batch_size = first_batch_for_shape.shape[1]
    cache_dir = _build_pf_cache_dir(args)
    obs_suffix = _pf_obs_fn_suffix(args)
    cache_filename = _build_pf_cache_filename(args, batch_size=batch_size, traj_len=traj_len, avg=False)
    cache_filepath = os.path.join(cache_dir, cache_filename)
    user_suffix = str(getattr(args, "suffix", "") or "").strip()
    if user_suffix and not user_suffix.startswith("_"):
        user_suffix = f"_{user_suffix}"
    init_tag = get_test_initialization_tag(args)
    init_vis_suffix = f"_{init_tag}" if init_tag else ""
    pf_vis_folder = f"save/{args.dataset}_pf_vis{obs_suffix}{init_vis_suffix}{user_suffix}"
    if obs_suffix:
        print(
            f"[PF cache naming] dataset={args.dataset}, obs_fn={_resolve_obs_fn_for_pf_paths(args)}, "
            f"default_obs_fn={_get_dataset_default_obs_fn(args.dataset)}, suffix='{obs_suffix}'"
        )

    # --- Check for Existing Cache ---
    cache_is_current = False
    if check_disk and os.path.exists(cache_filepath):
        existing = torch.load(cache_filepath, map_location="cpu", weights_only=True, mmap=True)
        cache_is_current = isinstance(existing, list) and bool(existing) and all(
            isinstance(entry, dict) and entry.get('pf_weight_version') == PF_WEIGHT_VERSION
            for entry in existing
        )
        del existing
        if not cache_is_current:
            print(f"Regenerating PF cache with outdated weights: {cache_filepath}")
    if cache_is_current:
        print(f"Particle filter results already exist at: {cache_filepath}")
        metrics_keys = ['mean_rmse', 'std_rmse', 'mean_rrmse', 'std_rrmse', 'mean_vs', 'std_vs']
        if calculate_es1:
            metrics_keys.extend(['mean_es1', 'std_es1', 'mean_res1', 'std_res1'])
        return {key: float('nan') for key in metrics_keys}

    print(f"Generating particle filter results and saving to: {cache_filepath}")
    all_pf_results_to_cache = []


    # --- Initialize Metric Dictionaries ---
    all_pf_metrics = {
        'rmse': torch.empty(0, device=args.device),
        'rrmse': torch.empty(0, device=args.device),
        'vs': torch.empty(0, device=args.device),
    }
    if calculate_es1:
        all_pf_metrics['es1'] = torch.empty(0, device=args.device)
        all_pf_metrics['res1'] = torch.empty(0, device=args.device)

    # --- Distribution summaries to cache ---
    num_quantiles = int(getattr(args, "pf_num_quantiles", 257))
    if num_quantiles < 2:
        raise ValueError(f"pf_num_quantiles must be >= 2, got {num_quantiles}.")
    q_lo = float(getattr(args, "pf_range_q_lo", 0.01))
    q_hi = float(getattr(args, "pf_range_q_hi", 0.99))
    if not (0.0 <= q_lo < q_hi <= 1.0):
        raise ValueError(f"Invalid PF range quantiles: q_lo={q_lo}, q_hi={q_hi}.")
    range_pad_int = int(getattr(args, "pf_range_pad_int", 5))
    quantile_probs = torch.linspace(
        0.0, 1.0, steps=num_quantiles, device=args.device, dtype=torch.float32
    )
    range_probs = torch.tensor([q_lo, q_hi], device=args.device, dtype=torch.float32)

    def _compute_pf_distribution_summary(ens_tensor: torch.Tensor):
        """Compute per-step per-trajectory per-dimension summary statistics for PF clouds."""
        ens32 = ens_tensor.to(torch.float32)
        B, Np, D = ens32.shape
        qvals = torch.quantile(ens32, quantile_probs, dim=1).permute(1, 2, 0).contiguous()  # [B, D, K]
        q01_q99 = torch.quantile(ens32, range_probs, dim=1).permute(1, 2, 0).contiguous()   # [B, D, 2]
        min_vals = ens32.amin(dim=1)
        max_vals = ens32.amax(dim=1)
        minmax = torch.stack((min_vals, max_vals), dim=-1)  # [B, D, 2]

        low_int = torch.floor(q01_q99[..., 0]) - range_pad_int
        high_int = torch.ceil(q01_q99[..., 1]) + range_pad_int
        range_int = torch.stack((low_int, high_int), dim=-1).to(torch.int32)  # [B, D, 2]

        mean_vals = ens32.mean(dim=1, keepdim=True)
        # PCA summaries are stored in centered coordinates relative to the PF mean.
        centered = ens32 - mean_vals

        cov = torch.bmm(centered.transpose(1, 2), centered) / max(1, Np - 1)  # [B, D, D]
        eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float32))  # ascending
        eigvals_desc = torch.flip(eigvals, dims=(-1,))
        eigvecs_desc = torch.flip(eigvecs, dims=(-1,))
        pcs = torch.bmm(centered, eigvecs_desc)  # [B, N, D]
        pca3 = pcs[:, :, :min(3, D)]
        pca_quantiles = torch.full(
            (B, 3, quantile_probs.shape[0]),
            float("nan"),
            device=ens32.device,
            dtype=torch.float32,
        )
        if pca3.shape[-1] > 0:
            pca_q = torch.quantile(pca3, quantile_probs, dim=1).permute(1, 2, 0).contiguous()  # [B, k, K]
            pca_quantiles[:, :pca3.shape[-1], :] = pca_q

        pca2 = pcs[:, :, :min(2, D)]
        pca_range_q01_q99 = torch.full(
            (B, 2, 2),
            float("nan"),
            device=ens32.device,
            dtype=torch.float32,
        )
        pca_range_int = torch.zeros(
            (B, 2, 2),
            device=ens32.device,
            dtype=torch.int32,
        )
        if pca2.shape[-1] > 0:
            pca_range_q = torch.quantile(pca2, range_probs, dim=1).permute(1, 2, 0).contiguous()  # [B, k, 2]
            k2 = int(pca2.shape[-1])
            pca_range_q01_q99[:, :k2, :] = pca_range_q
            pca_low_int = torch.floor(pca_range_q[..., 0]) - range_pad_int
            pca_high_int = torch.ceil(pca_range_q[..., 1]) + range_pad_int
            pca_range_int[:, :k2, 0] = pca_low_int.to(torch.int32)
            pca_range_int[:, :k2, 1] = pca_high_int.to(torch.int32)

        return {
            "quantiles": qvals,
            "range_q01_q99": q01_q99,
            "minmax": minmax,
            "range_int": range_int,
            "pca_eigvals": eigvals_desc,
            "pca_quantiles": pca_quantiles,
            "pca_range_q01_q99": pca_range_q01_q99,
            "pca_range_int": pca_range_int,
        }

    # --- Which batch indices to visualize when saving figures ---
    # Controlled by args.test_plot_index (default [0], also supports "adaptive" and lists like [0,1]).
    can_plot_3d = int(getattr(args, 'ori_dim', 0)) >= 3
    can_plot_ring = int(getattr(args, 'ori_dim', 0)) in [1, 2]
    plot_mode, requested_global_indices = _normalize_global_plot_indices(args)
    unresolved_global_indices = set(requested_global_indices)
    batch_start_index = 0
    pf_ring_cdf_datasets = {"doubling1d", "complex2d"}
    pf_plot_ring_cdf = getattr(args, "dataset", None) in pf_ring_cdf_datasets
    pf_plot_ring_dual_history = getattr(args, "dataset", None) in pf_ring_cdf_datasets
    if save_figure and can_plot_ring:
        print(f"[INFO] Using ring-mapped PF visualization for dataset='{args.dataset}' (ori_dim={args.ori_dim}).")
    if save_figure and (not can_plot_3d and not can_plot_ring):
        print(
            f"[INFO] Skipping PF visualization for dataset='{args.dataset}' "
            f"because ori_dim={args.ori_dim} is unsupported for current plotters."
        )

    with torch.no_grad():
        for batch_ind, batch_v in enumerate(loader):
            batch_v = batch_v.to(device=args.device)  # shape: (T, B, D)
            batch_nan_counts = torch.isnan(batch_v).any(dim=2).sum(dim=0)  # [B]
            if plot_mode == "adaptive":
                vis_indices = _resolve_plot_batch_indices(
                    args=args,
                    batch_size=batch_v.shape[1],
                    nan_counts=batch_nan_counts,
                )
            else:
                vis_indices = _resolve_global_plot_indices_for_batch(
                    global_indices=requested_global_indices,
                    batch_start_index=batch_start_index,
                    batch_size=batch_v.shape[1],
                )
                for lidx in vis_indices:
                    unresolved_global_indices.discard(batch_start_index + lidx)

            # --- Particle Filter Initialization ---
            pf_ens_v_a, batch_init_info = _sample_test_initial_ensemble(
                v0=batch_v[0],
                ensemble_size=args.pf_N,
                args=args,
                initialization_plan=test_init_plan,
                trajectory_start_index=batch_start_index,
                return_info=True,
            )
            if args.dataset == "complex2d":
                pf_ens_v_a = project_to_unit_circle(pf_ens_v_a)

            if save_figure and (can_plot_3d or can_plot_ring):
                save_folder = pf_vis_folder
                os.makedirs(save_folder, exist_ok=True)
                init_prefix_base = (
                    f'{save_folder}/sigma_y{args.sigma_y}_batch{batch_size}_len{traj_len}_pfN{args.pf_N}'
                    f'_timestep0_{args.seed}'
                )
                for bidx in vis_indices:
                    gidx = batch_start_index + bidx
                    plot_pf_initial_distribution(
                        args=args,
                        tensor=pf_ens_v_a[bidx:bidx + 1, :, :].detach().cpu(),
                        num_samples_plot=100000 if can_plot_ring else 1000000,
                        prefix=f"{init_prefix_base}_g{gidx}",
                        true_state=batch_v[0, bidx].detach().cpu(),
                        plot_indices=[0],
                        legend_in_figure=getattr(args, "legend_in_figure", False),
                        plot_cdf=pf_plot_ring_cdf,
                    )

            # These will be stacked and cached per-batch
            batch_prior_means_to_cache, batch_prior_covs_to_cache = [], []
            batch_post_means_to_cache,  batch_post_covs_to_cache  = [], []
            batch_prior_quantiles_to_cache, batch_post_quantiles_to_cache = [], []
            batch_prior_q01_q99_to_cache, batch_post_q01_q99_to_cache = [], []
            batch_prior_minmax_to_cache, batch_post_minmax_to_cache = [], []
            batch_prior_range_int_to_cache, batch_post_range_int_to_cache = [], []
            batch_prior_pca_eigvals_to_cache, batch_post_pca_eigvals_to_cache = [], []
            batch_prior_pca_quantiles_to_cache, batch_post_pca_quantiles_to_cache = [], []
            batch_prior_pca_range_q01_q99_to_cache, batch_post_pca_range_q01_q99_to_cache = [], []
            batch_prior_pca_range_int_to_cache, batch_post_pca_range_int_to_cache = [], []
            batch_post_ess_to_cache = []
            batch_post_weight_entropy_to_cache = []
            batch_post_weight_abundance_to_cache = []
            batch_post_subsamples_to_cache = None
            batch_post_subsample_generator = None
            if int(args.pf_N) > PF_POST_SUBSAMPLE_PARTICLE_THRESHOLD:
                # Keep the long-lived subsample cache on CPU. Preallocating the
                # final layout avoids a second full-sized allocation from
                # stacking hundreds of per-step tensors at the end.
                batch_post_subsamples_to_cache = torch.empty(
                    (
                        len(batch_v) - 1,
                        batch_v.shape[1],
                        PF_POST_SUBSAMPLE_NUM_GROUPS,
                        PF_POST_SUBSAMPLE_GROUP_SIZE,
                        pf_ens_v_a.shape[-1],
                    ),
                    dtype=pf_ens_v_a.dtype,
                    device="cpu",
                )
                # Use a dedicated per-batch stream so diagnostic subsampling
                # cannot change later PF forecast/resampling draws.
                batch_post_subsample_generator = torch.Generator(
                    device=pf_ens_v_a.device
                )
                subsample_seed = (
                    _safe_int_seed(getattr(args, "seed", None), default=0)
                    + 1_000_003 * (batch_ind + 1)
                    + 7_919
                ) % ((1 << 63) - 1)
                batch_post_subsample_generator.manual_seed(subsample_seed)

            batch_rmse_steps = []
            batch_vs_steps = []
            if calculate_es1:
                batch_es1_steps = []

            # --- Metrics at t=0 (posterior at initialization) ---
            true_state_t0 = batch_v[0]  # (B, D)
            metric_particles, metric_truth = _prepare_test_metric_geometry(
                pf_ens_v_a, true_state_t0, dataset=args.dataset,
            )
            rmse_t0 = torch.sqrt(torch.mean((metric_particles.mean(dim=1) - metric_truth) ** 2, dim=1))
            batch_rmse_steps.append(rmse_t0)
            batch_vs_steps.append(
                compute_variogram_score(
                    metric_particles.unsqueeze(0),
                    metric_truth.unsqueeze(0),
                    p=getattr(args, "vs_p", 1.0),
                ).squeeze(0)
            )
            if calculate_es1:
                es1_t0 = compute_es(pf_ens_v_a.unsqueeze(0), true_state_t0.unsqueeze(0), norm_p=1, geometry="circle" if getattr(args, "dataset", None) == "doubling1d" else None)
                batch_es1_steps.append(es1_t0.squeeze(0))

            # --- Generate Observations y_t ---
            obs_y_list = []
            for i in range(len(batch_v)):
                clean_h_step = H_fun(batch_v[i].unsqueeze(1))
                obs_noise_step = _sample_true_obs_noise_like(clean_h_step, test_noise_gen)
                obs_y_step = clean_h_step + args.sigma_y * obs_noise_step
                obs_y_list.append(obs_y_step)

            # --- Main PF Assimilation Loop ---
            for i in range(len(batch_v) - 1):
                # -------- Forecast (PRIOR) step --------
                pf_ens_v_f = _forecast_ensemble(args, pf_ens_v_a, i, forward_fun)

                # Cache PRIOR stats (means/covs)
                prior_mean = torch.mean(pf_ens_v_f, dim=1)                     # (B, D)
                prior_cov  = get_ens_cov(pf_ens_v_f)                           # (B, D, D)
                batch_prior_means_to_cache.append(prior_mean)
                batch_prior_covs_to_cache.append(prior_cov)
                prior_summary = _compute_pf_distribution_summary(pf_ens_v_f)
                batch_prior_quantiles_to_cache.append(prior_summary["quantiles"])
                batch_prior_q01_q99_to_cache.append(prior_summary["range_q01_q99"])
                batch_prior_minmax_to_cache.append(prior_summary["minmax"])
                batch_prior_range_int_to_cache.append(prior_summary["range_int"])
                batch_prior_pca_eigvals_to_cache.append(prior_summary["pca_eigvals"])
                batch_prior_pca_quantiles_to_cache.append(prior_summary["pca_quantiles"])
                batch_prior_pca_range_q01_q99_to_cache.append(prior_summary["pca_range_q01_q99"])
                batch_prior_pca_range_int_to_cache.append(prior_summary["pca_range_int"])

                # Prepare true state for metrics/visualization.
                true_state_ti1 = batch_v[i + 1]  # (B, D)

                # -------- Analysis (POSTERIOR) step --------
                pf_ens_v_a, pf_diag = bootstrap_particle_filter_analysis(
                    pf_ens_v_f,
                    obs_y_list[i + 1].squeeze(1),  # (B, obs_dim)
                    H_fun if not isinstance(H, torch.Tensor) else H.transpose(1, 0),
                    args.sigma_y,
                    resampling_method="multinomial",
                    sigma_reg=args.sigma_reg,
                    max_chunk_size=1000000,
                    resample_on_cpu=False,
                    return_diagnostics=True,
                )
                pf_ens_v_a = torch.clamp(pf_ens_v_a, min=-args.clamp, max=args.clamp)

                # Cache POSTERIOR stats (means/covs)
                post_mean = torch.mean(pf_ens_v_a, dim=1)                      # (B, D)
                post_cov  = get_ens_cov(pf_ens_v_a)                            # (B, D, D)
                batch_post_means_to_cache.append(post_mean)
                batch_post_covs_to_cache.append(post_cov)
                post_summary = _compute_pf_distribution_summary(pf_ens_v_a)
                batch_post_quantiles_to_cache.append(post_summary["quantiles"])
                batch_post_q01_q99_to_cache.append(post_summary["range_q01_q99"])
                batch_post_minmax_to_cache.append(post_summary["minmax"])
                batch_post_range_int_to_cache.append(post_summary["range_int"])
                batch_post_pca_eigvals_to_cache.append(post_summary["pca_eigvals"])
                batch_post_pca_quantiles_to_cache.append(post_summary["pca_quantiles"])
                batch_post_pca_range_q01_q99_to_cache.append(post_summary["pca_range_q01_q99"])
                batch_post_pca_range_int_to_cache.append(post_summary["pca_range_int"])
                batch_post_ess_to_cache.append(pf_diag["ess"])
                batch_post_weight_entropy_to_cache.append(pf_diag["weight_entropy"])
                batch_post_weight_abundance_to_cache.append(pf_diag["weight_abundance"])
                if batch_post_subsamples_to_cache is not None:
                    post_subsamples_step = _sample_pf_posterior_subsamples(
                        pf_ens_v_a,
                        generator=batch_post_subsample_generator,
                    )
                    batch_post_subsamples_to_cache[i].copy_(
                        post_subsamples_step.detach().cpu()
                    )

                # Metrics at t=i+1 using POSTERIOR mean
                metric_particles, metric_truth = _prepare_test_metric_geometry(
                    pf_ens_v_a, true_state_ti1, dataset=args.dataset,
                )
                rmse_ti = torch.sqrt(torch.mean((metric_particles.mean(dim=1) - metric_truth) ** 2, dim=1))
                batch_rmse_steps.append(rmse_ti)
                batch_vs_steps.append(
                    compute_variogram_score(
                        metric_particles.unsqueeze(0),
                        metric_truth.unsqueeze(0),
                        p=getattr(args, "vs_p", 1.0),
                    ).squeeze(0)
                )
                if calculate_es1:
                    es1_ti = compute_es(pf_ens_v_a.unsqueeze(0), true_state_ti1.unsqueeze(0), norm_p=1, geometry="circle" if getattr(args, "dataset", None) == "doubling1d" else None)
                    batch_es1_steps.append(es1_ti.squeeze(0))

                # -------- Visualization (PRIOR + POSTERIOR), both include observation --------
                if save_figure and (can_plot_3d or can_plot_ring):
                    save_folder = pf_vis_folder
                    os.makedirs(save_folder, exist_ok=True)

                    # Use the same time step prefix, but suffix per batch index and type
                    base_prefix = (
                        f'{save_folder}/sigma_y{args.sigma_y}_batch{batch_size}_len{traj_len}_pfN{args.pf_N}'
                        f'_timestep{i+1}_{args.seed}'
                    )

                    # We plot per selected batch index so each figure gets the correct observation vector
                    for bidx in vis_indices:
                        gidx = batch_start_index + bidx
                        if can_plot_3d:
                            # Prepare per-item tensors for the plotting helper (shape: (1, Np, D>=3))
                            prior_cloud_for_plot     = pf_ens_v_f[bidx:bidx+1, :, :].detach().cpu()
                            posterior_cloud_for_plot = pf_ens_v_a[bidx:bidx+1, :, :].detach().cpu()

                            # History trajectory for this item up to current step (shape: steps x 1 x D>=3)
                            hist_traj = batch_v[1:i+2, bidx:bidx+1, :].detach().cpu()

                            # Prior + posterior in one set of projection plots.
                            prefix_pair = f"{base_prefix}_g{gidx}"
                            plot_and_test_point_clouds(
                                args,
                                prior_tensor=prior_cloud_for_plot,
                                posterior_tensor=posterior_cloud_for_plot,
                                num_samples_plot=1000000,
                                prefix=prefix_pair,
                                plot_indices=[0],
                                history_traj=hist_traj,
                                true_state=true_state_ti1[bidx].detach().cpu(),
                                legend_in_figure=getattr(args, "legend_in_figure", False),
                                prior_range_int=prior_summary["range_int"][bidx].detach().cpu(),
                                post_range_int=post_summary["range_int"][bidx].detach().cpu(),
                                prior_pca_range_int=prior_summary["pca_range_int"][bidx].detach().cpu(),
                                post_pca_range_int=post_summary["pca_range_int"][bidx].detach().cpu(),
                                quantile_probs=quantile_probs.detach().cpu(),
                                prior_quantiles=prior_summary["quantiles"][bidx].detach().cpu()[:3],
                                post_quantiles=post_summary["quantiles"][bidx].detach().cpu()[:3],
                                prior_pca_quantiles=prior_summary["pca_quantiles"][bidx].detach().cpu(),
                                post_pca_quantiles=post_summary["pca_quantiles"][bidx].detach().cpu(),
                            )
                        elif can_plot_ring:
                            # Use full state for ring mapping (1D/2D).
                            prior_cloud_for_plot     = pf_ens_v_f[bidx:bidx+1, :, :].detach().cpu()
                            posterior_cloud_for_plot = pf_ens_v_a[bidx:bidx+1, :, :].detach().cpu()
                            hist_traj = batch_v[1:i+2, bidx:bidx+1, :].detach().cpu()
                            obs_x = obs_y_list[i + 1][bidx, 0].detach().cpu()

                            prefix_prior = f"{base_prefix}_g{gidx}_PRIOR"
                            plot_and_test_point_clouds_ring(
                                args,
                                prior_cloud_for_plot,
                                num_samples_plot=100000,
                                prefix=prefix_prior,
                                point_color="blue",
                                observation=obs_x,
                                true_state=true_state_ti1[bidx].detach().cpu(),
                                plot_history=True,
                                plot_indices=[0],
                                history_traj=hist_traj,
                                plot_cdf=pf_plot_ring_cdf,
                                legend_in_figure=getattr(args, "legend_in_figure", False),
                            )
                            if pf_plot_ring_dual_history:
                                plot_and_test_point_clouds_ring(
                                    args,
                                    prior_cloud_for_plot,
                                    num_samples_plot=100000,
                                    prefix=f"{prefix_prior}_nohist",
                                    point_color="blue",
                                    observation=obs_x,
                                    true_state=true_state_ti1[bidx].detach().cpu(),
                                    plot_history=False,
                                    plot_indices=[0],
                                    history_traj=hist_traj,
                                    plot_cdf=pf_plot_ring_cdf,
                                    legend_in_figure=getattr(args, "legend_in_figure", False),
                                )

                            prefix_post = f"{base_prefix}_g{gidx}_POST"
                            plot_and_test_point_clouds_ring(
                                args,
                                posterior_cloud_for_plot,
                                num_samples_plot=100000,
                                prefix=prefix_post,
                                point_color="red",
                                observation=obs_x,
                                true_state=true_state_ti1[bidx].detach().cpu(),
                                plot_history=True,
                                plot_indices=[0],
                                history_traj=hist_traj,
                                plot_cdf=pf_plot_ring_cdf,
                                legend_in_figure=getattr(args, "legend_in_figure", False),
                            )
                            if pf_plot_ring_dual_history:
                                plot_and_test_point_clouds_ring(
                                    args,
                                    posterior_cloud_for_plot,
                                    num_samples_plot=100000,
                                    prefix=f"{prefix_post}_nohist",
                                    point_color="red",
                                    observation=obs_x,
                                    true_state=true_state_ti1[bidx].detach().cpu(),
                                    plot_history=False,
                                    plot_indices=[0],
                                    history_traj=hist_traj,
                                    plot_cdf=pf_plot_ring_cdf,
                                    legend_in_figure=getattr(args, "legend_in_figure", False),
                                )


            # --- Aggregate and Cache Batch Results ---
            is_ring_dataset = str(getattr(args, "dataset", "")).lower() in {"doubling1d", "complex2d"}
            batch_cache_entry = {
                'pf_weight_version': PF_WEIGHT_VERSION,
                'test_initialization_config': get_test_initialization_config(args),
                'test_initialization_mean': batch_init_info['mean'].detach().cpu(),
                'test_initialization_std': batch_init_info['std'].detach().cpu(),
                'test_initialization_offset': (
                    None
                    if batch_init_info['offset'] is None
                    else batch_init_info['offset'].detach().cpu()
                ),
                'test_initialization_std_multiplier': (
                    None
                    if batch_init_info['std_multiplier'] is None
                    else batch_init_info['std_multiplier'].detach().cpu()
                ),
                'prior_means': torch.stack(batch_prior_means_to_cache),  # (T-1, B, D)
                'prior_covs':  torch.stack(batch_prior_covs_to_cache),   # (T-1, B, D, D)
                'post_means':  torch.stack(batch_post_means_to_cache),   # (T-1, B, D)
                'post_covs':   torch.stack(batch_post_covs_to_cache),    # (T-1, B, D, D)
                'quantile_probs': quantile_probs.detach().cpu(),          # (K,)
                'prior_quantiles': torch.stack(batch_prior_quantiles_to_cache),  # (T-1, B, D, K)
                'post_quantiles': torch.stack(batch_post_quantiles_to_cache),    # (T-1, B, D, K)
                'prior_range_q01_q99': torch.stack(batch_prior_q01_q99_to_cache),# (T-1, B, D, 2)
                'post_range_q01_q99': torch.stack(batch_post_q01_q99_to_cache),  # (T-1, B, D, 2)
                'prior_minmax': torch.stack(batch_prior_minmax_to_cache),         # (T-1, B, D, 2)
                'post_minmax': torch.stack(batch_post_minmax_to_cache),           # (T-1, B, D, 2)
                'prior_range_int': torch.stack(batch_prior_range_int_to_cache),   # (T-1, B, D, 2) int32
                'post_range_int': torch.stack(batch_post_range_int_to_cache),     # (T-1, B, D, 2) int32
                'prior_pca_eigvals': torch.stack(batch_prior_pca_eigvals_to_cache), # (T-1, B, D)
                'post_pca_eigvals': torch.stack(batch_post_pca_eigvals_to_cache),   # (T-1, B, D)
                'prior_pca_quantiles': torch.stack(batch_prior_pca_quantiles_to_cache), # (T-1, B, 3, K)
                'post_pca_quantiles': torch.stack(batch_post_pca_quantiles_to_cache),   # (T-1, B, 3, K)
                'prior_pca_range_q01_q99': None if is_ring_dataset else torch.stack(batch_prior_pca_range_q01_q99_to_cache), # (T-1, B, 2, 2)
                'post_pca_range_q01_q99': None if is_ring_dataset else torch.stack(batch_post_pca_range_q01_q99_to_cache),   # (T-1, B, 2, 2)
                'prior_pca_range_int': None if is_ring_dataset else torch.stack(batch_prior_pca_range_int_to_cache),         # (T-1, B, 2, 2) int32
                'post_pca_range_int': None if is_ring_dataset else torch.stack(batch_post_pca_range_int_to_cache),           # (T-1, B, 2, 2) int32
                'post_ess': torch.stack(batch_post_ess_to_cache),                 # (T-1, B)
                'post_weight_entropy': torch.stack(batch_post_weight_entropy_to_cache), # (T-1, B)
                'post_weight_abundance': torch.stack(batch_post_weight_abundance_to_cache), # (T-1, B)
            }
            if batch_post_subsamples_to_cache is not None:
                # Shape: (T-1, B, 4, 1000, D), stored on CPU.
                batch_cache_entry['post_subsamples'] = batch_post_subsamples_to_cache
            all_pf_results_to_cache.append(batch_cache_entry)

            # --- Calculate and Aggregate Average Metrics for the Batch (posterior-based) ---
            rmse_val = torch.mean(torch.stack(batch_rmse_steps), dim=0)                 # (B,)
            metric_truth = unit_circle_embedding(batch_v) if args.dataset == "doubling1d" else batch_v
            rms_val = torch.mean(torch.sqrt(torch.mean(metric_truth ** 2, dim=2)), dim=0)
            all_pf_metrics['rmse']  = torch.cat((all_pf_metrics['rmse'],  rmse_val))
            all_pf_metrics['rrmse'] = torch.cat((all_pf_metrics['rrmse'], rmse_val / rms_val))
            vs_val = torch.mean(torch.stack(batch_vs_steps), dim=0)
            all_pf_metrics['vs'] = torch.cat((all_pf_metrics['vs'], vs_val))
            if calculate_es1:
                es1_val  = torch.mean(torch.stack(batch_es1_steps), dim=0)            # (B,)
                res1_val = es1_val / _energy_score_reference_norm(
                    batch_v, dataset=getattr(args, "dataset", None),
                ).mean(dim=0)
                all_pf_metrics['es1']  = torch.cat((all_pf_metrics['es1'],  es1_val))
                all_pf_metrics['res1'] = torch.cat((all_pf_metrics['res1'], res1_val))

            print("update results")
            batch_start_index += batch_v.shape[1]

    if save_figure and plot_mode == "global" and len(unresolved_global_indices) > 0:
        unresolved_sorted = sorted(list(unresolved_global_indices))
        print(
            f"Warning: some global test_plot_index values were not found in loader batches: "
            f"{unresolved_sorted[:10]}{'...' if len(unresolved_sorted) > 10 else ''}"
        )

    # --- Save All Results to Cache File ---
    print(f"Saving PF results to: {cache_filepath}")
    os.makedirs(cache_dir, exist_ok=True)
    torch.save(all_pf_results_to_cache, cache_filepath)


    # --- Final Metrics Calculation (posterior-based) ---
    if all_pf_metrics['rrmse'].numel() == 0:
        return {}

    valid_B_mask = ~torch.isnan(all_pf_metrics['rrmse'])
    if not valid_B_mask.any():
        return {}

    mean_rrmse, std_rrmse = get_mean_std(all_pf_metrics['rrmse'][valid_B_mask])
    mean_rmse,  std_rmse  = get_mean_std(all_pf_metrics['rmse'][valid_B_mask])

    final_metrics = {
        'mean_rrmse': mean_rrmse,
        'std_rrmse':  std_rrmse,
        'mean_rmse':  mean_rmse,
        'std_rmse':   std_rmse,
    }
    final_metrics['mean_vs'], final_metrics['std_vs'] = get_mean_std(
        all_pf_metrics['vs'][valid_B_mask]
    )

    if calculate_es1:
        mean_es1,  std_es1  = get_mean_std(all_pf_metrics['es1'][valid_B_mask])
        mean_res1, std_res1 = get_mean_std(all_pf_metrics['res1'][valid_B_mask])
        final_metrics.update({
            'mean_es1':  mean_es1,
            'std_es1':   std_es1,
            'mean_res1': mean_res1,
            'std_res1':  std_res1,
        })

    final_metrics['no_nan_percent'] = torch.sum(valid_B_mask).float() / all_pf_metrics['rrmse'].numel() * 100.0

    return final_metrics


def test_model(loader, model_list, args, infl=1, H_info=None, plot_figures=True, fig_name='example_fig', save_pdf=False):
    """
    Runs the learned model-based assimilation and (optionally) compares with PF.

    NEW (timing): Records wall-clock time ONLY for the analysis step per i
    (on active trajectories), across all batches. Also records a trajectory-
    weighted variant that replicates each step duration by the number of
    active trajectories during that step. Appends mean/std (in seconds) to
    final_metrics with keys:
        - 'assim_step_time_mean', 'assim_step_time_std'
        - 'assim_step_time_mean_weighted', 'assim_step_time_std_weighted'
    """
    import os
    import time  # <-- NEW: timing
    import torch

    model, infl_model, local_model, st_model1, st_model2 = model_list
    m = args.N
    test_noise_gen = get_test_noise_generator(args)
    test_init_plan = _make_test_initialization_plan(args, args.device)
    print(f"Test initialization: {describe_test_initialization(args)}")

    # Select forward function
    forward_fun = _get_forward_fun(args)

    # Observation operator
    if H_info is None:
        H_fun, H = mystery_operator((args.ori_dim, args.obs_dim), args.device)
    else:
        H_fun, H = H_info

    model.eval()
    if hasattr(infl_model, 'eval'): infl_model.eval()
    if hasattr(local_model, 'eval'): local_model.eval()
    if hasattr(st_model1, 'eval'): st_model1.eval()
    if hasattr(st_model2, 'eval'): st_model2.eval()

    if plot_figures:
        fig_name = _resolve_test_figure_prefix(
            args=args,
            fig_name=fig_name,
            default_fig_name='example_fig',
        )

    # Optional PF cache
    cached_pf_data = None
    pf_energy_distance_groups: Tuple[int, ...] = ()
    pf_energy_distance_enabled = False
    if args.pf_verification:
        cached_pf_data = _load_cached_pf_avg_results(loader=loader, args=args)
        pf_energy_distance_groups = _resolve_pf_energy_distance_groups(cached_pf_data, args)
        pf_energy_distance_enabled = len(pf_energy_distance_groups) > 0
        if pf_energy_distance_enabled:
            print(
                "PF subsample energy-distance verification enabled "
                f"(saved group indices {list(pf_energy_distance_groups)}, 0=first)."
            )
    use_running_metrics = bool(getattr(args, "streaming_metrics", False))
    metric_dataset = str(getattr(args, "dataset", "") or "").lower()
    metric_geometry = "circle" if metric_dataset == "doubling1d" else "euclidean"

    # Aggregated results
    all_results = {
        'rmse': torch.empty(0, device=args.device),
        'rrmse': torch.empty(0, device=args.device),
        'rrmse_step': None,
        'es1': torch.empty(0, device=args.device),
        'vs': torch.empty(0, device=args.device),
        'res1': torch.empty(0, device=args.device),
        'res1_step': None,
        'pf_sed': torch.empty(0, device=args.device),
        'pf_sed_state_mean': torch.empty(0, device=args.device),
        'pf_sed_pca_mean': torch.empty(0, device=args.device),
        'pf_sed_state_dims': torch.empty((0, PF_CRPS_STATE_DIMS), device=args.device),
        'pf_sed_pca_dims': torch.empty((0, PF_CRPS_PCA_DIMS), device=args.device),
        'snr_var': torch.empty(0, device=args.device),
        'cov_diff': torch.empty(0, device=args.device),
        'rcov_diff': torch.empty(0, device=args.device),
        'pf_rmse': torch.empty(0, device=args.device),
        'pf_rrmse': torch.empty(0, device=args.device),
        'pf_energy_distance': torch.empty(
            (0, len(pf_energy_distance_groups)), device=args.device
        ),
    }
    loc_tensor_all_batches = None

    # NEW: analysis-step timing collectors
    assim_step_times = []              # per analysis step across batches
    assim_step_times_weighted = []     # replicated by #active trajectories
    plot_mode, requested_global_indices = _normalize_global_plot_indices(args)
    unresolved_global_indices = set(requested_global_indices)
    batch_start_index = 0
    pf_style_projection_enabled = bool(
        args.pf_verification
        and str(getattr(args, "dataset", "")).lower() not in {"doubling1d", "complex2d"}
        and int(getattr(args, "ori_dim", 0)) >= 3
    )
    plot_prior_enabled = bool(
        plot_figures and (
            args.dataset in {"lorenz63", "doubling1d", "complex2d"} or pf_style_projection_enabled
        )
    )

    # Rank-hist configuration: component-wise ranks over state dimensions.
    rank_state_dim = int(args.ori_dim)
    rank_seed_default = _safe_int_seed(getattr(args, "seed", None), default=0)
    rank_projection_seed = _safe_int_seed(
        getattr(args, "rank_projection_seed", None),
        default=rank_seed_default,
    )
    rank_tie_break = str(getattr(args, "rank_tie_break", "random")).lower()
    rank_counts_total = torch.zeros((rank_state_dim, int(args.N) + 1), dtype=torch.int64)
    rank_sample_counts_total_by_dim = torch.zeros(rank_state_dim, dtype=torch.int64)
    rank_counts_by_traj_dim_batches: List[torch.Tensor] = []
    rank_sample_counts_by_traj_dim_batches: List[torch.Tensor] = []

    with torch.no_grad():
        for batch_ind, batch_v in enumerate(loader):
            batch_v = batch_v.to(device=args.device)  # [T, B, d]
            B = batch_v.shape[1]
            rank_counts_batch_by_traj_dim = torch.zeros(
                (B, rank_state_dim, int(args.N) + 1),
                dtype=torch.int64,
            )
            rank_sample_counts_batch_by_traj_dim = torch.zeros(
                (B, rank_state_dim),
                dtype=torch.int64,
            )

            # ---- Active mask per-trajectory (B,) ----
            active_mask = torch.ones(B, dtype=torch.bool, device=args.device)

            # Initialize ensemble analysis at t0: [B, N, d]
            ens_v_a = _sample_test_initial_ensemble(
                v0=batch_v[0],
                ensemble_size=m,
                args=args,
                initialization_plan=test_init_plan,
                trajectory_start_index=batch_start_index,
            )

            # Deactivate any trajectories that already contain NaNs after initialization
            init_nan = torch.isnan(ens_v_a).any(dim=(1, 2))
            if init_nan.any():
                active_mask = active_mask & (~init_nan)
                ens_v_a[~active_mask] = torch.nan  # keep shapes; mark inactive with NaN

            cov_diff_list, rcov_diff_list, pf_rmse_list = [], [], []
            pf_energy_distance_list = []
            need_trajectory_cache = (not use_running_metrics) or plot_figures
            running_metric_store = _init_running_test_batch_metrics() if use_running_metrics else None
            pf_metric_cache = None
            if args.pf_verification and use_running_metrics:
                pf_metric_cache = _prepare_pf_running_metric_cache(
                    pf_entry=cached_pf_data[batch_ind],
                    device=args.device,
                    ens_dtype=ens_v_a.dtype,
                    max_pca_dims=PF_CRPS_PCA_DIMS,
                )

            ens_list = [ens_v_a] if need_trajectory_cache else None
            if plot_prior_enabled:
                ens_f_list = [torch.full_like(ens_v_a, float('nan'))]  # no prior at t=0
            loc_records = []

            # Precompute noisy observations for all times (independent of active_mask)
            obs_y_list = []
            clean_h_list = []
            for i in range(len(batch_v)):
                clean_h_step = H_fun(batch_v[i].unsqueeze(1))
                obs_noise_step = _sample_true_obs_noise_like(clean_h_step, test_noise_gen)
                obs_y_step = clean_h_step + args.sigma_y * obs_noise_step
                obs_y_list.append(obs_y_step)
                clean_h_list.append(clean_h_step.squeeze(1))

            d_state_batch = int(batch_v.shape[-1])
            d_obs_batch = int(obs_y_list[0].shape[-1]) if len(obs_y_list) > 0 else int(args.obs_dim)
            (
                coords_state_runtime,
                coords_obs_runtime,
                loc_domain_runtime,
                loc_lvy_runtime,
                loc_lyy_runtime,
            ) = _build_runtime_localization_geometry(
                args=args,
                d_state=d_state_batch,
                d_obs=d_obs_batch,
                dtype=batch_v.dtype,
            )

            h_tensor = torch.stack(clean_h_list, dim=0)
            snr_var_batch = _compute_traj_snr_var_from_hvalues(h_tensor, args.sigma_y)
            all_results['snr_var'] = torch.cat((all_results['snr_var'], snr_var_batch))

            if use_running_metrics:
                _record_running_test_batch_step(
                    metric_store=running_metric_store,
                    ens_step=ens_v_a,
                    true_step=batch_v[0],
                    vs_p=getattr(args, "vs_p", 1.0),
                    geometry=metric_geometry,
                    dataset=metric_dataset,
                )
                rank_stats_step0 = compute_ensemble_rank_histogram(
                    ens_states=ens_v_a.unsqueeze(0),
                    true_states=batch_v[0].unsqueeze(0),
                    tie_break=rank_tie_break,
                    seed=rank_projection_seed + batch_ind * max(1, len(batch_v)),
                    return_rank_events=True,
                )
                rank_counts_total += rank_stats_step0["counts_by_dim"].to(dtype=torch.int64)
                rank_sample_counts_total_by_dim += rank_stats_step0["sample_counts_by_dim"].to(dtype=torch.int64)
                _accumulate_rank_histogram_events_(
                    rank_counts_batch_by_traj_dim,
                    rank_sample_counts_batch_by_traj_dim,
                    rank_stats_step0,
                )

            # Time loop
            for i in range(len(batch_v) - 1):
                # Early bail: if no active trajectories remain, append a NaN step to keep time length and continue
                if not active_mask.any():
                    if need_trajectory_cache:
                        ens_list.append(torch.full_like(ens_v_a, float('nan')))
                    if plot_prior_enabled:
                        ens_f_list.append(torch.full_like(ens_v_a, float('nan')))
                    if use_running_metrics:
                        nan_ens_step = torch.full_like(ens_v_a, float('nan'))
                        pf_sed_step = None
                        if args.pf_verification:
                            pf_sed_step = _compute_dynamic_quantile_sed_from_pf_post_step(
                                ens_step=nan_ens_step,
                                pf_metric_cache=pf_metric_cache if pf_metric_cache is not None else {},
                                step_idx=i,
                                max_state_dims=PF_CRPS_STATE_DIMS,
                                max_pca_dims=PF_CRPS_PCA_DIMS,
                                return_details=True, dataset=getattr(args, "dataset", None),
                            )
                        _record_running_test_batch_step(
                            metric_store=running_metric_store,
                            ens_step=nan_ens_step,
                            true_step=batch_v[i + 1],
                            pf_sed_breakdown=pf_sed_step,
                            vs_p=getattr(args, "vs_p", 1.0),
                            geometry=metric_geometry,
                            dataset=metric_dataset,
                        )
                    continue  # keep T length for plotting/metrics

                # -------- Forecast step (not timed here) --------
                ens_v_f = _forecast_ensemble(args, ens_v_a, i, forward_fun)

                # Deactivate offending trajectories that became NaN after forecast
                nan_now = torch.isnan(ens_v_f).any(dim=(1, 2))
                if nan_now.any():
                    active_mask = active_mask & (~nan_now)
                    ens_v_f[~active_mask] = torch.nan
                if plot_prior_enabled:
                    ens_f_list.append(ens_v_f)

                # Active indices
                idx_active = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)

                # Prepare container for next analysis; default NaNs for inactive
                ens_v_a_next = torch.full_like(ens_v_f, float('nan'))

                if idx_active.numel() > 0:
                    # Slice active trajectories only
                    ens_v_f_active = ens_v_f.index_select(0, idx_active)                 # [B_active, N, d]
                    obs_y = obs_y_list[i + 1]                                            # [T,B,?] -> [B,1,d_obs]
                    obs_y_active = obs_y.index_select(0, idx_active)                     # [B_active, 1, d_obs]

                    # ------ BEGIN TIMED ANALYSIS STEP ------
                    t0 = time.perf_counter()

                    # Compute H(ens) and innovation on active subset
                    hv_active = H_fun(ens_v_f_active)                                    # [B_active, N, d_obs]
                    r_noise_active = mean0(args.sigma_y * torch.randn_like(hv_active, device=args.device))
                    ens_i_innov_active = obs_y_active - hv_active - r_noise_active

                    # Means on active subset
                    mean_hv_active = torch.mean(hv_active, dim=1, keepdim=True)
                    mean_ens_v_f_active = torch.mean(ens_v_f_active, dim=1, keepdim=True)

                    # Analysis step (delegated to learned components)
                    ens_v_a_active, loc_nn_output = _process_analysis_step(
                        args, model_list, ens_v_f_active, hv_active, obs_y_active, ens_i_innov_active,
                        mean_ens_v_f_active, mean_hv_active
                    )

                    # Record localization-related outputs if any
                    if loc_nn_output is not None:
                        loc_records.append(loc_nn_output)

                    # Inflation / post-processing on active subset only
                    ens_v_a_active = post_process(ens_v_a_active, infl=infl)

                    # ------ END TIMED ANALYSIS STEP ------
                    t1 = time.perf_counter()
                    duration = t1 - t0
                    assim_step_times.append(duration)
                    num_active = int(idx_active.numel())
                    if num_active > 0:
                        assim_step_times_weighted.extend([duration] * num_active)

                    # Scatter active results back; inactive remain NaN
                    ens_v_a_next.index_copy_(0, idx_active, ens_v_a_active)

                # Move to next analysis state
                ens_v_a = ens_v_a_next
                if args.dataset == "doubling1d":
                    # Canonical torus coordinates for all evaluation metrics.
                    # The doubling forecast is invariant under integer shifts.
                    ens_v_a = torch.remainder(ens_v_a, 1.0)
                if need_trajectory_cache:
                    ens_list.append(ens_v_a)

                # PF verification: compute only for current active subset, scatter back
                if args.pf_verification and idx_active.numel() > 0:
                    pf_entry = cached_pf_data[batch_ind]
                    pf_post_means = _get_pf_cached_post_means(pf_entry)
                    pf_post_covs = _get_pf_cached_post_covs(pf_entry)
                    if pf_post_means is None or pf_post_covs is None:
                        raise KeyError(
                            "PF cache entry must contain either (post_means, post_covs) or legacy (means, covs)."
                        )
                    pf_mean_a_full = pf_post_means[i]     # [B, d]
                    pf_cov_ens_a_full = pf_post_covs[i]   # [B, d, d]

                    pf_mean_a = pf_mean_a_full.index_select(0, idx_active)
                    pf_cov_ens_a = pf_cov_ens_a_full.index_select(0, idx_active)

                    our_method_mean_a = torch.mean(ens_v_a.index_select(0, idx_active), dim=1)  # [B_active, d]
                    pf_rmse_active = torch.sqrt(torch.mean((our_method_mean_a - pf_mean_a)**2, dim=-1))  # [B_active]

                    # Optional dataset-specific masking (rossler)
                    if args.dataset == 'rossler':
                        cond = batch_v[i + 1, :, 2] <= 5
                        cond_active = cond.index_select(0, idx_active)
                        pf_rmse_active = pf_rmse_active.masked_fill(cond_active, float('nan'))

                    # Scatter PF RMSE back to full B vector
                    pf_rmse_full = torch.full((B,), float('nan'), device=args.device)
                    pf_rmse_full.index_copy_(0, idx_active, pf_rmse_active)
                    pf_rmse_list.append(pf_rmse_full)

                    # Covariance diffs on active subset and scatter back
                    cov_ens_a_active = get_ens_cov(ens_v_a.index_select(0, idx_active))     # [B_active, d, d]
                    cov_diff_active = torch.norm(cov_ens_a_active - pf_cov_ens_a, p='fro', dim=(-2, -1))
                    rcov_diff_active = cov_diff_active / torch.norm(pf_cov_ens_a, p='fro', dim=(-2, -1))

                    if args.dataset == 'rossler':
                        cond_active = cond.index_select(0, idx_active)
                        cov_diff_active = cov_diff_active.masked_fill(cond_active, float('nan'))
                        rcov_diff_active = rcov_diff_active.masked_fill(cond_active, float('nan'))

                    cov_diff_full = torch.full((B,), float('nan'), device=args.device)
                    rcov_diff_full = torch.full((B,), float('nan'), device=args.device)
                    cov_diff_full.index_copy_(0, idx_active, cov_diff_active)
                    rcov_diff_full.index_copy_(0, idx_active, rcov_diff_active)
                    cov_diff_list.append(cov_diff_full)
                    rcov_diff_list.append(rcov_diff_full)

                    pf_energy_distance_step = _compute_pf_subsample_energy_distance_groups_step(
                        ens_step=ens_v_a,
                        pf_entry=pf_entry,
                        step_idx=i,
                        group_indices=pf_energy_distance_groups,
                        dataset=getattr(args, "dataset", None),
                    )
                    if pf_energy_distance_step is not None:
                        pf_energy_distance_list.append(pf_energy_distance_step)

                if use_running_metrics:
                    pf_sed_step = None
                    if args.pf_verification:
                        pf_sed_step = _compute_dynamic_quantile_sed_from_pf_post_step(
                            ens_step=ens_v_a,
                            pf_metric_cache=pf_metric_cache if pf_metric_cache is not None else {},
                            step_idx=i,
                            max_state_dims=PF_CRPS_STATE_DIMS,
                            max_pca_dims=PF_CRPS_PCA_DIMS,
                            return_details=True, dataset=getattr(args, "dataset", None),
                        )
                    _record_running_test_batch_step(
                        metric_store=running_metric_store,
                        ens_step=ens_v_a,
                        true_step=batch_v[i + 1],
                        pf_sed_breakdown=pf_sed_step,
                        vs_p=getattr(args, "vs_p", 1.0),
                        geometry=metric_geometry,
                        dataset=metric_dataset,
                    )
                    rank_stats_step = compute_ensemble_rank_histogram(
                        ens_states=ens_v_a.unsqueeze(0),
                        true_states=batch_v[i + 1].unsqueeze(0),
                        tie_break=rank_tie_break,
                        seed=rank_projection_seed + batch_ind * max(1, len(batch_v)) + (i + 1),
                        return_rank_events=True,
                    )
                    rank_counts_total += rank_stats_step["counts_by_dim"].to(dtype=torch.int64)
                    rank_sample_counts_total_by_dim += rank_stats_step["sample_counts_by_dim"].to(dtype=torch.int64)
                    _accumulate_rank_histogram_events_(
                        rank_counts_batch_by_traj_dim,
                        rank_sample_counts_batch_by_traj_dim,
                        rank_stats_step,
                    )

            # Stack ensembles over time: [T, B, N, d]
            ens_tensor = torch.stack(ens_list) if need_trajectory_cache else None
            ens_prior_tensor = torch.stack(ens_f_list) if plot_prior_enabled else None

            if use_running_metrics:
                running_batch_metrics = _finalize_running_test_batch_metrics(
                    metric_store=running_metric_store,
                    batch_size=B,
                    device=args.device,
                )
                rmse_steps = running_batch_metrics["rmse_steps"]
                rms_steps = running_batch_metrics["rms_steps"]
                rrmse_step_vals = running_batch_metrics["rrmse_step_vals"]
                rrmse_val = running_batch_metrics["rrmse_val"]
                es1_steps = running_batch_metrics["es1_steps"]
                es1_val = running_batch_metrics["es1_val"]
                vs_val = running_batch_metrics["vs_val"]
                truth_norm_steps = running_batch_metrics["truth_norm_steps"]
                res1_step_vals = running_batch_metrics["res1_step_vals"]
                res1_val = running_batch_metrics["res1_val"]
                pf_sed_breakdown = running_batch_metrics["pf_sed_breakdown"]
                rmse_val = running_batch_metrics["rmse_val"]
                rms_val = running_batch_metrics["rms_val"]
            else:
                # Metrics (NaNs are handled later by masks)
                metric_ens_tensor, metric_batch_v = _prepare_test_metric_geometry(
                    ens_states=ens_tensor,
                    true_states=batch_v,
                    geometry=metric_geometry,
                    dataset=metric_dataset,
                )
                rmse_steps = torch.sqrt(
                    torch.mean((metric_ens_tensor.mean(dim=2) - metric_batch_v) ** 2, dim=2)
                )
                rms_steps = torch.sqrt(torch.mean(metric_batch_v ** 2, dim=2))
                rrmse_step_vals, rrmse_val = _compute_relative_metric_variants(
                    step_metric=rmse_steps,
                    step_reference=rms_steps,
                )

                es1_steps = compute_es(
                    ens_states=ens_tensor if metric_dataset == "doubling1d" else metric_ens_tensor,
                    true_states=batch_v if metric_dataset == "doubling1d" else metric_batch_v,
                    norm_p=1,
                    geometry=metric_geometry,
                )
                es1_val = torch.mean(es1_steps, dim=0)
                vs_val = torch.mean(
                    compute_variogram_score(
                        ens_states=metric_ens_tensor,
                        true_states=metric_batch_v,
                        p=getattr(args, "vs_p", 1.0),
                    ),
                    dim=0,
                )
                truth_norm_steps = torch.norm(metric_batch_v, p=2, dim=2)
                res1_step_vals, res1_val = _compute_relative_metric_variants(
                    step_metric=es1_steps,
                    step_reference=truth_norm_steps,
                )
                if args.pf_verification:
                    pf_sed_breakdown = _compute_dynamic_quantile_sed_from_pf_post(
                        ens_tensor=ens_tensor,
                        pf_entry=cached_pf_data[batch_ind],
                        max_state_dims=PF_CRPS_STATE_DIMS,
                        max_pca_dims=PF_CRPS_PCA_DIMS,
                        return_details=True, dataset=getattr(args, "dataset", None),
                    )
                else:
                    pf_sed_breakdown = _empty_pf_sed_breakdown(
                        batch_size=B,
                        device=args.device,
                        max_state_dims=PF_CRPS_STATE_DIMS,
                        max_pca_dims=PF_CRPS_PCA_DIMS,
                    )
                rmse_val = torch.mean(rmse_steps, dim=0)
                rms_val = torch.mean(rms_steps, dim=0)

                rank_stats_batch = compute_ensemble_rank_histogram(
                    ens_states=ens_tensor,
                    true_states=batch_v,
                    tie_break=rank_tie_break,
                    seed=rank_projection_seed + batch_ind,
                    return_rank_events=True,
                )
                rank_counts_total += rank_stats_batch["counts_by_dim"].to(dtype=torch.int64)
                rank_sample_counts_total_by_dim += rank_stats_batch["sample_counts_by_dim"].to(dtype=torch.int64)
                _accumulate_rank_histogram_events_(
                    rank_counts_batch_by_traj_dim,
                    rank_sample_counts_batch_by_traj_dim,
                    rank_stats_batch,
                )

            rank_counts_by_traj_dim_batches.append(rank_counts_batch_by_traj_dim)
            rank_sample_counts_by_traj_dim_batches.append(rank_sample_counts_batch_by_traj_dim)

            # Aggregate metrics
            all_results['rmse'] = torch.cat((all_results['rmse'], rmse_val))
            all_results['rrmse'] = torch.cat((all_results['rrmse'], rrmse_val))
            all_results['rrmse_step'] = _append_metric_step_matrix(all_results['rrmse_step'], rrmse_step_vals)
            all_results['es1'] = torch.cat((all_results['es1'], es1_val))
            all_results['vs'] = torch.cat((all_results['vs'], vs_val))
            all_results['res1'] = torch.cat((all_results['res1'], res1_val))
            all_results['res1_step'] = _append_metric_step_matrix(all_results['res1_step'], res1_step_vals)
            _append_pf_sed_breakdown(all_results, pf_sed_breakdown)
            if args.pf_verification and len(pf_rmse_list) > 0:
                # Use nanmean over time for PF-based metrics
                all_results['cov_diff'] = torch.cat((all_results['cov_diff'], torch.stack(cov_diff_list).nanmean(0)))
                all_results['rcov_diff'] = torch.cat((all_results['rcov_diff'], torch.stack(rcov_diff_list).nanmean(0)))
                all_results['pf_rmse'] = torch.cat((all_results['pf_rmse'], torch.stack(pf_rmse_list).nanmean(0)))
                all_results['pf_rrmse'] = torch.cat((all_results['pf_rrmse'], torch.stack(pf_rmse_list).nanmean(0) / rms_val))
            if pf_energy_distance_enabled:
                if len(pf_energy_distance_list) > 0:
                    pf_energy_distance_batch = torch.stack(pf_energy_distance_list).nanmean(0)
                else:
                    pf_energy_distance_batch = torch.full(
                        (B, len(pf_energy_distance_groups)),
                        float("nan"),
                        device=args.device,
                        dtype=torch.float32,
                    )
                all_results['pf_energy_distance'] = torch.cat(
                    (
                        all_results['pf_energy_distance'],
                        pf_energy_distance_batch,
                    )
                )

            # Localization tensor collection (unchanged)
            if args.v == "CorrTerms" and not args.no_localization and len(loc_records) > 0:
                current_loc_tensor = torch.stack(loc_records).unsqueeze(0)
                if loc_tensor_all_batches is None:
                    loc_tensor_all_batches = current_loc_tensor
                else:
                    try:
                        loc_tensor_all_batches = torch.cat((loc_tensor_all_batches, current_loc_tensor), dim=0)
                    except Exception as e:
                        print(f"Warning: Could not concatenate loc_tensors due to shape mismatch or other error: {e}")

            # Build observation tensor for plotting (unchanged)
            observations = _build_observation_plot_tensor(args, batch_v, obs_y_list)

            if plot_figures and plot_mode == "global":
                local_plot_indices = _resolve_global_plot_indices_for_batch(
                    global_indices=requested_global_indices,
                    batch_start_index=batch_start_index,
                    batch_size=B,
                )
                for lidx in local_plot_indices:
                    unresolved_global_indices.discard(batch_start_index + lidx)

                if len(local_plot_indices) > 0:
                    if pf_style_projection_enabled:
                        _plot_pf_style_projections_from_cache(
                            args=args,
                            ens_post_tensor=ens_tensor,
                            ens_prior_tensor=ens_prior_tensor,
                            true_tensor=batch_v,
                            pf_entry=cached_pf_data[batch_ind],
                            fig_name=fig_name,
                            plot_batch_indices=local_plot_indices,
                            batch_start_index=batch_start_index,
                            global_index_naming=True,
                        )
                    else:
                        ens_plot = ens_tensor
                        true_plot = batch_v
                        compare_plot = batch_v
                        obs_plot = observations

                        if args.pf_verification:
                            pf_post_means = _get_pf_cached_post_means(cached_pf_data[batch_ind])
                            if pf_post_means is None:
                                raise KeyError("PF cache entry missing post means.")
                            true_plot = true_plot[1:]
                            compare_plot = pf_post_means
                            ens_plot = ens_plot[1:]
                            obs_plot = obs_plot[1:]
                            # After dropping the t=0 initialization frame, keep displayed
                            # step labels aligned with the original 1-based trajectory steps.
                            step_offset = 1
                        else:
                            step_offset = 0

                        _plot_test_visualizations(
                            args=args,
                            ens_tensor=ens_plot,
                            true_tensor=true_plot,
                            comparison_tensor=compare_plot,
                            observations=obs_plot,
                            fig_name=fig_name,
                            save_pdf=save_pdf,
                            step_offset=step_offset,
                            plot_batch_indices=local_plot_indices,
                            batch_start_index=batch_start_index,
                            global_index_naming=True,
                            ens_color='tab:red',
                            ring_plot_history=False,
                            enable_highdim_slices=True,
                        )
                        if plot_prior_enabled and ens_prior_tensor is not None and ens_prior_tensor.shape[0] > 1:
                            _plot_test_visualizations(
                                args=args,
                                ens_tensor=ens_prior_tensor[1:],
                                true_tensor=batch_v[1:],
                                comparison_tensor=batch_v[1:],
                                observations=observations[1:],
                                fig_name=fig_name + "_prior",
                                save_pdf=save_pdf,
                                step_offset=1,
                                plot_batch_indices=local_plot_indices,
                                batch_start_index=batch_start_index,
                                global_index_naming=True,
                                ens_color='tab:blue',
                                ring_plot_history=False,
                                enable_highdim_slices=True,
                            )
            batch_start_index += B

    if plot_figures and plot_mode == "adaptive":
        if pf_style_projection_enabled:
            nan_per_step = torch.isnan(ens_tensor).any(dim=(2, 3))
            nan_counts = nan_per_step.sum(dim=0)
            adaptive_indices = _resolve_plot_batch_indices(
                args=args,
                batch_size=ens_tensor.shape[1],
                nan_counts=nan_counts,
            )
            _plot_pf_style_projections_from_cache(
                args=args,
                ens_post_tensor=ens_tensor,
                ens_prior_tensor=ens_prior_tensor,
                true_tensor=batch_v,
                pf_entry=cached_pf_data[-1],
                fig_name=fig_name,
                plot_batch_indices=adaptive_indices,
                batch_start_index=0,
                global_index_naming=False,
            )
        else:
            ens_plot = ens_tensor
            true_plot = batch_v
            compare_plot = batch_v
            obs_plot = observations

            # With PF verification, compare ensemble means against PF posterior means,
            # while keeping per-step snapshot markers on true states.
            if args.pf_verification:
                pf_post_means = _get_pf_cached_post_means(cached_pf_data[-1])
                if pf_post_means is None:
                    raise KeyError("PF cache entry missing post means.")
                true_plot = true_plot[1:]
                compare_plot = pf_post_means
                ens_plot = ens_plot[1:]
                obs_plot = obs_plot[1:]
                # After dropping the t=0 initialization frame, keep displayed
                # step labels aligned with the original 1-based trajectory steps.
                step_offset = 1
            else:
                step_offset = 0

            _plot_test_visualizations(
                args=args,
                ens_tensor=ens_plot,
                true_tensor=true_plot,
                comparison_tensor=compare_plot,
                observations=obs_plot,
                fig_name=fig_name,
                save_pdf=save_pdf,
                step_offset=step_offset,
                ens_color='tab:red',
                ring_plot_history=False,
                enable_highdim_slices=True,
            )
            if plot_prior_enabled and ens_prior_tensor is not None and ens_prior_tensor.shape[0] > 1:
                _plot_test_visualizations(
                    args=args,
                    ens_tensor=ens_prior_tensor[1:],
                    true_tensor=batch_v[1:],
                    comparison_tensor=batch_v[1:],
                    observations=observations[1:],
                    fig_name=fig_name + "_prior",
                    save_pdf=save_pdf,
                    step_offset=1,
                    ens_color='tab:blue',
                    ring_plot_history=False,
                    enable_highdim_slices=True,
                )
    elif plot_figures and len(unresolved_global_indices) > 0:
        unresolved_sorted = sorted(list(unresolved_global_indices))
        print(
            f"Warning: some global test_plot_index values were not found in loader batches: "
            f"{unresolved_sorted[:10]}{'...' if len(unresolved_sorted) > 10 else ''}"
        )

    # Final metrics
    final_metrics = {}
    if args.pf_verification:
        reference_versions = {entry.get("pf_weight_version") for entry in cached_pf_data}
        final_metrics["pf_reference"] = {
            "weight_version": next(iter(reference_versions)) if len(reference_versions) == 1 else "mixed",
            "archived_reference": None in reference_versions,
            "verification_seed": getattr(args, "pf_verification_seed", 42),
        }

    if all_results['rrmse'].numel() == 0:
        metrics_keys = ['mean_rmse', 'std_rmse',
                        'mean_rrmse', 'std_rrmse', 'mean_rrmse_step', 'std_rrmse_step',
                        'mean_rrmse_traj', 'std_rrmse_traj', 'mean_es1', 'std_es1', 'mean_res1', 'std_res1',
                        'mean_res1_step', 'std_res1_step', 'mean_res1_traj', 'std_res1_traj',
                        'mean_pf_sed', 'std_pf_sed',
                        'mean_pf_cov_diff', 'std_pf_cov_diff',
                        'mean_pf_rcov_diff', 'std_pf_rcov_diff', 'mean_pf_rmse', 'std_pf_rmse',
                        'mean_pf_rrmse', 'std_pf_rrmse']
        final_metrics = {key: float('nan') for key in metrics_keys}
        final_metrics['no_nan_percent'] = 0.0
    else:
        nan_mask = torch.isnan(all_results['rrmse'])
        valid_B_mask = ~nan_mask

        if not valid_B_mask.any():
            metrics_keys = ['mean_rmse', 'std_rmse',
                            'mean_rrmse', 'std_rrmse', 'mean_rrmse_step', 'std_rrmse_step',
                            'mean_rrmse_traj', 'std_rrmse_traj', 'mean_es1', 'std_es1', 'mean_res1', 'std_res1',
                            'mean_res1_step', 'std_res1_step', 'mean_res1_traj', 'std_res1_traj',
                            'mean_pf_sed', 'std_pf_sed',
                            'mean_pf_cov_diff', 'std_pf_cov_diff',
                            'mean_pf_rcov_diff', 'std_pf_rcov_diff', 'mean_pf_rmse', 'std_pf_rmse',
                            'mean_pf_rrmse', 'std_pf_rrmse']
            final_metrics = {key: float('nan') for key in metrics_keys}
            final_metrics['no_nan_percent'] = 0.0
        else:
            final_metrics['mean_rmse'], final_metrics['std_rmse'] = get_mean_std(all_results['rmse'][valid_B_mask])
            final_metrics['mean_es1'], final_metrics['std_es1'] = get_mean_std(all_results['es1'][valid_B_mask])
            final_metrics['no_nan_percent'] = torch.sum(valid_B_mask).float() / all_results['rrmse'].numel() * 100.0
            if args.pf_verification:
                final_metrics['mean_pf_cov_diff'], final_metrics['std_pf_cov_diff'] = get_mean_std(all_results['cov_diff'][valid_B_mask])
                final_metrics['mean_pf_rcov_diff'], final_metrics['std_pf_rcov_diff'] = get_mean_std(all_results['rcov_diff'][valid_B_mask])
                final_metrics['mean_pf_rmse'], final_metrics['std_pf_rmse'] = get_mean_std(all_results['pf_rmse'][valid_B_mask])
                final_metrics['mean_pf_rrmse'], final_metrics['std_pf_rrmse'] = get_mean_std(all_results['pf_rrmse'][valid_B_mask])

    # Keep PF-SED masking consistent with RMSE masking:
    # if valid_B_mask exists (even if all False), pass it through so summaries become NaN.
    valid_mask_for_pf = valid_B_mask if ('valid_B_mask' in locals()) else None
    final_metrics['mean_vs'], final_metrics['std_vs'] = _get_masked_traj_metric_mean_std(
        all_results['vs'], valid_mask_for_pf
    )
    _add_relative_metric_summary_metrics(final_metrics, all_results, valid_mask_for_pf, metric_key='rrmse')
    _add_relative_metric_summary_metrics(final_metrics, all_results, valid_mask_for_pf, metric_key='res1')
    _add_pf_sed_summary_metrics(final_metrics, all_results, valid_mask_for_pf)
    _add_pf_energy_distance_summary_metrics(
        final_metrics,
        all_results,
        valid_mask_for_pf,
        enabled=pf_energy_distance_enabled,
        group_indices=pf_energy_distance_groups,
    )

    snr_values = all_results['snr_var']
    finite_snr_mask = torch.isfinite(snr_values)
    if finite_snr_mask.any():
        final_metrics['mean_snr_var'], final_metrics['std_snr_var'] = get_mean_std(snr_values[finite_snr_mask])
    else:
        final_metrics['mean_snr_var'] = float('nan')
        final_metrics['std_snr_var'] = float('nan')

    if torch.any(rank_sample_counts_total_by_dim > 0):
        rank_stats_total = summarize_rank_histogram_counts_by_dim(
            rank_counts_total,
            rank_sample_counts_total_by_dim,
        )
        final_metrics['rank_hist_counts'] = rank_stats_total['counts'].tolist()
        final_metrics['rank_hist_probs'] = rank_stats_total['probabilities'].tolist()
        final_metrics['rank_total_samples'] = int(rank_stats_total['total_samples'])
        final_metrics['rank_num_state_dims'] = int(rank_stats_total['num_state_dims'])
        final_metrics['rank_freq_var'] = float(rank_stats_total['freq_var'])
        final_metrics['rank_freq_var_by_dim'] = rank_stats_total['freq_var_by_dim'].tolist()
    else:
        final_metrics['rank_hist_counts'] = [0 for _ in range(int(args.N) + 1)]
        final_metrics['rank_hist_probs'] = [float('nan') for _ in range(int(args.N) + 1)]
        final_metrics['rank_total_samples'] = 0
        final_metrics['rank_num_state_dims'] = int(rank_state_dim)
        final_metrics['rank_freq_var'] = float('nan')
        final_metrics['rank_freq_var_by_dim'] = [float('nan') for _ in range(int(rank_state_dim))]

    final_metrics['metric_geometry'] = (
        'unit_circle_chordal' if metric_dataset == 'doubling1d' else 'euclidean'
    )
    final_metrics['metric_geometry_version'] = 2
    final_metrics['pf_sed_geometry'] = (
        'unit_circle_chordal_quantile_ed' if metric_dataset == 'doubling1d'
        else 'projected_quantile_ed'
    )
    final_metrics['pf_sed_geometry_version'] = 2

    _add_rank_trajectory_summary_metrics(
        final_metrics,
        rank_counts_by_traj_dim_batches,
        rank_sample_counts_by_traj_dim_batches,
        valid_mask_for_pf,
    )

    # ---- NEW: compute analysis-step timing stats and attach to final_metrics ----
    if len(assim_step_times) > 0:
        t_tensor = torch.tensor(assim_step_times, dtype=torch.float64)
        final_metrics['assim_step_time_mean'] = float(t_tensor.mean().item())
        final_metrics['assim_step_time_std']  = float(t_tensor.std(unbiased=False).item())
    else:
        final_metrics['assim_step_time_mean'] = float('nan')
        final_metrics['assim_step_time_std']  = float('nan')

    if len(assim_step_times_weighted) > 0:
        tw_tensor = torch.tensor(assim_step_times_weighted, dtype=torch.float64)
        final_metrics['assim_step_time_mean_weighted'] = float(tw_tensor.mean().item())
        final_metrics['assim_step_time_std_weighted']  = float(tw_tensor.std(unbiased=False).item())
    else:
        final_metrics['assim_step_time_mean_weighted'] = float('nan')
        final_metrics['assim_step_time_std_weighted']  = float('nan')

    # Return one localization tensor (unchanged)
    final_loc_tensor_to_return = loc_tensor_all_batches[0] if loc_tensor_all_batches is not None and loc_tensor_all_batches.shape[0] > 0 else torch.empty(1, device=args.device)
    final_metrics['loc_tensor'] = final_loc_tensor_to_return

    return final_metrics




def _is_finite_scalar(value):
    """Return True when value can be treated as a finite scalar."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return False
        value = value.item()
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _has_finite_metric_values(results, *keys):
    """Return True when all requested metrics exist and are finite scalars."""
    return all(key in results and _is_finite_scalar(results[key]) for key in keys)


def _print_mean_std_metric(results, label, mean_key, std_key, decimals=3, skip_nan=False):
    """Print a mean±std metric only when the required keys are available."""
    if mean_key not in results or std_key not in results:
        return False
    if skip_nan and not _has_finite_metric_values(results, mean_key, std_key):
        return False
    print(f"{label}: {results[mean_key]:.{decimals}f} ± {results[std_key]:.{decimals}f}")
    return True


def print_test_results(results):
    """Pretty-print test metrics including optional timing stats (times in ms)."""
    # Core metrics
    _print_mean_std_metric(results, "RMSE", "mean_rmse", "std_rmse")
    printed_rrmse_step = _print_mean_std_metric(results, "RRMSE-step", "mean_rrmse_step", "std_rrmse_step")
    printed_rrmse_traj = _print_mean_std_metric(results, "RRMSE-traj", "mean_rrmse_traj", "std_rrmse_traj")
    if not printed_rrmse_step and not printed_rrmse_traj:
        _print_mean_std_metric(results, "RRMSE", "mean_rrmse", "std_rrmse")
    elif not printed_rrmse_traj:
        _print_mean_std_metric(results, "RRMSE-traj", "mean_rrmse", "std_rrmse")
    _print_mean_std_metric(results, "ES1", "mean_es1", "std_es1")
    _print_mean_std_metric(results, "VS", "mean_vs", "std_vs", skip_nan=True)
    printed_res1_step = _print_mean_std_metric(results, "RES1-step", "mean_res1_step", "std_res1_step")
    printed_res1_traj = _print_mean_std_metric(results, "RES1-traj", "mean_res1_traj", "std_res1_traj")
    if not printed_res1_step and not printed_res1_traj:
        _print_mean_std_metric(results, "RES1", "mean_res1", "std_res1")
    elif not printed_res1_traj:
        _print_mean_std_metric(results, "RES1-traj", "mean_res1", "std_res1")
    _print_mean_std_metric(results, "PF-SED", "mean_pf_sed", "std_pf_sed", skip_nan=True)
    pf_sed_state_dim_keys = [
        key
        for i in range(1, PF_CRPS_STATE_DIMS + 1)
        for key in (f'mean_pf_sed_state_dim{i}', f'std_pf_sed_state_dim{i}')
    ]
    pf_sed_pca_dim_keys = [
        key
        for i in range(1, PF_CRPS_PCA_DIMS + 1)
        for key in (f'mean_pf_sed_pca_dim{i}', f'std_pf_sed_pca_dim{i}')
    ]
    if _has_finite_metric_values(results, *pf_sed_state_dim_keys):
        state_parts = ", ".join(
            f"d{i}: {results[f'mean_pf_sed_state_dim{i}']:.3f} ± {results[f'std_pf_sed_state_dim{i}']:.3f}"
            for i in range(1, PF_CRPS_STATE_DIMS + 1)
        )
        print(f"PF-SED State Dims: {state_parts}")
    if _has_finite_metric_values(results, *pf_sed_pca_dim_keys):
        pca_parts = ", ".join(
            f"p{i}: {results[f'mean_pf_sed_pca_dim{i}']:.3f} ± {results[f'std_pf_sed_pca_dim{i}']:.3f}"
            for i in range(1, PF_CRPS_PCA_DIMS + 1)
        )
        print(f"PF-SED PCA Dims: {pca_parts}")
    if _has_finite_metric_values(
        results,
        *(
            'mean_pf_sed',
            'std_pf_sed',
            'mean_pf_sed_state_avg',
            'std_pf_sed_state_avg',
            'mean_pf_sed_pca_avg',
            'std_pf_sed_pca_avg',
        ),
    ):
        print(
            "PF-SED Averages: "
            f"state={results['mean_pf_sed_state_avg']:.3f} ± {results['std_pf_sed_state_avg']:.3f}, "
            f"pca={results['mean_pf_sed_pca_avg']:.3f} ± {results['std_pf_sed_pca_avg']:.3f}, "
            f"total={results['mean_pf_sed']:.3f} ± {results['std_pf_sed']:.3f}"
        )
    # Optional PF verification metrics
    _print_mean_std_metric(results, "PF-Cov-Diff", "mean_pf_cov_diff", "std_pf_cov_diff", skip_nan=True)
    _print_mean_std_metric(results, "PF-RCov-Diff", "mean_pf_rcov_diff", "std_pf_rcov_diff", skip_nan=True)
    _print_mean_std_metric(results, "PF-RMSE", "mean_pf_rmse", "std_pf_rmse", skip_nan=True)
    _print_mean_std_metric(results, "PF-RRMSE", "mean_pf_rrmse", "std_pf_rrmse", skip_nan=True)
    pf_ed_groups = results.get("pf_energy_distance_subsample_groups", None)
    pf_ed_group_means = results.get("mean_pf_energy_distance_by_group", None)
    pf_ed_group_stds = results.get("std_pf_energy_distance_by_group", None)
    pf_ed_group_ses = results.get("se_pf_energy_distance_by_group", None)
    pf_ed_group_counts = results.get("pf_energy_distance_valid_trajectories_by_group", None)
    if (
        isinstance(pf_ed_groups, (list, tuple))
        and isinstance(pf_ed_group_means, (list, tuple))
        and len(pf_ed_groups) == len(pf_ed_group_means)
    ):
        for group_pos, group_idx in enumerate(pf_ed_groups):
            group_mean = float(pf_ed_group_means[group_pos])
            group_std = float(pf_ed_group_stds[group_pos])
            group_se = float(pf_ed_group_ses[group_pos])
            group_count = int(pf_ed_group_counts[group_pos])
            print(
                f"PF-ED-1000[group={group_idx}]: mean={group_mean:.6g}, "
                f"trajectory-std={group_std:.6g}, trajectory-SE={group_se:.6g}, "
                f"n={group_count}"
            )
        if len(pf_ed_groups) > 1:
            print(
                f"PF-ED-1000[{len(pf_ed_groups)}-group aggregate]: "
                f"mean={float(results['mean_pf_energy_distance']):.6g}, "
                f"group-std={float(results['std_pf_energy_distance']):.6g}, "
                f"group-SE={float(results['se_pf_energy_distance']):.6g}"
            )
    else:
        # Backward-compatible display for records produced before group details
        # were stored.
        pf_ed_group = results.get("pf_energy_distance_subsample_group", 0)
        _print_mean_std_metric(
            results,
            f"PF-ED-1000[group={pf_ed_group}]",
            "mean_pf_energy_distance",
            "std_pf_energy_distance",
            skip_nan=True,
        )

    # Percentage of non-NaN trajectories
    if 'no_nan_percent' in results:
        print(f"No NAN Percentage: {results['no_nan_percent']:.2f}%")

    _print_mean_std_metric(results, "SNR_var", "mean_snr_var", "std_snr_var")

    if 'rank_freq_var' in results:
        rank_total = results.get('rank_total_samples', 0)
        rank_dims = results.get('rank_num_state_dims', None)
        rank_dims_str = f", dims={rank_dims}" if rank_dims is not None else ""
        print(f"Rank-Hist FreqVar: {results['rank_freq_var']:.4f}{rank_dims_str}, samples_per_dim={rank_total}")
    if 'rank_hist_probs' in results:
        probs = results['rank_hist_probs']
        if isinstance(probs, (list, tuple)) and len(probs) <= 32:
            probs_str = ", ".join(f"{float(p):.3f}" for p in probs)
            print(f"Rank-Hist probs: [{probs_str}]")

    # --- Timing outputs in milliseconds (ms) ---

    # Unweighted per-step assimilation time (originally in seconds)
    if 'assim_step_time_mean' in results and 'assim_step_time_std' in results:
        mean_ms = results['assim_step_time_mean'] * 1000.0
        std_ms  = results['assim_step_time_std'] * 1000.0
        print(f"Assim-step time (ms): {mean_ms:.3f} ± {std_ms:.3f}")

    # Trajectory-weighted per-step assimilation time
    if 'assim_step_time_mean_weighted' in results and 'assim_step_time_std_weighted' in results:
        mean_ms_w = results['assim_step_time_mean_weighted'] * 1000.0
        std_ms_w  = results['assim_step_time_std_weighted'] * 1000.0
        print(f"Assim-step time (ms, weighted): {mean_ms_w:.3f} ± {std_ms_w:.3f}")


def _build_runtime_localization_geometry(args, d_state: int, d_obs: int, dtype: torch.dtype):
    """
    Build localization geometry on-the-fly.

    This supports nonlinear observations where args.obs_coord_inds/args.Lvy/args.Lyy
    may be unavailable by falling back to evenly spaced observation coordinates.
    """
    if d_obs <= 0:
        raise ValueError(f"d_obs must be positive, but got {d_obs}.")

    device = args.device
    coords_state = torch.arange(d_state, device=device, dtype=dtype).unsqueeze(1)

    obs_coord_inds = getattr(args, "obs_coord_inds", None)
    obs_inds = getattr(args, "obs_inds", None)
    if obs_coord_inds is not None and len(obs_coord_inds) == d_obs:
        coords_obs = torch.as_tensor(obs_coord_inds, device=device, dtype=dtype).reshape(-1, 1)
    elif obs_inds is not None and len(obs_inds) == d_obs:
        coords_obs = torch.as_tensor(obs_inds, device=device, dtype=dtype).reshape(-1, 1)
    else:
        if d_obs == 1:
            coords_obs = torch.zeros((1, 1), device=device, dtype=dtype)
        else:
            coords_obs = torch.linspace(0.0, float(d_state - 1), steps=d_obs, device=device, dtype=dtype).unsqueeze(1)

    if args.dataset == "lorenz96":
        domain = torch.tensor([float(d_state)], device=device, dtype=dtype)
    else:
        domain = None

    lvy = pairwise_distances(coords_state, coords_obs, domain=domain).to(device=device, dtype=dtype)
    lyy = pairwise_distances(coords_obs, coords_obs, domain=domain).to(device=device, dtype=dtype)

    return coords_state, coords_obs, domain, lvy, lyy





def test_ClassicFilter(loader, args, infl=1, H_info=None, plot_figures=True, fig_name='example_fig', loc_radius=None, save_pdf=False):
    """
    Tests a classic data assimilation filter (e.g., EnKF, ESRF, LETKF) and
    optionally compares results against a particle filter baseline.

    NOTE (added): If any trajectory (a specific b in the batch dimension) ever
    produces NaNs at any step, that trajectory is marked inactive and skipped
    for all subsequent steps. We keep shape consistency by writing NaNs for its
    outputs so that downstream metrics (which already NaN-mask) ignore it.

    CHANGE: Includes spread metrics (RMV/SER) and rank-hist calibration stats.

    NEW (timing): Records wall-clock time for each assimilation step (per i),
    aggregates across all batches. Also records a trajectory-weighted variant
    that replicates each step duration by the number of active trajectories at
    that step. Returns mean/std for both.
    """
    import os
    import time  # <-- NEW: timing
    import torch
    from tqdm import tqdm

    # Keep figure-saving behavior aligned with test_model callers:
    # allow CLI flag --save_test_figures to enable plotting even if caller forgot.
    if getattr(args, "save_test_figures", False):
        plot_figures = True

    if plot_figures:
        def _legacy_default_fig_name() -> str:
            auto_fig_dir = os.path.join("save", f"benchmark_{args.dataset}_{args.sigma_y}_{args.v}")
            os.makedirs(auto_fig_dir, exist_ok=True)
            return os.path.join(auto_fig_dir, f"test_{args.N}_0")

        fig_name = _resolve_test_figure_prefix(
            args=args,
            fig_name=fig_name,
            default_fig_name='example_fig',
            legacy_default_builder=_legacy_default_fig_name,
        )

    m = args.N
    test_noise_gen = get_test_noise_generator(args)
    test_init_plan = _make_test_initialization_plan(args, args.device)
    print(f"Test initialization: {describe_test_initialization(args)}")

    # Select forward function
    forward_fun = _get_forward_fun(args)
    ienks_model_args = _build_ienks_model_args(args, forward_fun) if args.v.startswith('iEnKS') else None

    # Observation operator
    if H_info is None:
        H_fun, H = mystery_operator((args.ori_dim, args.obs_dim), args.device)
    else:
        H_fun, H = H_info

    if args.no_localization:
        print("Do not use localization")
        loc_radius = None

    # Optional PF cache
    cached_pf_data = None
    pf_energy_distance_groups: Tuple[int, ...] = ()
    pf_energy_distance_enabled = False
    if args.pf_verification:
        cached_pf_data = _load_cached_pf_avg_results(loader=loader, args=args)
        pf_energy_distance_groups = _resolve_pf_energy_distance_groups(cached_pf_data, args)
        pf_energy_distance_enabled = len(pf_energy_distance_groups) > 0
        if pf_energy_distance_enabled:
            print(
                "PF subsample energy-distance verification enabled "
                f"(saved group indices {list(pf_energy_distance_groups)}, 0=first)."
            )
    use_running_metrics = bool(getattr(args, "streaming_metrics", False))
    metric_dataset = str(getattr(args, "dataset", "") or "").lower()
    metric_geometry = "circle" if metric_dataset == "doubling1d" else "euclidean"

    # Aggregated results
    all_results = {
        'rmse': torch.empty(0, device=args.device),
        'rrmse': torch.empty(0, device=args.device),
        'rrmse_step': None,
        'es1': torch.empty(0, device=args.device),
        'vs': torch.empty(0, device=args.device),
        'res1': torch.empty(0, device=args.device),
        'res1_step': None,
        'pf_sed': torch.empty(0, device=args.device),
        'pf_sed_state_mean': torch.empty(0, device=args.device),
        'pf_sed_pca_mean': torch.empty(0, device=args.device),
        'pf_sed_state_dims': torch.empty((0, PF_CRPS_STATE_DIMS), device=args.device),
        'pf_sed_pca_dims': torch.empty((0, PF_CRPS_PCA_DIMS), device=args.device),
        'snr_var': torch.empty(0, device=args.device),
        'cov_diff': torch.empty(0, device=args.device),
        'rcov_diff': torch.empty(0, device=args.device),
        'pf_rmse': torch.empty(0, device=args.device),
        'pf_rrmse': torch.empty(0, device=args.device),
        'pf_energy_distance': torch.empty(
            (0, len(pf_energy_distance_groups)), device=args.device
        ),
    }

    # NEW: timing collectors
    assim_step_times = []              # per-step durations across all batches
    assim_step_times_weighted = []     # per-trajectory-weighted durations
    plot_mode, requested_global_indices = _normalize_global_plot_indices(args)
    unresolved_global_indices = set(requested_global_indices)
    batch_start_index = 0
    pf_style_projection_enabled = bool(
        args.pf_verification
        and str(getattr(args, "dataset", "")).lower() not in {"doubling1d", "complex2d"}
        and int(getattr(args, "ori_dim", 0)) >= 3
    )
    plot_prior_enabled = bool(
        plot_figures and (
            args.dataset in {"lorenz63", "doubling1d", "complex2d"} or pf_style_projection_enabled
        )
    )
    rank_state_dim = int(args.ori_dim)
    rank_seed_default = _safe_int_seed(getattr(args, "seed", None), default=0)
    rank_projection_seed = _safe_int_seed(
        getattr(args, "rank_projection_seed", None),
        default=rank_seed_default,
    )
    rank_tie_break = str(getattr(args, "rank_tie_break", "random")).lower()
    rank_counts_total = torch.zeros((rank_state_dim, int(args.N) + 1), dtype=torch.int64)
    rank_sample_counts_total_by_dim = torch.zeros(rank_state_dim, dtype=torch.int64)
    rank_counts_by_traj_dim_batches: List[torch.Tensor] = []
    rank_sample_counts_by_traj_dim_batches: List[torch.Tensor] = []

    with torch.no_grad():
        for batch_ind, batch_v in enumerate(loader):
            batch_v = batch_v.to(device=args.device)  # [T, B, d]

            # ---- NEW: active mask per-trajectory (B,) ----
            B = batch_v.shape[1]
            rank_counts_batch_by_traj_dim = torch.zeros(
                (B, rank_state_dim, int(args.N) + 1),
                dtype=torch.int64,
            )
            rank_sample_counts_batch_by_traj_dim = torch.zeros(
                (B, rank_state_dim),
                dtype=torch.int64,
            )
            active_mask = torch.ones(B, dtype=torch.bool, device=args.device)

            # Initialize ensemble analysis at t0: [B, N, d]
            ens_v_a = _sample_test_initial_ensemble(
                v0=batch_v[0],
                ensemble_size=m,
                args=args,
                initialization_plan=test_init_plan,
                trajectory_start_index=batch_start_index,
            )

            # Detect non-finite values at initialization and deactivate only
            # those trajectories.
            init_nonfinite = (~torch.isfinite(ens_v_a)).any(dim=(1, 2))
            if init_nonfinite.any():
                active_mask = active_mask & (~init_nonfinite)
                # Fill NaNs for the deactivated ones to keep shapes consistent
                ens_v_a[~active_mask] = torch.nan

            need_trajectory_cache = (not use_running_metrics) or plot_figures
            running_metric_store = _init_running_test_batch_metrics() if use_running_metrics else None
            pf_metric_cache = None
            if args.pf_verification and use_running_metrics:
                pf_metric_cache = _prepare_pf_running_metric_cache(
                    pf_entry=cached_pf_data[batch_ind],
                    device=args.device,
                    ens_dtype=ens_v_a.dtype,
                    max_pca_dims=PF_CRPS_PCA_DIMS,
                )

            ens_list = [ens_v_a] if need_trajectory_cache else None
            if plot_prior_enabled:
                ens_f_list = [torch.full_like(ens_v_a, float('nan'))]  # no prior at t=0
            cov_diff_list, rcov_diff_list, pf_rmse_list = [], [], []
            pf_energy_distance_list = []

            # Precompute noisy observations y_t for all t (shape aligned to H_fun outputs)
            obs_y_list = []
            clean_h_list = []
            for i in range(len(batch_v)):
                clean_h_step = H_fun(batch_v[i].unsqueeze(1))
                obs_noise_step = _sample_true_obs_noise_like(clean_h_step, test_noise_gen)
                obs_y_step = clean_h_step + args.sigma_y * obs_noise_step
                obs_y_list.append(obs_y_step)
                clean_h_list.append(clean_h_step.squeeze(1))

            d_state_batch = int(batch_v.shape[-1])
            d_obs_batch = int(obs_y_list[0].shape[-1]) if len(obs_y_list) > 0 else int(args.obs_dim)
            (
                coords_state_runtime,
                coords_obs_runtime,
                loc_domain_runtime,
                loc_lvy_runtime,
                loc_lyy_runtime,
            ) = _build_runtime_localization_geometry(
                args=args,
                d_state=d_state_batch,
                d_obs=d_obs_batch,
                dtype=batch_v.dtype,
            )

            # Stochastic-map sparsity depends only on the static observation
            # geometry, order, and cutoff. Build it once per loader batch,
            # outside the assimilation-time loop.
            stochastic_map_radius_runtime = None
            stochastic_map_geometry_runtime = None
            stochastic_map_order_runtime = None
            stochastic_map_regularization_runtime = None
            stochastic_map_width_scale_runtime = None
            stochastic_map_newton_iterations_runtime = None
            stochastic_map_structure_plan_runtime = None
            loc_lxx_runtime = None
            if args.v == 'StochasticMap':
                if not bool(getattr(args, 'obs_has_direct_locs', False)):
                    raise ValueError(
                        "StochasticMap requires coordinate-wise direct observations "
                        "(identity or a scalar post-function applied independently at obs_inds)."
                    )
                stochastic_map_radius_runtime = (
                    None
                    if args.dataset != 'lorenz96' or loc_radius is None
                    else float(loc_radius)
                )
                stochastic_map_geometry_runtime = (
                    'circle' if args.dataset == 'doubling1d' else 'euclidean'
                )
                stochastic_map_order_runtime = int(
                    getattr(args, 'stochastic_map_order', 2)
                )
                stochastic_map_regularization_runtime = float(
                    getattr(args, 'stochastic_map_regularization', 0.0)
                )
                stochastic_map_width_scale_runtime = float(
                    getattr(args, 'stochastic_map_width_scale', 2.0)
                )
                stochastic_map_newton_iterations_runtime = int(
                    getattr(args, 'stochastic_map_newton_iterations', 30)
                )
                loc_lxx_runtime = pairwise_distances(
                    coords_state_runtime,
                    coords_state_runtime,
                    domain=loc_domain_runtime,
                ).to(device=args.device, dtype=batch_v.dtype)
                stochastic_map_structure_plan_runtime = (
                    build_stochastic_map_structure_plan(
                        state_observation_distances=loc_lvy_runtime,
                        state_state_distances=loc_lxx_runtime,
                        map_order=stochastic_map_order_runtime,
                        localization_radius=stochastic_map_radius_runtime,
                    )
                )

            h_tensor = torch.stack(clean_h_list, dim=0)
            snr_var_batch = _compute_traj_snr_var_from_hvalues(h_tensor, args.sigma_y)
            all_results['snr_var'] = torch.cat((all_results['snr_var'], snr_var_batch))

            if use_running_metrics:
                _record_running_test_batch_step(
                    metric_store=running_metric_store,
                    ens_step=ens_v_a,
                    true_step=batch_v[0],
                    vs_p=getattr(args, "vs_p", 1.0),
                    geometry=metric_geometry,
                    dataset=metric_dataset,
                )
                rank_stats_step0 = compute_ensemble_rank_histogram(
                    ens_states=ens_v_a.unsqueeze(0),
                    true_states=batch_v[0].unsqueeze(0),
                    tie_break=rank_tie_break,
                    seed=rank_projection_seed + batch_ind * max(1, len(batch_v)),
                    return_rank_events=True,
                )
                rank_counts_total += rank_stats_step0["counts_by_dim"].to(dtype=torch.int64)
                rank_sample_counts_total_by_dim += rank_stats_step0["sample_counts_by_dim"].to(dtype=torch.int64)
                _accumulate_rank_histogram_events_(
                    rank_counts_batch_by_traj_dim,
                    rank_sample_counts_batch_by_traj_dim,
                    rank_stats_step0,
                )

            # Time loop
            for i in tqdm(
                range(len(batch_v) - 1),
                desc="Processing",
                unit="item",
                disable=bool(getattr(args, "disable_tqdm", False)),
            ):
                # Early exit if no active trajectories remain
                if not active_mask.any():
                    if need_trajectory_cache:
                        ens_list.append(torch.full_like(ens_v_a, float('nan')))
                    if plot_prior_enabled:
                        ens_f_list.append(torch.full_like(ens_v_a, float('nan')))
                    if use_running_metrics:
                        nan_ens_step = torch.full_like(ens_v_a, float('nan'))
                        pf_sed_step = None
                        if args.pf_verification:
                            pf_sed_step = _compute_dynamic_quantile_sed_from_pf_post_step(
                                ens_step=nan_ens_step,
                                pf_metric_cache=pf_metric_cache if pf_metric_cache is not None else {},
                                step_idx=i,
                                max_state_dims=PF_CRPS_STATE_DIMS,
                                max_pca_dims=PF_CRPS_PCA_DIMS,
                                return_details=True, dataset=getattr(args, "dataset", None),
                            )
                        _record_running_test_batch_step(
                            metric_store=running_metric_store,
                            ens_step=nan_ens_step,
                            true_step=batch_v[i + 1],
                            pf_sed_breakdown=pf_sed_step,
                            vs_p=getattr(args, "vs_p", 1.0),
                            geometry=metric_geometry,
                            dataset=metric_dataset,
                        )
                    # Record a zero-duration placeholder for clarity? No: skip to avoid bias
                    continue

                # ---- NEW: start timing the entire assimilation step (forecast + analysis + book-keeping) ----
                t0 = time.perf_counter()

                obs_y = obs_y_list[i + 1]  # [B, 1, d_obs]

                # Forecast step
                if args.v.startswith('iEnKS'):
                    ens_v_f = ens_v_a  # smoothing will handle propagation
                else:
                    ens_v_f = _forecast_ensemble(args, ens_v_a, i, forward_fun)

                # Detect any non-finite forecast.  In particular, one infinity
                # must not invalidate the next batched analysis call.
                nonfinite_now = (~torch.isfinite(ens_v_f)).any(dim=(1, 2))
                if nonfinite_now.any():
                    active_mask = active_mask & (~nonfinite_now)
                    ens_v_f[~active_mask] = torch.nan
                if plot_prior_enabled:
                    ens_f_list.append(ens_v_f)

                # Common args
                common_enkf_args = {
                    "observation_y": None,  # will be filled with subset
                    "observation_operator_ens": H_fun,
                    "sigma_y": args.sigma_y,
                    "sigma_v": args.sigma_v,
                    "inflation_factor": infl
                }

                # ---- operate only on active indices for the analysis step ----
                idx_active = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
                ens_v_a_next = torch.full_like(ens_v_f, float('nan'))  # default NaN for inactive

                if idx_active.numel() > 0:
                    ens_v_f_active = ens_v_f.index_select(0, idx_active)
                    obs_y_active = obs_y.squeeze(1).index_select(0, idx_active)
                    common_enkf_args["observation_y"] = obs_y_active

                    if args.v == 'EnKF':
                        use_loc = loc_radius is not None
                        loc_vy = dist2coeff(loc_lvy_runtime, radius=loc_radius).unsqueeze(0) if use_loc else None
                        loc_yy = dist2coeff(loc_lyy_runtime, radius=loc_radius).unsqueeze(0) if use_loc else None
                        ens_v_a_active, _ = ensemble_kalman_filter_analysis(
                            ens_v_f_active, **common_enkf_args, method='EnKF-PertObs',
                            localization_matrix_Lxy=loc_vy, localization_matrix_Lyy=loc_yy)

                    elif args.v == 'ESRF':
                        ens_v_a_active, _ = ensemble_kalman_filter_analysis(
                            ens_v_f_active, **common_enkf_args, method='ESRF')

                    elif args.v == 'LETKF':
                        letkf_radius = float(loc_radius) if loc_radius is not None else float("inf")
                        ens_v_a_active, _ = ensemble_kalman_filter_analysis(
                            ens_v_f_active, **common_enkf_args, method='LETKF',
                            localization_radius=letkf_radius, coords_state=coords_state_runtime,
                            coords_obs=coords_obs_runtime, localization_domain=loc_domain_runtime)

                    elif args.v == 'StochasticMap':
                        ens_v_a_active, _ = stochastic_map_filter_analysis(
                            forecast_ensemble=ens_v_f_active,
                            observation_y=obs_y_active,
                            observation_operator_ens=H_fun,
                            sigma_y=args.sigma_y,
                            map_order=stochastic_map_order_runtime,
                            inflation_factor=float(infl),
                            localization_radius=stochastic_map_radius_runtime,
                            state_observation_distances=loc_lvy_runtime,
                            state_state_distances=loc_lxx_runtime,
                            observation_state_indices=torch.as_tensor(
                                args.obs_coord_inds,
                                device=ens_v_f_active.device,
                                dtype=torch.long,
                            ),
                            structure_plan=stochastic_map_structure_plan_runtime,
                            geometry=stochastic_map_geometry_runtime,
                            width_scale=stochastic_map_width_scale_runtime,
                            regularization=stochastic_map_regularization_runtime,
                            newton_iterations=stochastic_map_newton_iterations_runtime,
                        )


                    elif args.v.startswith('iEnKS'):
                        ienks_radius = None if loc_radius is None else float(loc_radius)
                        E_smoothed_at_start, _ = ensemble_kalman_filter_analysis(
                            ens_v_f_active,
                            **common_enkf_args,
                            method=args.v,
                            localization_radius=ienks_radius,
                            coords_state=coords_state_runtime,
                            coords_obs=coords_obs_runtime,
                            localization_domain=loc_domain_runtime,
                            ienks_lag=1,
                            ienks_niter=10,
                            ienks_wtol=1e-5,
                            model_args=ienks_model_args
                        )

                        # Forecast from smoothed start to analysis time
                        ens_v_a_active = _forecast_ensemble(args, E_smoothed_at_start, i, forward_fun)

                    else:
                        raise NotImplementedError(f"The filter {args.v} is not implemented")

                    # Clipping would alter the stochastic-map transport and
                    # would silently hide a numerically unstable stochastic map.
                    if args.v != 'StochasticMap':
                        ens_v_a_active = torch.clamp(ens_v_a_active, min=-args.clamp, max=args.clamp)

                    nonfinite_analysis = (~torch.isfinite(ens_v_a_active)).any(dim=(1, 2))
                    if nonfinite_analysis.any():
                        failed_indices = idx_active[nonfinite_analysis]
                        active_mask[failed_indices] = False
                        ens_v_a_active[nonfinite_analysis] = torch.nan

                    # Scatter back active results into full tensor; inactive stay NaN
                    ens_v_a_next.index_copy_(0, idx_active, ens_v_a_active)

                # Move to next analysis state (NaN for inactive, valid values for active)
                ens_v_a = ens_v_a_next
                if args.dataset == "doubling1d":
                    # Match learned-model evaluation before caching or scoring.
                    ens_v_a = torch.remainder(ens_v_a, 1.0)

                # Append for metrics (inactive remain NaN)
                if need_trajectory_cache:
                    ens_list.append(ens_v_a)

                # PF verification (compute only on currently active trajectories)
                if args.pf_verification and idx_active.numel() > 0:
                    pf_entry = cached_pf_data[batch_ind]
                    pf_post_means = _get_pf_cached_post_means(pf_entry)
                    pf_post_covs = _get_pf_cached_post_covs(pf_entry)
                    if pf_post_means is None or pf_post_covs is None:
                        raise KeyError(
                            "PF cache entry must contain either (post_means, post_covs) or legacy (means, covs)."
                        )
                    pf_mean_a_full = pf_post_means[i]         # [B, d]
                    pf_cov_ens_a_full = pf_post_covs[i]      # [B, d, d]

                    # Subset PF data to active ones
                    pf_mean_a = pf_mean_a_full.index_select(0, idx_active)
                    pf_cov_ens_a = pf_cov_ens_a_full.index_select(0, idx_active)

                    our_method_mean_a = torch.mean(ens_v_a.index_select(0, idx_active), dim=1)  # [B_active, d]
                    pf_rmse = torch.sqrt(torch.mean((our_method_mean_a - pf_mean_a) ** 2, dim=-1))  # [B_active]
                    pf_rmse_full = torch.full((B,), float('nan'), device=args.device)
                    pf_rmse_full.index_copy_(0, idx_active, pf_rmse)
                    pf_rmse_list.append(pf_rmse_full)

                    cov_ens_a = get_ens_cov(ens_v_a.index_select(0, idx_active))  # [B_active, d, d]
                    cov_diff_active = torch.norm(cov_ens_a - pf_cov_ens_a, p='fro', dim=(-2, -1))
                    rcov_diff_active = cov_diff_active / torch.norm(pf_cov_ens_a, p='fro', dim=(-2, -1))
                    cov_diff_full = torch.full((B,), float('nan'), device=args.device)
                    rcov_diff_full = torch.full((B,), float('nan'), device=args.device)
                    cov_diff_full.index_copy_(0, idx_active, cov_diff_active)
                    rcov_diff_full.index_copy_(0, idx_active, rcov_diff_active)
                    cov_diff_list.append(cov_diff_full)
                    rcov_diff_list.append(rcov_diff_full)

                if use_running_metrics:
                    pf_sed_step = None
                    if args.pf_verification:
                        pf_sed_step = _compute_dynamic_quantile_sed_from_pf_post_step(
                            ens_step=ens_v_a,
                            pf_metric_cache=pf_metric_cache if pf_metric_cache is not None else {},
                            step_idx=i,
                            max_state_dims=PF_CRPS_STATE_DIMS,
                            max_pca_dims=PF_CRPS_PCA_DIMS,
                            return_details=True, dataset=getattr(args, "dataset", None),
                        )
                    _record_running_test_batch_step(
                        metric_store=running_metric_store,
                        ens_step=ens_v_a,
                        true_step=batch_v[i + 1],
                        pf_sed_breakdown=pf_sed_step,
                        vs_p=getattr(args, "vs_p", 1.0),
                        geometry=metric_geometry,
                        dataset=metric_dataset,
                    )
                    rank_stats_step = compute_ensemble_rank_histogram(
                        ens_states=ens_v_a.unsqueeze(0),
                        true_states=batch_v[i + 1].unsqueeze(0),
                        tie_break=rank_tie_break,
                        seed=rank_projection_seed + batch_ind * max(1, len(batch_v)) + (i + 1),
                        return_rank_events=True,
                    )
                    rank_counts_total += rank_stats_step["counts_by_dim"].to(dtype=torch.int64)
                    rank_sample_counts_total_by_dim += rank_stats_step["sample_counts_by_dim"].to(dtype=torch.int64)
                    _accumulate_rank_histogram_events_(
                        rank_counts_batch_by_traj_dim,
                        rank_sample_counts_batch_by_traj_dim,
                        rank_stats_step,
                    )

                # ---- NEW: stop timing and record ----
                t1 = time.perf_counter()
                duration = t1 - t0  # seconds
                assim_step_times.append(duration)
                # Weight by #active trajectories at this step
                num_active = int(idx_active.numel()) if 'idx_active' in locals() else 0
                if num_active > 0:
                    assim_step_times_weighted.extend([duration] * num_active)
                # If no active, we skip weighting to avoid bias

                # Keep the optional O(S^2) reference metric outside the
                # assimilation timing reported above.
                if args.pf_verification and idx_active.numel() > 0:
                    pf_energy_distance_step = _compute_pf_subsample_energy_distance_groups_step(
                        ens_step=ens_v_a,
                        pf_entry=cached_pf_data[batch_ind],
                        step_idx=i,
                        group_indices=pf_energy_distance_groups,
                        dataset=getattr(args, "dataset", None),
                    )
                    if pf_energy_distance_step is not None:
                        pf_energy_distance_list.append(pf_energy_distance_step)

            # Stack ensembles over time: [T, B, N, d]
            ens_tensor = torch.stack(ens_list) if need_trajectory_cache else None
            ens_prior_tensor = torch.stack(ens_f_list) if plot_prior_enabled else None

            if use_running_metrics:
                running_batch_metrics = _finalize_running_test_batch_metrics(
                    metric_store=running_metric_store,
                    batch_size=B,
                    device=args.device,
                )
                rmse_steps = running_batch_metrics["rmse_steps"]
                rms_steps = running_batch_metrics["rms_steps"]
                rrmse_step_vals = running_batch_metrics["rrmse_step_vals"]
                rrmse_val = running_batch_metrics["rrmse_val"]
                es1_steps = running_batch_metrics["es1_steps"]
                es1_val = running_batch_metrics["es1_val"]
                vs_val = running_batch_metrics["vs_val"]
                truth_norm_steps = running_batch_metrics["truth_norm_steps"]
                res1_step_vals = running_batch_metrics["res1_step_vals"]
                res1_val = running_batch_metrics["res1_val"]
                pf_sed_breakdown = running_batch_metrics["pf_sed_breakdown"]
                rmse_val = running_batch_metrics["rmse_val"]
                rms_val = running_batch_metrics["rms_val"]
            else:
                metric_ens_tensor, metric_batch_v = _prepare_test_metric_geometry(
                    ens_states=ens_tensor,
                    true_states=batch_v,
                    geometry=metric_geometry,
                    dataset=metric_dataset,
                )
                rmse_steps = torch.sqrt(
                    torch.mean((metric_ens_tensor.mean(dim=2) - metric_batch_v) ** 2, dim=2)
                )
                rms_steps = torch.sqrt(torch.mean(metric_batch_v ** 2, dim=2))
                rrmse_step_vals, rrmse_val = _compute_relative_metric_variants(
                    step_metric=rmse_steps,
                    step_reference=rms_steps,
                )

                es1_steps = compute_es(
                    ens_states=ens_tensor if metric_dataset == "doubling1d" else metric_ens_tensor,
                    true_states=batch_v if metric_dataset == "doubling1d" else metric_batch_v,
                    norm_p=1,
                    geometry=metric_geometry,
                )
                es1_val = torch.mean(es1_steps, dim=0)
                vs_val = torch.mean(
                    compute_variogram_score(
                        ens_states=metric_ens_tensor,
                        true_states=metric_batch_v,
                        p=getattr(args, "vs_p", 1.0),
                    ),
                    dim=0,
                )
                truth_norm_steps = torch.norm(metric_batch_v, p=2, dim=2)
                res1_step_vals, res1_val = _compute_relative_metric_variants(
                    step_metric=es1_steps,
                    step_reference=truth_norm_steps,
                )
                if args.pf_verification:
                    pf_sed_breakdown = _compute_dynamic_quantile_sed_from_pf_post(
                        ens_tensor=ens_tensor,
                        pf_entry=cached_pf_data[batch_ind],
                        max_state_dims=PF_CRPS_STATE_DIMS,
                        max_pca_dims=PF_CRPS_PCA_DIMS,
                        return_details=True, dataset=getattr(args, "dataset", None),
                    )
                else:
                    pf_sed_breakdown = _empty_pf_sed_breakdown(
                        batch_size=B,
                        device=args.device,
                        max_state_dims=PF_CRPS_STATE_DIMS,
                        max_pca_dims=PF_CRPS_PCA_DIMS,
                    )
                rmse_val = torch.mean(rmse_steps, dim=0)
                rms_val = torch.mean(rms_steps, dim=0)

                rank_stats_batch = compute_ensemble_rank_histogram(
                    ens_states=ens_tensor,
                    true_states=batch_v,
                    tie_break=rank_tie_break,
                    seed=rank_projection_seed + batch_ind,
                    return_rank_events=True,
                )
                rank_counts_total += rank_stats_batch["counts_by_dim"].to(dtype=torch.int64)
                rank_sample_counts_total_by_dim += rank_stats_batch["sample_counts_by_dim"].to(dtype=torch.int64)
                _accumulate_rank_histogram_events_(
                    rank_counts_batch_by_traj_dim,
                    rank_sample_counts_batch_by_traj_dim,
                    rank_stats_batch,
                )

            rank_counts_by_traj_dim_batches.append(rank_counts_batch_by_traj_dim)
            rank_sample_counts_by_traj_dim_batches.append(rank_sample_counts_batch_by_traj_dim)

            all_results['rmse'] = torch.cat((all_results['rmse'], rmse_val))
            all_results['rrmse'] = torch.cat((all_results['rrmse'], rrmse_val))
            all_results['rrmse_step'] = _append_metric_step_matrix(all_results['rrmse_step'], rrmse_step_vals)
            all_results['es1'] = torch.cat((all_results['es1'], es1_val))
            all_results['vs'] = torch.cat((all_results['vs'], vs_val))
            all_results['res1'] = torch.cat((all_results['res1'], res1_val))
            all_results['res1_step'] = _append_metric_step_matrix(all_results['res1_step'], res1_step_vals)
            _append_pf_sed_breakdown(all_results, pf_sed_breakdown)
            if args.pf_verification and len(pf_rmse_list) > 0:
                all_results['cov_diff'] = torch.cat((all_results['cov_diff'], torch.stack(cov_diff_list).mean(0)))
                all_results['rcov_diff'] = torch.cat((all_results['rcov_diff'], torch.stack(rcov_diff_list).mean(0)))
                all_results['pf_rmse'] = torch.cat((all_results['pf_rmse'], torch.stack(pf_rmse_list).mean(0)))
                all_results['pf_rrmse'] = torch.cat((all_results['pf_rrmse'], torch.stack(pf_rmse_list).nanmean(0) / rms_val))
            if pf_energy_distance_enabled:
                if len(pf_energy_distance_list) > 0:
                    pf_energy_distance_batch = torch.stack(pf_energy_distance_list).nanmean(0)
                else:
                    pf_energy_distance_batch = torch.full(
                        (B, len(pf_energy_distance_groups)),
                        float("nan"),
                        device=args.device,
                        dtype=torch.float32,
                    )
                all_results['pf_energy_distance'] = torch.cat(
                    (
                        all_results['pf_energy_distance'],
                        pf_energy_distance_batch,
                    )
                )

            # Build observation tensor for plotting (unchanged)
            observations = _build_observation_plot_tensor(args, batch_v, obs_y_list)
            if plot_figures and plot_mode == "global":
                local_plot_indices = _resolve_global_plot_indices_for_batch(
                    global_indices=requested_global_indices,
                    batch_start_index=batch_start_index,
                    batch_size=B,
                )
                for lidx in local_plot_indices:
                    unresolved_global_indices.discard(batch_start_index + lidx)

                if len(local_plot_indices) > 0:
                    if pf_style_projection_enabled:
                        _plot_pf_style_projections_from_cache(
                            args=args,
                            ens_post_tensor=ens_tensor,
                            ens_prior_tensor=ens_prior_tensor,
                            true_tensor=batch_v,
                            pf_entry=cached_pf_data[batch_ind],
                            fig_name=fig_name + "_classic",
                            plot_batch_indices=local_plot_indices,
                            batch_start_index=batch_start_index,
                            global_index_naming=True,
                        )
                    else:
                        ens_plot = ens_tensor
                        true_plot = batch_v
                        compare_plot = batch_v
                        obs_plot = observations

                        if args.pf_verification:
                            pf_post_means = _get_pf_cached_post_means(cached_pf_data[batch_ind])
                            if pf_post_means is None:
                                raise KeyError("PF cache entry missing post means.")
                            true_plot = true_plot[1:]
                            compare_plot = pf_post_means
                            ens_plot = ens_plot[1:]
                            obs_plot = obs_plot[1:]
                            step_offset = 1
                        else:
                            step_offset = 0

                        _plot_test_visualizations(
                            args=args,
                            ens_tensor=ens_plot,
                            true_tensor=true_plot,
                            comparison_tensor=compare_plot,
                            observations=obs_plot,
                            fig_name=fig_name + "_classic",
                            save_pdf=save_pdf,
                            step_offset=step_offset,
                            plot_batch_indices=local_plot_indices,
                            batch_start_index=batch_start_index,
                            global_index_naming=True,
                            ens_color='tab:red',
                            ring_plot_history=False,
                        )
                        if plot_prior_enabled and ens_prior_tensor is not None and ens_prior_tensor.shape[0] > 1:
                            _plot_test_visualizations(
                                args=args,
                                ens_tensor=ens_prior_tensor[1:],
                                true_tensor=batch_v[1:],
                                comparison_tensor=batch_v[1:],
                                observations=observations[1:],
                                fig_name=fig_name + "_classic_prior",
                                save_pdf=save_pdf,
                                step_offset=1,
                                plot_batch_indices=local_plot_indices,
                                batch_start_index=batch_start_index,
                                global_index_naming=True,
                                ens_color='tab:blue',
                                ring_plot_history=False,
                            )
            batch_start_index += B

    if plot_figures and plot_mode == "adaptive":
        if pf_style_projection_enabled:
            nan_per_step = torch.isnan(ens_tensor).any(dim=(2, 3))
            nan_counts = nan_per_step.sum(dim=0)
            adaptive_indices = _resolve_plot_batch_indices(
                args=args,
                batch_size=ens_tensor.shape[1],
                nan_counts=nan_counts,
            )
            _plot_pf_style_projections_from_cache(
                args=args,
                ens_post_tensor=ens_tensor,
                ens_prior_tensor=ens_prior_tensor,
                true_tensor=batch_v,
                pf_entry=cached_pf_data[-1],
                fig_name=fig_name + "_classic",
                plot_batch_indices=adaptive_indices,
                batch_start_index=0,
                global_index_naming=False,
            )
        else:
            ens_plot = ens_tensor
            true_plot = batch_v
            compare_plot = batch_v
            obs_plot = observations

            if args.pf_verification:
                pf_post_means = _get_pf_cached_post_means(cached_pf_data[-1])
                if pf_post_means is None:
                    raise KeyError("PF cache entry missing post means.")
                true_plot = true_plot[1:]
                compare_plot = pf_post_means
                ens_plot = ens_plot[1:]
                obs_plot = obs_plot[1:]
                step_offset = 1
            else:
                step_offset = 0

            _plot_test_visualizations(
                args=args,
                ens_tensor=ens_plot,
                true_tensor=true_plot,
                comparison_tensor=compare_plot,
                observations=obs_plot,
                fig_name=fig_name + "_classic",
                save_pdf=save_pdf,
                step_offset=step_offset,
                ens_color='tab:red',
                ring_plot_history=False,
            )
            if plot_prior_enabled and ens_prior_tensor is not None and ens_prior_tensor.shape[0] > 1:
                _plot_test_visualizations(
                    args=args,
                    ens_tensor=ens_prior_tensor[1:],
                    true_tensor=batch_v[1:],
                    comparison_tensor=batch_v[1:],
                    observations=observations[1:],
                    fig_name=fig_name + "_classic_prior",
                    save_pdf=save_pdf,
                    step_offset=1,
                    ens_color='tab:blue',
                    ring_plot_history=False,
                )
    elif plot_figures and len(unresolved_global_indices) > 0:
        unresolved_sorted = sorted(list(unresolved_global_indices))
        print(
            f"Warning: some global test_plot_index values were not found in loader batches: "
            f"{unresolved_sorted[:10]}{'...' if len(unresolved_sorted) > 10 else ''}"
        )

    final_metrics = {}
    if args.pf_verification:
        reference_versions = {entry.get("pf_weight_version") for entry in cached_pf_data}
        final_metrics["pf_reference"] = {
            "weight_version": next(iter(reference_versions)) if len(reference_versions) == 1 else "mixed",
            "archived_reference": None in reference_versions,
            "verification_seed": getattr(args, "pf_verification_seed", 42),
        }
    if all_results['rrmse'].numel() == 0:
        metrics_keys = ['mean_rmse', 'std_rmse', 'mean_rrmse', 'std_rrmse',
                        'mean_rrmse_step', 'std_rrmse_step', 'mean_rrmse_traj', 'std_rrmse_traj',
                        'mean_es1', 'std_es1', 'mean_res1', 'std_res1',
                        'mean_res1_step', 'std_res1_step', 'mean_res1_traj', 'std_res1_traj',
                        'mean_pf_sed', 'std_pf_sed',
                        'mean_pf_cov_diff', 'std_pf_cov_diff', 'mean_pf_rcov_diff', 'std_pf_rcov_diff',
                        'mean_pf_rmse', 'std_pf_rmse', 'mean_pf_rrmse', 'std_pf_rrmse']
        final_metrics = {key: float('nan') for key in metrics_keys}
        final_metrics['no_nan_percent'] = 0.0
    else:
        nan_mask = torch.isnan(all_results['rrmse'])
        valid_B_mask = ~nan_mask

        if not valid_B_mask.any():
            metrics_keys = ['mean_rmse', 'std_rmse', 'mean_rrmse', 'std_rrmse',
                            'mean_rrmse_step', 'std_rrmse_step', 'mean_rrmse_traj', 'std_rrmse_traj',
                            'mean_es1', 'std_es1', 'mean_res1', 'std_res1',
                            'mean_res1_step', 'std_res1_step', 'mean_res1_traj', 'std_res1_traj',
                            'mean_pf_sed', 'std_pf_sed',
                            'mean_pf_cov_diff', 'std_pf_cov_diff', 'mean_pf_rcov_diff', 'std_pf_rcov_diff',
                            'mean_pf_rmse', 'std_pf_rmse', 'mean_pf_rrmse', 'std_pf_rrmse']
            final_metrics = {key: float('nan') for key in metrics_keys}
            final_metrics['no_nan_percent'] = 0.0
        else:
            final_metrics['mean_rmse'], final_metrics['std_rmse'] = get_mean_std(all_results['rmse'][valid_B_mask])
            final_metrics['mean_es1'], final_metrics['std_es1'] = get_mean_std(all_results['es1'][valid_B_mask])
            final_metrics['no_nan_percent'] = torch.sum(valid_B_mask).float() / all_results['rrmse'].numel() * 100.0
            if args.pf_verification:
                final_metrics['mean_pf_cov_diff'], final_metrics['std_pf_cov_diff'] = get_mean_std(all_results['cov_diff'][valid_B_mask])
                final_metrics['mean_pf_rcov_diff'], final_metrics['std_pf_rcov_diff'] = get_mean_std(all_results['rcov_diff'][valid_B_mask])
                final_metrics['mean_pf_rmse'], final_metrics['std_pf_rmse'] = get_mean_std(all_results['pf_rmse'][valid_B_mask])
                final_metrics['mean_pf_rrmse'], final_metrics['std_pf_rrmse'] = get_mean_std(all_results['pf_rrmse'][valid_B_mask])

    # Keep PF-SED masking consistent with RMSE masking:
    # if valid_B_mask exists (even if all False), pass it through so summaries become NaN.
    valid_mask_for_pf = valid_B_mask if ('valid_B_mask' in locals()) else None
    final_metrics['mean_vs'], final_metrics['std_vs'] = _get_masked_traj_metric_mean_std(
        all_results['vs'], valid_mask_for_pf
    )
    _add_relative_metric_summary_metrics(final_metrics, all_results, valid_mask_for_pf, metric_key='rrmse')
    _add_relative_metric_summary_metrics(final_metrics, all_results, valid_mask_for_pf, metric_key='res1')
    _add_pf_sed_summary_metrics(final_metrics, all_results, valid_mask_for_pf)
    _add_pf_energy_distance_summary_metrics(
        final_metrics,
        all_results,
        valid_mask_for_pf,
        enabled=pf_energy_distance_enabled,
        group_indices=pf_energy_distance_groups,
    )

    snr_values = all_results['snr_var']
    finite_snr_mask = torch.isfinite(snr_values)
    if finite_snr_mask.any():
        final_metrics['mean_snr_var'], final_metrics['std_snr_var'] = get_mean_std(snr_values[finite_snr_mask])
    else:
        final_metrics['mean_snr_var'] = float('nan')
        final_metrics['std_snr_var'] = float('nan')

    if torch.any(rank_sample_counts_total_by_dim > 0):
        rank_stats_total = summarize_rank_histogram_counts_by_dim(
            rank_counts_total,
            rank_sample_counts_total_by_dim,
        )
        final_metrics['rank_hist_counts'] = rank_stats_total['counts'].tolist()
        final_metrics['rank_hist_probs'] = rank_stats_total['probabilities'].tolist()
        final_metrics['rank_total_samples'] = int(rank_stats_total['total_samples'])
        final_metrics['rank_num_state_dims'] = int(rank_stats_total['num_state_dims'])
        final_metrics['rank_freq_var'] = float(rank_stats_total['freq_var'])
        final_metrics['rank_freq_var_by_dim'] = rank_stats_total['freq_var_by_dim'].tolist()
    else:
        final_metrics['rank_hist_counts'] = [0 for _ in range(int(args.N) + 1)]
        final_metrics['rank_hist_probs'] = [float('nan') for _ in range(int(args.N) + 1)]
        final_metrics['rank_total_samples'] = 0
        final_metrics['rank_num_state_dims'] = int(rank_state_dim)
        final_metrics['rank_freq_var'] = float('nan')
        final_metrics['rank_freq_var_by_dim'] = [float('nan') for _ in range(int(rank_state_dim))]

    final_metrics['metric_geometry'] = (
        'unit_circle_chordal' if metric_dataset == 'doubling1d' else 'euclidean'
    )
    final_metrics['metric_geometry_version'] = 2
    final_metrics['pf_sed_geometry'] = (
        'unit_circle_chordal_quantile_ed' if metric_dataset == 'doubling1d'
        else 'projected_quantile_ed'
    )
    final_metrics['pf_sed_geometry_version'] = 2

    _add_rank_trajectory_summary_metrics(
        final_metrics,
        rank_counts_by_traj_dim_batches,
        rank_sample_counts_by_traj_dim_batches,
        valid_mask_for_pf,
    )

    # ---- NEW: compute timing stats and attach to final_metrics ----
    # We compute (1) per-step mean/std and (2) trajectory-weighted mean/std.
    if len(assim_step_times) > 0:
        t_tensor = torch.tensor(assim_step_times, dtype=torch.float64)
        final_metrics['assim_step_time_mean'] = float(t_tensor.mean().item())               # seconds
        final_metrics['assim_step_time_std']  = float(t_tensor.std(unbiased=False).item())  # population std
    else:
        final_metrics['assim_step_time_mean'] = float('nan')
        final_metrics['assim_step_time_std']  = float('nan')

    if len(assim_step_times_weighted) > 0:
        tw_tensor = torch.tensor(assim_step_times_weighted, dtype=torch.float64)
        final_metrics['assim_step_time_mean_weighted'] = float(tw_tensor.mean().item())
        final_metrics['assim_step_time_std_weighted']  = float(tw_tensor.std(unbiased=False).item())
    else:
        final_metrics['assim_step_time_mean_weighted'] = float('nan')
        final_metrics['assim_step_time_std_weighted']  = float('nan')

    total_traj_count = int(all_results['rrmse'].numel())
    if 'valid_B_mask' in locals():
        valid_traj_count = int(torch.sum(valid_B_mask).item())
    else:
        valid_traj_count = 0
    final_metrics['total_traj_count'] = total_traj_count
    final_metrics['valid_traj_count'] = valid_traj_count
    final_metrics['valid_percent'] = final_metrics.get('no_nan_percent', float('nan'))

    return final_metrics





def train_model_v2(epoch, loader, model_list, optimizer, scheduler, args):
    """Train the linear experiment with the same posterior objective and TBPTT."""
    loss_name = _get_training_loss(args)
    if args.dataset != "linear":
        raise NotImplementedError(f"Dataset {args.dataset} not implemented.")
    losses = AverageMeter()
    batch_time = AverageMeter()
    forward_fun = lambda x, A: torch.bmm(x, A.transpose(-1, -2))
    H_fun = lambda x, H: torch.bmm(x, H.transpose(-1, -2))
    _setup_mixed_precision(args)
    all_trainable_params = []
    for module in model_list:
        module.train()
        all_trainable_params.extend(parameter for parameter in module.parameters() if parameter.requires_grad)

    num_empty_batches = 0
    for batch_ind, batch_info in enumerate(loader):
        t_start = time.time()
        m, A, C, H, sigma_v, sigma_y = (batch_info['m'], batch_info['A'], batch_info['C'],
                                        batch_info['H'], batch_info['sigma_v'].squeeze(),
                                        batch_info['sigma_y'].squeeze())
        m, A, C, H, sigma_v, sigma_y = (value.to(args.device) for value in (m, A, C, H, sigma_v, sigma_y))
        batch_size = m.shape[0]
        optimizer.zero_grad()
        average_loss = None
        valid_count = 0
        end_ind_t = args.train_steps - 1

        with _autocast_context(args):
            ens_v_a = m.unsqueeze(1).repeat(1, args.N, 1)
            ens_v_a = ens_v_a + torch.bmm(torch.randn_like(ens_v_a), C.transpose(-1, -2))
            gt_v_a = m.unsqueeze(1)
            Q = (sigma_v.view(batch_size, 1, 1) ** 2) * torch.eye(args.ori_dim, device=args.device).unsqueeze(0)
            R = (sigma_y.view(batch_size, 1, 1) ** 2) * torch.eye(args.obs_dim, device=args.device).unsqueeze(0)
            objective = _PosteriorLossAccumulator(args, loss_name)

            for i in range(end_ind_t):
                # Keep all four noise draws in their historical order.
                gt_v_a = forward_fun(gt_v_a, A) + torch.bmm(torch.randn_like(gt_v_a), Q.sqrt())
                obs_y = H_fun(gt_v_a, H) + torch.bmm(torch.randn_like(H_fun(gt_v_a, H)), R.sqrt())
                ens_v_f = forward_fun(ens_v_a, A) + torch.bmm(torch.randn_like(ens_v_a), Q.sqrt())
                hv = H_fun(ens_v_f, H)
                r_noise = mean0(torch.bmm(torch.randn_like(hv), R.sqrt()))
                ens_v_a, _ = _process_analysis_step(
                    args, model_list, ens_v_f, hv, obs_y,
                    obs_y - hv - r_noise,
                    ens_v_f.mean(dim=1, keepdim=True), hv.mean(dim=1, keepdim=True), sigma_y=sigma_y,
                )
                objective.append(ens_v_a, gt_v_a.squeeze(1))
                if args.detach_steps > 0 and (i + 1) % args.detach_steps == 0 and (i + 1) < end_ind_t:
                    ens_v_a = ens_v_a.detach()

            average_loss, valid_count = objective.finish()

        if average_loss is not None:
            losses.update(average_loss.detach().item(), valid_count)
            _backward_and_step(average_loss, optimizer, all_trainable_params, args)
        else:
            num_empty_batches += 1

        batch_time.update(time.time() - t_start)
        total_possible = batch_size * max(0, end_ind_t - args.ignore_first)
        valid_percent = valid_count / total_possible * 100 if total_possible > 0 else 100.0
        if (batch_ind + 1) % args.print_batch == 0:
            print(f'Training epoch : [{epoch}][{batch_ind + 1}/{len(loader)}]\t'
                  f'Batch time {batch_time.val:.3f} (Avg: {batch_time.avg:.3f})\t'
                  f'Loss {losses.val:.3f} (Avg: {losses.avg:.3f})\t'
                  f'LR: {optimizer.param_groups[0]["lr"]:.2e}\tValid %: {valid_percent:.2f}%')

    if num_empty_batches == len(loader) and len(loader) > 0:
        print(f"Warning: all batches in epoch {epoch} have no valid posterior loss samples.")
    scheduler.step()
    return losses.avg if losses.count > 0 else float('nan')

# Helper function to compute batch-wise covariance
def get_ens_cov(ens_v):
    """
    Computes the sample covariance matrix for an ensemble of states.
    Input:
        ens_v: Ensemble of states with shape (B, N, D)
               B: batch size, N: ensemble members, D: state dimension
    Output:
        Covariance matrix with shape (B, D, D)
    """
    mean = torch.mean(ens_v, dim=1, keepdim=True)
    ens_v_minus_mean = ens_v - mean
    cov = torch.bmm(ens_v_minus_mean.transpose(1, 2), ens_v_minus_mean) / (ens_v.shape[1] - 1)
    return cov


def test_model_v2(loader, model_list, args, plot_figures=True, fig_name='example_fig_v2', save_pdf=False, infl=1, loc_radius=None):
    """
    Tests the data assimilation models on a linear dataset.
    This version computes and compares against the ground truth error covariance
    updated via Kalman Filter equations.
    """
    model, infl_model, local_model, st_model1, st_model2 = model_list
    N = args.N

    # --- Forward and Observation Function Initialization for Linear Model ---
    forward_fun = lambda x, A: torch.bmm(x, A.transpose(-1, -2))
    H_fun = lambda x, H: torch.bmm(x, H.transpose(-1, -2))
    test_noise_gen = get_test_noise_generator(args)

    if plot_figures:
        fig_name = _resolve_test_figure_prefix(
            args=args,
            fig_name=fig_name,
            default_fig_name='example_fig_v2',
        )

    # --- Set Models to Evaluation Mode ---
    model.eval()
    if hasattr(infl_model, 'eval'): infl_model.eval()
    if hasattr(local_model, 'eval'): local_model.eval()
    if hasattr(st_model1, 'eval'): st_model1.eval()
    if hasattr(st_model2, 'eval'): st_model2.eval()

    # --- Initialize Result Tensors for All Batches---
    all_results = {
        'rmse': torch.empty(0, device=args.device),
        'rrmse': torch.empty(0, device=args.device),
        'es1': torch.empty(0, device=args.device),
        'vs': torch.empty(0, device=args.device),
        'res1': torch.empty(0, device=args.device),
        'snr_var': torch.empty(0, device=args.device),
        'mean_diff': torch.empty(0, device=args.device),
        'cov_diff': torch.empty(0, device=args.device),
        'rcov_diff': torch.empty(0, device=args.device),
        'w2_diff': torch.empty(0, device=args.device),
    }
    loc_tensor_all_batches = None

    with torch.no_grad():
        min_m_norm, max_m_norm = float('inf'), float('-inf')
        for batch_ind, batch_info in enumerate(loader):
            # --- Unpack Batch Data ---
            m, A, C, H, sigma_v, sigma_y = (batch_info['m'], batch_info['A'], batch_info['C'],
                                            batch_info['H'], batch_info['sigma_v'].squeeze(),
                                            batch_info['sigma_y'].squeeze())
            m, A, C, H, sigma_v, sigma_y = (m.to(args.device), A.to(args.device), C.to(args.device),
                                            H.to(args.device), sigma_v.to(args.device), sigma_y.to(args.device))

            batch_norms = torch.linalg.norm(m, dim=1)
            current_min_norm = batch_norms.min().item()
            current_max_norm = batch_norms.max().item()
            min_m_norm = min(min_m_norm, current_min_norm)
            max_m_norm = max(max_m_norm, current_max_norm)

            B, D, D_obs = m.shape[0], args.ori_dim, args.obs_dim

            # --- Initialize Ground Truth and Ensemble States ---
            gt_v_a = m.unsqueeze(1)
            kalman_m_a = m.unsqueeze(1)
            # Initial analysis error covariance is the provided C
            P_a = C @ C.transpose(-1, -2)

            # Initial ensemble
            ens_v_a = m.unsqueeze(1).repeat(1, N, 1)
            ens_v_a += torch.bmm(torch.randn_like(ens_v_a, device=args.device), C.transpose(-1,-2))
            init_P_ens_a = get_ens_cov(ens_v_a)

            # --- Lists to Store Trajectory Data for the Current Batch ---
            ens_list = [ens_v_a]
            gt_list = [gt_v_a.squeeze(1)]
            loc_records = []
            cov_diff_list = []
            rcov_diff_list = []
            w2_diff_list = []
            mean_diff_list = []
            kalman_mean_list = [kalman_m_a.squeeze(1)]
            kalman_cov_list = [P_a]
            method_mean_list = [ens_v_a.mean(dim=1)]
            method_cov_list = [init_P_ens_a]

            # --- Main Assimilation Loop ---
            for i in range(args.test_steps -1):
                # --- Ground Truth Evolution ---
                Q = (sigma_v.view(B, 1, 1) ** 2) * torch.eye(D, device=args.device).unsqueeze(0).repeat(B, 1, 1)
                R = (sigma_y.view(B, 1, 1) ** 2) * torch.eye(D_obs, device=args.device).unsqueeze(0).repeat(B, 1, 1)
                gt_v_f = forward_fun(gt_v_a, A)
                gt_v_a = gt_v_f + torch.bmm(torch.randn_like(gt_v_f), Q.sqrt())
                clean_h = H_fun(gt_v_a, H)
                obs_noise = _sample_true_obs_noise_like(clean_h, test_noise_gen)
                obs_y = clean_h + torch.bmm(obs_noise, R.sqrt())

                # --- Kalman Filter Mean/Covariance Update (Ground Truth Reference) ---
                kalman_m_f = forward_fun(kalman_m_a, A)
                P_f = A @ P_a @ A.transpose(-1, -2) + Q
                S = H @ P_f @ H.transpose(-1, -2) + R
                K = P_f @ H.transpose(-1, -2) @ torch.inverse(S)
                kalman_m_a = kalman_m_f + torch.bmm(
                    (obs_y - H_fun(kalman_m_f, H)),
                    K.transpose(-1, -2),
                )
                P_a = (torch.eye(D, device=args.device).unsqueeze(0).repeat(B,1,1) - K @ H) @ P_f

                # --- Ensemble Forecast ---
                ens_v_f = forward_fun(ens_v_a, A)
                # Add model error (process noise)
                ens_v_f += torch.bmm(torch.randn_like(ens_v_f), Q.sqrt())

                # --- Prepare for Analysis ---
                hv = H_fun(ens_v_f, H)
                r_noise = mean0(torch.bmm(torch.randn_like(hv), R.sqrt()))
                ens_i_innov = obs_y - hv - r_noise
                mean_hv = torch.mean(hv, dim=1, keepdim=True)
                mean_ens_v_f = torch.mean(ens_v_f, dim=1, keepdim=True)

                # --- Analysis Step (Refactored) ---
                ens_v_a, loc_nn_output = _process_analysis_step(
                    args, model_list, ens_v_f, hv, obs_y, ens_i_innov, mean_ens_v_f, mean_hv, sigma_y=sigma_y,
                    infl=infl, loc_radius=loc_radius,
                )

                # --- Calculate and Store Covariance Difference ---
                ens_mean_a = ens_v_a.mean(dim=1)
                P_ens_a = get_ens_cov(ens_v_a)
                mean_diff = torch.sqrt(torch.mean((ens_mean_a - kalman_m_a.squeeze(1)) ** 2, dim=-1))
                cov_diff = torch.norm(P_ens_a - P_a, p='fro', dim=(-2, -1))
                rcov_diff =  cov_diff / torch.norm(P_a, p='fro', dim=(-2, -1))
                w2_diff = wasserstein2_multivariate_gaussian(mean_true=kalman_m_a.squeeze(1), cov_true=P_a, mean_sample=ens_mean_a, cov_sample=P_ens_a)
                mean_diff_list.append(mean_diff)
                cov_diff_list.append(cov_diff)
                rcov_diff_list.append(rcov_diff)
                w2_diff_list.append(w2_diff)

                if loc_nn_output is not None:
                    loc_records.append(loc_nn_output)

                # --- Store results for this step ---
                ens_list.append(ens_v_a)
                gt_list.append(gt_v_a.squeeze(1))
                kalman_mean_list.append(kalman_m_a.squeeze(1))
                kalman_cov_list.append(P_a)
                method_mean_list.append(ens_mean_a)
                method_cov_list.append(P_ens_a)

            # --- Process and Store Batch Results ---
            ens_tensor = torch.stack(ens_list, dim=0)
            gt_tensor = torch.stack(gt_list, dim=0)
            kalman_mean_tensor = torch.stack(kalman_mean_list, dim=0)
            kalman_cov_tensor = torch.stack(kalman_cov_list, dim=0)
            method_mean_tensor = torch.stack(method_mean_list, dim=0)
            method_cov_tensor = torch.stack(method_cov_list, dim=0)

            # SNR_var per trajectory using clean observations h(v_j) = H v_j.
            h_tensor = torch.einsum('tbd,bod->tbo', gt_tensor, H)
            snr_var_batch = _compute_traj_snr_var_from_hvalues(h_tensor, sigma_y)

            # --- Metric Calculation for the Batch ---
            # Note: We compute mean over time steps (dim=0) first, then over batch items
            rmse_val = torch.sqrt(torch.mean((ens_tensor.mean(dim=2) - gt_tensor) ** 2, dim=-1)).mean(dim=0)
            rms_val = torch.sqrt(torch.mean(gt_tensor ** 2, dim=-1)).mean(dim=0)
            rrmse_val = rmse_val / rms_val
            es1_val = torch.mean(compute_es(ens_states=ens_tensor, true_states=gt_tensor, norm_p=1, geometry="circle" if getattr(args, "dataset", None) == "doubling1d" else None), dim=0)
            vs_val = torch.mean(
                compute_variogram_score(
                    ens_states=ens_tensor,
                    true_states=gt_tensor,
                    p=getattr(args, "vs_p", 1.0),
                ),
                dim=0,
            )
            res1_val = es1_val / _energy_score_reference_norm(
                gt_tensor, dataset=getattr(args, "dataset", None),
            ).mean(dim=0)

            mean_diff_tensor = torch.stack(mean_diff_list, dim=0)
            cov_diff_tensor = torch.stack(cov_diff_list, dim=0)
            rcov_diff_tensor = torch.stack(rcov_diff_list, dim=0)
            w2_diff_tensor = torch.stack(w2_diff_list, dim=0)
            mean_diff_val = mean_diff_tensor.mean(dim=0)
            cov_diff_val = cov_diff_tensor.mean(dim=0)
            rcov_diff_val = rcov_diff_tensor.mean(dim=0)
            w2_diff_val = w2_diff_tensor.mean(dim=0)

            # --- Aggregate Results ---
            all_results['rmse'] = torch.cat((all_results['rmse'], rmse_val))
            all_results['rrmse'] = torch.cat((all_results['rrmse'], rrmse_val))
            all_results['es1'] = torch.cat((all_results['es1'], es1_val))
            all_results['vs'] = torch.cat((all_results['vs'], vs_val))
            all_results['res1'] = torch.cat((all_results['res1'], res1_val))
            all_results['snr_var'] = torch.cat((all_results['snr_var'], snr_var_batch))
            all_results['mean_diff'] = torch.cat((all_results['mean_diff'], mean_diff_val))
            all_results['cov_diff'] = torch.cat((all_results['cov_diff'], cov_diff_val))
            all_results['rcov_diff'] = torch.cat((all_results['rcov_diff'], rcov_diff_val))
            all_results['w2_diff'] = torch.cat((all_results['w2_diff'], w2_diff_val))

            # Handle localization tensor if it exists
            if args.v == "CorrTerms" and not args.no_localization and loc_records:
                current_loc_tensor = torch.stack(loc_records).unsqueeze(0) # Add batch dim
                if loc_tensor_all_batches is None:
                    loc_tensor_all_batches = current_loc_tensor
                else:
                    loc_tensor_all_batches = torch.cat((loc_tensor_all_batches, current_loc_tensor), dim=0)

        if plot_figures:
            # Reuse test_plot_index policy to choose one trajectory.
            nan_per_step = torch.isnan(ens_tensor).any(dim=(2, 3))
            nan_counts = nan_per_step.sum(dim=0)
            vis_indices = _resolve_plot_batch_indices(args, batch_size=ens_tensor.shape[1], nan_counts=nan_counts)
            vis_bidx = int(vis_indices[0]) if len(vis_indices) > 0 else 0
            vis_bidx = max(0, min(vis_bidx, ens_tensor.shape[1] - 1))

            # Default to the last 20 steps for the 2D projection.
            tail_steps = int(getattr(args, "linear_vis_tail_steps", 20))
            if args.ori_dim >= 2:
                plot_linear_kalman_vs_method_2d(
                    kalman_means=kalman_mean_tensor[:, vis_bidx, :],
                    kalman_covs=kalman_cov_tensor[:, vis_bidx, :, :],
                    method_means=method_mean_tensor[:, vis_bidx, :],
                    method_covs=method_cov_tensor[:, vis_bidx, :, :],
                    dim_indices=(0, 1),
                    tail_steps=tail_steps,
                    save_fig=True,
                    save_pdf=save_pdf,
                    save_name=f"{fig_name}_kalman2d_b{vis_bidx}",
                    legend_in_figure=getattr(args, "legend_in_figure", False),
                )
            else:
                dim_indices_plot = list(range(min(args.ori_dim, 1)))
                plot_particle_trajectories_with_histograms(
                    particles=ens_tensor[:, vis_bidx, :, :],
                    true_traj=gt_tensor[:, vis_bidx, :],
                    observation=None,
                    dim_indices=dim_indices_plot,
                    start_time=max(0, ens_tensor.shape[0] - tail_steps),
                    end_time=ens_tensor.shape[0],
                    mode='quantile',
                    save_fig=True,
                    save_pdf=save_pdf,
                    save_name=fig_name + "_hist",
                    hist_step=1,
                    fontsize=None,
                    legend_in_figure=getattr(args, "legend_in_figure", False),
                )

    # --- Final Metrics Calculation ---
    final_metrics = {}

    # Check for NaN values in a reference metric (e.g., rrmse)
    nan_mask = torch.isnan(all_results['rrmse'])
    valid_B_mask = ~nan_mask

    if not valid_B_mask.any():
         # Return NaNs if all results are invalid
        metrics_keys = ['mean_rmse', 'std_rmse', 'mean_rrmse', 'std_rrmse', 'mean_es1', 'std_es1',
                        'mean_res1', 'std_res1', 'mean_mean_diff', 'std_mean_diff',
                        'mean_cov_diff', 'std_cov_diff', 'mean_rcov_diff', 'std_rcov_diff',
                        'mean_w2_diff', 'std_w2_diff', 'min_m_norm', 'max_m_norm']
        final_metrics = {key: float('nan') for key in metrics_keys}
        final_metrics['no_nan_percent'] = 0.0
    else:
        # Calculate mean and std for valid results
        final_metrics['mean_rrmse'], final_metrics['std_rrmse'] = get_mean_std(all_results['rrmse'][valid_B_mask])
        final_metrics['mean_rmse'], final_metrics['std_rmse'] = get_mean_std(all_results['rmse'][valid_B_mask])
        final_metrics['mean_es1'], final_metrics['std_es1'] = get_mean_std(all_results['es1'][valid_B_mask])
        final_metrics['mean_res1'], final_metrics['std_res1'] = get_mean_std(all_results['res1'][valid_B_mask])
        final_metrics['mean_mean_diff'], final_metrics['std_mean_diff'] = get_mean_std(all_results['mean_diff'][valid_B_mask])
        final_metrics['mean_cov_diff'], final_metrics['std_cov_diff'] = get_mean_std(all_results['cov_diff'][valid_B_mask])
        final_metrics['mean_rcov_diff'], final_metrics['std_rcov_diff'] = get_mean_std(all_results['rcov_diff'][valid_B_mask])
        final_metrics['mean_w2_diff'], final_metrics['std_w2_diff'] = get_mean_std(all_results['w2_diff'][valid_B_mask])
        final_metrics['min_m_norm'], final_metrics['max_m_norm'] = min_m_norm, max_m_norm
        final_metrics['no_nan_percent'] = torch.sum(valid_B_mask).float() / all_results['rrmse'].numel() * 100.0

    final_metrics['mean_vs'], final_metrics['std_vs'] = _get_masked_traj_metric_mean_std(
        all_results['vs'], valid_B_mask
    )

    snr_values = all_results['snr_var']
    finite_snr_mask = torch.isfinite(snr_values)
    if finite_snr_mask.any():
        final_metrics['mean_snr_var'], final_metrics['std_snr_var'] = get_mean_std(snr_values[finite_snr_mask])
    else:
        final_metrics['mean_snr_var'] = float('nan')
        final_metrics['std_snr_var'] = float('nan')

    final_loc_tensor = loc_tensor_all_batches[0] if loc_tensor_all_batches is not None else torch.empty(1, device=args.device)

    final_metrics['loc_tensor'] = final_loc_tensor
    return final_metrics

def print_test_results_v2(results):
    """
    Print formatted test results from a dictionary.

    Args:
        results (dict): A dictionary containing metric names as keys
                        and their calculated values. It checks for the
                        existence of keys before printing.
    """
    _print_mean_std_metric(results, "RMSE", "mean_rmse", "std_rmse", skip_nan=True)
    printed_rrmse_step = _print_mean_std_metric(results, "RRMSE-step", "mean_rrmse_step", "std_rrmse_step", skip_nan=True)
    printed_rrmse_traj = _print_mean_std_metric(results, "RRMSE-traj", "mean_rrmse_traj", "std_rrmse_traj", skip_nan=True)
    if not printed_rrmse_step and not printed_rrmse_traj:
        _print_mean_std_metric(results, "RRMSE", "mean_rrmse", "std_rrmse", skip_nan=True)
    elif not printed_rrmse_traj:
        _print_mean_std_metric(results, "RRMSE-traj", "mean_rrmse", "std_rrmse", skip_nan=True)
    _print_mean_std_metric(results, "ES1", "mean_es1", "std_es1", skip_nan=True)
    _print_mean_std_metric(results, "VS", "mean_vs", "std_vs", skip_nan=True)
    printed_res1_step = _print_mean_std_metric(results, "RES1-step", "mean_res1_step", "std_res1_step", skip_nan=True)
    printed_res1_traj = _print_mean_std_metric(results, "RES1-traj", "mean_res1_traj", "std_res1_traj", skip_nan=True)
    if not printed_res1_step and not printed_res1_traj:
        _print_mean_std_metric(results, "RES1", "mean_res1", "std_res1", skip_nan=True)
    elif not printed_res1_traj:
        _print_mean_std_metric(results, "RES1-traj", "mean_res1", "std_res1", skip_nan=True)
    _print_mean_std_metric(results, "Mean-Diff", "mean_mean_diff", "std_mean_diff", skip_nan=True)
    _print_mean_std_metric(results, "W2", "mean_w2_diff", "std_w2_diff", skip_nan=True)

    if 'no_nan_percent' in results and _is_finite_scalar(results['no_nan_percent']):
        print(f"No NAN Percentage: {results['no_nan_percent']:.2f}%")

    if _has_finite_metric_values(results, 'min_m_norm', 'max_m_norm'):
        print(f"Min initial norm: {results['min_m_norm']:.2f}, Max initial norm: {results['max_m_norm']:.2f}")

    _print_mean_std_metric(results, "SNR_var", "mean_snr_var", "std_snr_var", skip_nan=True)


### test gt uncertainty
def test_linear_sampling_error(loader, args, num_resamples):
    """
    Computes the sampling error of an ensemble in a linear-Gaussian system.

    This function runs a Kalman Filter to get the true posterior mean and
    covariance. At each step, it repeatedly samples from this true posterior
    to measure the statistical error (RMSE, ES1, W2) introduced by a
    finite ensemble size N.

    Args:
        loader (DataLoader): DataLoader for initial conditions.
        args (Namespace): Experiment parameters (N, device, test_steps, etc.).
        num_resamples (int): Number of times to resample at each step for averaging.

    Returns:
        dict: A dictionary of final, averaged metrics and their standard deviation.
    """
    N = args.N
    D = args.ori_dim
    D_obs = args.obs_dim

    # --- Forward and Observation Function Initialization ---
    forward_fun = lambda x, A: torch.bmm(x, A.transpose(-1, -2))
    H_fun = lambda x, H: torch.bmm(x, H.transpose(-1, -2))
    test_noise_gen = get_test_noise_generator(args)

    # --- Initialize Result Tensors for All Batches---
    all_results = {
        'rmse': torch.empty(0, device=args.device),
        'rrmse': torch.empty(0, device=args.device),
        'es1': torch.empty(0, device=args.device),
        'vs': torch.empty(0, device=args.device),
        'res1': torch.empty(0, device=args.device),
        'w2_diff': torch.empty(0, device=args.device),
    }

    with torch.no_grad():
        for batch_ind, batch_info in enumerate(loader):
            # --- Unpack Batch Data ---
            m, A, C, H, sigma_v, sigma_y = (batch_info['m'], batch_info['A'], batch_info['C'],
                                             batch_info['H'], batch_info['sigma_v'].squeeze(),
                                             batch_info['sigma_y'].squeeze())
            m, A, C, H, sigma_v, sigma_y = (m.to(args.device), A.to(args.device), C.to(args.device),
                                             H.to(args.device), sigma_v.to(args.device), sigma_y.to(args.device))

            B = m.shape[0]

            # --- Initialize Ground Truth State and Covariance ---
            gt_v_a = m.unsqueeze(1) # Shape: (B, 1, D)
            P_a = C @ C.transpose(-1, -2)

            # --- Lists to Store Trajectory-Averaged Data ---
            gt_list = [gt_v_a.squeeze(1)]
            rmse_list, es1_list, vs_list, w2_diff_list = [], [], [], []

            # --- Main Assimilation Loop ---
            for i in range(args.test_steps - 1):
                print(i, args.test_steps-1)
                # --- Ground Truth Evolution (Kalman Filter) ---
                Q = (sigma_v.view(B, 1, 1) ** 2) * torch.eye(D, device=args.device)
                R = (sigma_y.view(B, 1, 1) ** 2) * torch.eye(D_obs, device=args.device)

                gt_v_f = forward_fun(gt_v_a, A)
                gt_v_a = gt_v_f + torch.bmm(torch.randn_like(gt_v_f), Q.sqrt())
                clean_h = H_fun(gt_v_a, H)
                obs_noise = _sample_true_obs_noise_like(clean_h, test_noise_gen)
                obs_y = clean_h + torch.bmm(obs_noise, R.sqrt())

                # --- Kalman Filter Update (Ground Truth) ---
                P_f = A @ P_a @ A.transpose(-1, -2) + Q
                S = H @ P_f @ H.transpose(-1, -2) + R
                K = P_f @ H.transpose(-1, -2) @ torch.inverse(S)
                P_a = (torch.eye(D, device=args.device) - K @ H) @ P_f
                gt_v_a = (gt_v_f.transpose(-1,-2) + K @ (obs_y - H_fun(gt_v_f, H)).transpose(-1,-2)).transpose(-1,-2)

                # --- Resampling and Metric Calculation Loop ---
                step_rmses, step_es1s, step_vss, step_w2s = [], [], [], []
                L_a = torch.linalg.cholesky(P_a)

                for _ in range(num_resamples):
                    noise = torch.randn(B, N, D, device=args.device)
                    ens_v_a = gt_v_a + torch.bmm(noise, L_a.transpose(-1,-2))

                    ens_mean = ens_v_a.mean(dim=1)
                    P_ens_a = get_ens_cov(ens_v_a)

                    # --- Calculate Metrics for this Sample Set ---
                    rmse = torch.sqrt(torch.mean((ens_mean - gt_v_a.squeeze(1)) ** 2, dim=-1))
                    step_rmses.append(rmse)


                    es1 = compute_es(ens_v_a.unsqueeze(0), gt_v_a.squeeze(1).unsqueeze(0), geometry="circle" if getattr(args, "dataset", None) == "doubling1d" else None).squeeze(0)
                    step_es1s.append(es1)

                    vs = compute_variogram_score(
                        ens_v_a.unsqueeze(0),
                        gt_v_a.squeeze(1).unsqueeze(0),
                        p=getattr(args, "vs_p", 1.0),
                    ).squeeze(0)
                    step_vss.append(vs)

                    w2 = wasserstein2_multivariate_gaussian(
                        mean_true=gt_v_a.squeeze(1), cov_true=P_a,
                        mean_sample=ens_mean, cov_sample=P_ens_a
                    )
                    step_w2s.append(w2)

                # --- Average metrics over the resamples for this time step ---
                rmse_list.append(torch.stack(step_rmses).mean(dim=0))
                es1_list.append(torch.stack(step_es1s).mean(dim=0))
                vs_list.append(torch.stack(step_vss).mean(dim=0))
                w2_diff_list.append(torch.stack(step_w2s).mean(dim=0))

                gt_list.append(gt_v_a.squeeze(1))

            # --- Process and Store Batch Results (Averaged over trajectory) ---
            gt_tensor = torch.stack(gt_list, dim=0)

            rmse_val = torch.stack(rmse_list).mean(dim=0)
            es1_val = torch.stack(es1_list).mean(dim=0)
            vs_val = torch.stack(vs_list).mean(dim=0)
            w2_diff_val = torch.stack(w2_diff_list).mean(dim=0)

            rms_val = torch.sqrt(torch.mean(gt_tensor ** 2, dim=-1)).mean(dim=0)
            rrmse_val = rmse_val / rms_val
            res1_val = es1_val / _energy_score_reference_norm(
                gt_tensor, dataset=getattr(args, "dataset", None),
            ).mean(dim=0)

            # --- Aggregate Results ---
            all_results['rmse'] = torch.cat((all_results['rmse'], rmse_val))
            all_results['rrmse'] = torch.cat((all_results['rrmse'], rrmse_val))
            all_results['es1'] = torch.cat((all_results['es1'], es1_val))
            all_results['vs'] = torch.cat((all_results['vs'], vs_val))
            all_results['res1'] = torch.cat((all_results['res1'], res1_val))
            all_results['w2_diff'] = torch.cat((all_results['w2_diff'], w2_diff_val))

    # --- Final Metrics Calculation ---
    final_metrics = {}
    nan_mask = torch.isnan(all_results['rrmse'])
    valid_B_mask = ~nan_mask

    if not valid_B_mask.any():
        metrics_keys = ['mean_rrmse', 'std_rrmse', 'mean_rmse', 'std_rmse',
                        'mean_es1', 'std_es1',
                        'mean_res1', 'std_res1', 'mean_w2_diff', 'std_w2_diff',
                        ]
        final_metrics = {key: float('nan') for key in metrics_keys}
        final_metrics['no_nan_percent'] = 0.0
    else:
        final_metrics['mean_rrmse'], final_metrics['std_rrmse'] = get_mean_std(all_results['rrmse'][valid_B_mask])
        final_metrics['mean_rmse'], final_metrics['std_rmse'] = get_mean_std(all_results['rmse'][valid_B_mask])
        final_metrics['mean_es1'], final_metrics['std_es1'] = get_mean_std(all_results['es1'][valid_B_mask])
        final_metrics['mean_res1'], final_metrics['std_res1'] = get_mean_std(all_results['res1'][valid_B_mask])
        final_metrics['mean_w2_diff'], final_metrics['std_w2_diff'] = get_mean_std(all_results['w2_diff'][valid_B_mask])
        final_metrics['no_nan_percent'] = torch.sum(valid_B_mask).float() / all_results['rrmse'].numel() * 100.0

    final_metrics['mean_vs'], final_metrics['std_vs'] = _get_masked_traj_metric_mean_std(
        all_results['vs'], valid_B_mask
    )

    return final_metrics


def _normalize_test_init_mode(args) -> str:
    mode = str(getattr(args, "test_init_mode", "standard") or "standard").lower()
    if mode not in {"standard", "random"}:
        raise ValueError(
            f"Unsupported test_init_mode='{mode}'. Use standard or random."
        )
    return mode

def _safe_optional_seed(value) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    seed = int(value)
    if seed < 0:
        raise ValueError(f"Test initialization seed must be non-negative, got {seed}.")
    return seed

def _resolve_test_init_seed(args, mode: Optional[str] = None) -> Optional[int]:
    """Resolve the dedicated initialization seed without changing standard defaults."""
    mode = _normalize_test_init_mode(args) if mode is None else str(mode)
    explicit_seed = _safe_optional_seed(getattr(args, "test_init_seed", None))
    if explicit_seed is not None:
        return explicit_seed

    # Preserve the legacy global-RNG behavior for an unconfigured standard test.
    if mode == "standard":
        return None

    # The random robustness suite uses one canonical initialization plan.  Its
    # seed is intentionally independent of observation function and runtime RNG.
    return 42

def get_test_initialization_config(args) -> Dict[str, Any]:
    """Return and validate the effective test-only initial-distribution config."""
    mode = _normalize_test_init_mode(args)
    seed = _resolve_test_init_seed(args, mode=mode)

    if mode == "standard":
        sigma_ens = getattr(args, "sigma_ens", None)
        if sigma_ens is None:
            raise ValueError("standard test initialization requires sigma_ens to be set.")
        sigma_ens = float(sigma_ens)
        if not math.isfinite(sigma_ens) or sigma_ens < 0:
            raise ValueError(f"sigma_ens must be finite and non-negative, got {sigma_ens}.")
        return {
            "mode": mode,
            "std": sigma_ens,
            "seed": seed,
        }

    sigma_ens = getattr(args, "sigma_ens", None)
    if sigma_ens is None:
        raise ValueError("random test initialization requires sigma_ens to be set.")
    base_std = float(sigma_ens)
    if not math.isfinite(base_std) or base_std < 0:
        raise ValueError(f"sigma_ens must be finite and non-negative, got {base_std}.")

    num_trajectories = getattr(args, "test_traj_num", None)
    state_dim = getattr(args, "ori_dim", None)
    if num_trajectories is None or state_dim is None:
        raise ValueError(
            "random test initialization requires test_traj_num and ori_dim to be set."
        )
    num_trajectories = int(num_trajectories)
    state_dim = int(state_dim)
    if num_trajectories <= 0 or state_dim <= 0:
        raise ValueError(
            "random test initialization requires positive test_traj_num and ori_dim."
        )

    offset_low = float(getattr(args, "test_init_random_mean_offset_low", -3.0))
    offset_high = float(getattr(args, "test_init_random_mean_offset_high", 3.0))
    multiplier_low = float(
        getattr(args, "test_init_random_std_multiplier_low", 1.0)
    )
    multiplier_high = float(
        getattr(args, "test_init_random_std_multiplier_high", 3.0)
    )
    if not (
        math.isfinite(offset_low)
        and math.isfinite(offset_high)
        and offset_low < offset_high
    ):
        raise ValueError(
            "Random test-initialization offsets require finite offset_low < offset_high."
        )
    if not (
        math.isfinite(multiplier_low)
        and math.isfinite(multiplier_high)
        and 0 < multiplier_low < multiplier_high
    ):
        raise ValueError(
            "Random test-initialization std multipliers require finite "
            "0 < multiplier_low < multiplier_high."
        )
    return {
        "mode": mode,
        "plan_version": 2,
        "parameter_shape": "per_trajectory_per_dimension",
        "std_mode": "base_std_multiplier",
        "base_std": base_std,
        "num_trajectories": num_trajectories,
        "state_dim": state_dim,
        "mean_offset_low": offset_low,
        "mean_offset_high": offset_high,
        "std_multiplier_low": multiplier_low,
        "std_multiplier_high": multiplier_high,
        "seed": seed,
    }

def get_test_initialization_tag(args) -> str:
    """Return a stable output/cache tag; legacy standard initialization stays untagged."""
    config = get_test_initialization_config(args)
    if config["mode"] == "standard" and config["seed"] is None:
        dataset_key = str(getattr(args, "dataset", "") or "").lower()
        default_std = DATASET_INFO.get(dataset_key, {}).get("sigma_ens")
        if default_std is not None and math.isclose(
            float(config["std"]), float(default_std), rel_tol=0.0, abs_tol=1e-12
        ):
            return ""
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]
    return f"init-{config['mode']}-{digest}"

def describe_test_initialization(args) -> str:
    config = get_test_initialization_config(args)
    mode = config["mode"]
    if mode == "standard":
        rng_desc = "legacy global RNG" if config["seed"] is None else f"seed={config['seed']}"
        return f"standard: N(v0, {config['std']}^2 I), {rng_desc}"
    return (
        "random fixed plan per trajectory/dimension: "
        f"a_td~U({config['mean_offset_low']}, {config['mean_offset_high']}), "
        f"b_td~U({config['std_multiplier_low']}, {config['std_multiplier_high']}), "
        f"N(v0_td+a_td, ({config['base_std']} b_td)^2), seed={config['seed']}"
    )

def _make_test_initialization_plan(
    args,
    device: Optional[torch.device] = None,
    num_trajectories: Optional[int] = None,
    state_dim: Optional[int] = None,
):
    """Pre-generate the complete test initialization plan with a fixed seed.

    Random mean offsets and standard-deviation multipliers are stored on CPU in
    canonical global-trajectory order.  Rebuilding this plan with the same
    configuration therefore gives every observation function and method the
    exact same per-trajectory, per-dimension initialization parameters.
    """
    config = get_test_initialization_config(args)
    seed = config["seed"]
    plan = {
        "mode": config["mode"],
        "noise_seed": None if seed is None else int(seed),
        "seed": seed,
        "offsets": None,
        "std_multipliers": None,
    }
    if config["mode"] == "standard":
        return plan

    if num_trajectories is None:
        num_trajectories = config["num_trajectories"]
    if state_dim is None:
        state_dim = config["state_dim"]
    num_trajectories = int(num_trajectories)
    state_dim = int(state_dim)
    if num_trajectories <= 0 or state_dim <= 0:
        raise ValueError(
            "random test initialization plan requires positive trajectory and state dimensions."
        )

    parameter_generator = torch.Generator(device="cpu")
    parameter_generator.manual_seed(int(seed))
    parameter_draws = torch.rand(
        (num_trajectories, state_dim, 2),
        generator=parameter_generator,
        dtype=torch.float64,
    )
    open_low = torch.nextafter(
        torch.tensor(0.0, dtype=torch.float64),
        torch.tensor(1.0, dtype=torch.float64),
    ).item()
    open_high = torch.nextafter(
        torch.tensor(1.0, dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
    ).item()
    parameter_draws.clamp_(min=open_low, max=open_high)
    offsets = (
        config["mean_offset_low"]
        + (config["mean_offset_high"] - config["mean_offset_low"])
        * parameter_draws[..., 0]
    )
    std_multipliers = (
        config["std_multiplier_low"]
        + (config["std_multiplier_high"] - config["std_multiplier_low"])
        * parameter_draws[..., 1]
    )
    # Clamp the mapped values rather than the unit draws.  Clamping the latter
    # is insufficient because the affine transform can round back to an exact
    # endpoint (for example, -3 + 6 * nextafter(0, 1) == -3 in float64).
    offset_low_inside = torch.nextafter(
        torch.tensor(config["mean_offset_low"], dtype=torch.float64),
        torch.tensor(config["mean_offset_high"], dtype=torch.float64),
    ).item()
    offset_high_inside = torch.nextafter(
        torch.tensor(config["mean_offset_high"], dtype=torch.float64),
        torch.tensor(config["mean_offset_low"], dtype=torch.float64),
    ).item()
    multiplier_low_inside = torch.nextafter(
        torch.tensor(config["std_multiplier_low"], dtype=torch.float64),
        torch.tensor(config["std_multiplier_high"], dtype=torch.float64),
    ).item()
    multiplier_high_inside = torch.nextafter(
        torch.tensor(config["std_multiplier_high"], dtype=torch.float64),
        torch.tensor(config["std_multiplier_low"], dtype=torch.float64),
    ).item()
    offsets.clamp_(min=offset_low_inside, max=offset_high_inside)
    std_multipliers.clamp_(
        min=multiplier_low_inside,
        max=multiplier_high_inside,
    )
    plan["offsets"] = offsets
    plan["std_multipliers"] = std_multipliers
    return plan

def _clamp_to_open_interval(
    values: torch.Tensor,
    low: float,
    high: float,
) -> torch.Tensor:
    """Keep values strictly inside ``(low, high)`` in their runtime dtype."""
    low_tensor = torch.as_tensor(low, dtype=values.dtype, device=values.device)
    high_tensor = torch.as_tensor(high, dtype=values.dtype, device=values.device)
    low_inside = torch.nextafter(low_tensor, high_tensor)
    high_inside = torch.nextafter(high_tensor, low_tensor)
    return torch.maximum(torch.minimum(values, high_inside), low_inside)

def _derive_test_init_trajectory_seed(base_seed: int, trajectory_index: int, stream: str) -> int:
    """Derive a stable torch seed for one global trajectory and RNG stream."""
    payload = f"{int(base_seed)}:{int(trajectory_index)}:{stream}".encode("utf-8")
    seed_bytes = hashlib.sha256(payload).digest()[:8]
    return int.from_bytes(seed_bytes, byteorder="little", signed=False) % (2**63 - 1)

def _sample_test_initial_ensemble(
    v0: torch.Tensor,
    ensemble_size: int,
    args,
    initialization_plan=None,
    trajectory_start_index: int = 0,
    return_info: bool = False,
):
    """Sample a test ensemble from the configured distribution around ``v0``.

    ``v0`` has shape [B, D].  Random mode uses one pre-generated offset and one
    standard-deviation multiplier for every global trajectory and state
    dimension.
    """
    if v0.ndim != 2:
        raise ValueError(f"v0 must have shape [B, D], got {tuple(v0.shape)}.")
    if not torch.is_floating_point(v0):
        raise TypeError("v0 must be a floating-point tensor.")
    ensemble_size = int(ensemble_size)
    if ensemble_size <= 0:
        raise ValueError(f"ensemble_size must be positive, got {ensemble_size}.")
    trajectory_start_index = int(trajectory_start_index)
    if trajectory_start_index < 0:
        raise ValueError(
            f"trajectory_start_index must be non-negative, got {trajectory_start_index}."
        )

    config = get_test_initialization_config(args)
    batch_size, state_dim = v0.shape
    if initialization_plan is None:
        initialization_plan = _make_test_initialization_plan(
            args,
            device=v0.device,
            num_trajectories=trajectory_start_index + batch_size,
            state_dim=state_dim,
        )
    noise_seed = initialization_plan["noise_seed"]
    offset = None
    std_multiplier = None
    if config["mode"] == "standard":
        mean = v0.unsqueeze(1)
        std = torch.full(
            (batch_size, 1, 1),
            config["std"],
            device=v0.device,
            dtype=v0.dtype,
        )
    else:
        plan_offsets = initialization_plan.get("offsets")
        plan_multipliers = initialization_plan.get("std_multipliers")
        trajectory_end_index = trajectory_start_index + batch_size
        if plan_offsets is None or plan_multipliers is None:
            raise ValueError("random test initialization plan is missing parameters.")
        if plan_offsets.ndim != 2 or plan_multipliers.shape != plan_offsets.shape:
            raise ValueError("random test initialization plan has invalid parameter shapes.")
        if plan_offsets.shape[1] != state_dim:
            raise ValueError(
                "random test initialization plan state dimension does not match v0."
            )
        if trajectory_end_index > plan_offsets.shape[0]:
            raise ValueError(
                "random test initialization plan does not cover every requested trajectory."
            )
        offset = plan_offsets[
            trajectory_start_index:trajectory_end_index
        ].to(device=v0.device, dtype=v0.dtype)
        offset = _clamp_to_open_interval(
            offset,
            config["mean_offset_low"],
            config["mean_offset_high"],
        ).unsqueeze(1)
        std_multiplier = plan_multipliers[
            trajectory_start_index:trajectory_end_index
        ].to(device=v0.device, dtype=v0.dtype)
        std_multiplier = _clamp_to_open_interval(
            std_multiplier,
            config["std_multiplier_low"],
            config["std_multiplier_high"],
        ).unsqueeze(1)
        std = config["base_std"] * std_multiplier
        mean = v0.unsqueeze(1) + offset

    if noise_seed is None:
        standard_normal = torch.randn(
            (batch_size, ensemble_size, state_dim),
            device=v0.device,
            dtype=v0.dtype,
        )
    else:
        standard_normal = torch.empty(
            (batch_size, ensemble_size, state_dim),
            device=v0.device,
            dtype=v0.dtype,
        )
        for local_index in range(batch_size):
            global_index = trajectory_start_index + local_index
            noise_generator = torch.Generator(device=v0.device)
            noise_generator.manual_seed(
                _derive_test_init_trajectory_seed(
                    noise_seed, global_index, stream="standard-normal"
                )
            )
            standard_normal[local_index] = torch.randn(
                (ensemble_size, state_dim),
                generator=noise_generator,
                device=v0.device,
                dtype=v0.dtype,
            )
    ensemble = mean + std * standard_normal
    if not return_info:
        return ensemble
    return ensemble, {
        "mode": config["mode"],
        "mean": mean,
        "std": std,
        "offset": offset,
        "std_multiplier": std_multiplier,
        "trajectory_start_index": trajectory_start_index,
    }

def _sample_pf_posterior_subsamples(
    particles: torch.Tensor,
    num_groups: int = PF_POST_SUBSAMPLE_NUM_GROUPS,
    samples_per_group: int = PF_POST_SUBSAMPLE_GROUP_SIZE,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Draw inexpensive, independent posterior subsamples for each trajectory.

    Sampling is with replacement so the work and temporary memory scale with the
    requested sample count rather than the (potentially million-particle) cloud.

    Args:
        particles: Posterior PF particles with shape ``[B, Np, D]``.
        num_groups: Number of independently drawn groups per trajectory.
        samples_per_group: Number of draws in each group.
        generator: Optional dedicated generator. Passing one keeps sampling from
            advancing the PF's global random-number stream.

    Returns:
        A tensor with shape ``[B, num_groups, samples_per_group, D]`` on the
        same device and with the same dtype as ``particles``.
    """
    if particles.ndim != 3:
        raise ValueError(
            "PF posterior subsampling expects particles with shape [B, Np, D], "
            f"got {tuple(particles.shape)}."
        )
    if int(num_groups) <= 0:
        raise ValueError(f"num_groups must be positive, got {num_groups}.")
    if int(samples_per_group) <= 0:
        raise ValueError(
            f"samples_per_group must be positive, got {samples_per_group}."
        )

    batch_size, particle_count, _ = particles.shape
    if particle_count <= 0:
        raise ValueError("Cannot subsample an empty PF posterior cloud.")

    sample_indices = torch.randint(
        low=0,
        high=particle_count,
        size=(batch_size, int(num_groups), int(samples_per_group)),
        device=particles.device,
        generator=generator,
    )
    batch_indices = torch.arange(batch_size, device=particles.device).view(-1, 1, 1)
    return particles[batch_indices, sample_indices]

def _compute_pf_subsample_energy_distance_step(
    ens_step: torch.Tensor,
    pf_entry: Dict[str, Any],
    step_idx: int,
    group_idx: int = 0,
    pair_chunk_size: int = 256,
    dataset: Optional[str] = None,
) -> Optional[torch.Tensor]:
    """Compare one ensemble-analysis step with one cached PF sample group.

    ``post_subsamples`` is expected to have layout ``[T-1,B,G,S,D]`` and is
    intentionally allowed to remain on CPU.  Only the selected time/group
    slice is transferred to the ensemble device.  ``None`` means the cache is
    from an older run and has no posterior-subsample key.
    """
    post_subsamples = pf_entry.get("post_subsamples", None)
    if post_subsamples is None:
        return None
    if not torch.is_tensor(post_subsamples) or post_subsamples.ndim != 5:
        raise ValueError(
            "PF cache key 'post_subsamples' must be a tensor with shape "
            f"[T-1,B,G,S,D], got {type(post_subsamples).__name__} "
            f"with shape {getattr(post_subsamples, 'shape', None)}."
        )
    if ens_step.ndim != 3:
        raise ValueError(f"ens_step must have shape [B,N,D], got {tuple(ens_step.shape)}.")
    if not (0 <= int(step_idx) < int(post_subsamples.shape[0])):
        raise IndexError(
            f"PF subsample step {step_idx} is outside [0, {post_subsamples.shape[0]})."
        )
    if not (0 <= int(group_idx) < int(post_subsamples.shape[2])):
        raise IndexError(
            f"PF subsample group {group_idx} is outside [0, {post_subsamples.shape[2]})."
        )
    if int(ens_step.shape[-1]) != int(post_subsamples.shape[-1]):
        raise ValueError(
            "Ensemble and PF subsample state dimensions differ: "
            f"{ens_step.shape[-1]} vs {post_subsamples.shape[-1]}."
        )

    b_use = min(int(ens_step.shape[0]), int(post_subsamples.shape[1]))
    output = torch.full(
        (ens_step.shape[0],),
        float("nan"),
        device=ens_step.device,
        dtype=torch.float32,
    )
    if b_use <= 0:
        return output

    pf_samples_step = post_subsamples[step_idx, :b_use, group_idx]
    pf_samples_step = pf_samples_step.to(
        device=ens_step.device,
        dtype=torch.float32,
        non_blocking=True,
    )
    ens_use = ens_step[:b_use].to(dtype=torch.float32)

    if str(dataset or "").lower() == "doubling1d":
        if ens_use.shape[-1] != 1:
            raise ValueError(
                "doubling1d PF energy distance expects a scalar angle state, "
                f"got D={ens_use.shape[-1]}."
            )

        # The unit-circle chord metric is continuous across the 0/1 seam and
        # keeps the comparison inside an ordinary Euclidean energy distance.

    finite_rows = (
        torch.isfinite(ens_use).all(dim=(1, 2))
        & torch.isfinite(pf_samples_step).all(dim=(1, 2))
    )
    valid_indices = torch.nonzero(finite_rows, as_tuple=False).squeeze(-1)
    if valid_indices.numel() == 0:
        return output

    valid_ens = ens_use.index_select(0, valid_indices)
    valid_pf = pf_samples_step.index_select(0, valid_indices)
    if str(dataset or "").lower() == "doubling1d":
        energy_distance = compute_circle_energy_distance(valid_ens, valid_pf)
    else:
        energy_distance = compute_biased_energy_distance(
            valid_ens, valid_pf, pair_chunk_size=pair_chunk_size,
        )
    energy_distance = energy_distance.to(torch.float32)
    output.index_copy_(0, valid_indices, energy_distance)
    return output

def _resolve_pf_energy_distance_groups(
    cached_pf_data: List[Dict[str, Any]],
    args: Any,
) -> Tuple[int, ...]:
    """Select cached PF subsample groups without changing non-L63 behavior.

    L63 evaluation requires all four saved 1,000-particle groups.  Other
    datasets keep using the single group selected by the existing CLI option.
    An empty tuple means that the loaded cache predates ``post_subsamples``.
    """
    selected_group = int(getattr(args, "pf_energy_distance_subsample_group", 0))
    group_counts = []
    entries_with_subsamples = 0
    for entry_idx, entry in enumerate(cached_pf_data):
        if not isinstance(entry, dict):
            continue
        post_subsamples = entry.get("post_subsamples", None)
        if post_subsamples is None:
            continue
        entries_with_subsamples += 1
        if not torch.is_tensor(post_subsamples) or post_subsamples.ndim != 5:
            raise ValueError(
                "PF cache key 'post_subsamples' must be a tensor with shape "
                f"[T-1,B,G,S,D]; cache entry {entry_idx} has "
                f"{type(post_subsamples).__name__} with shape "
                f"{getattr(post_subsamples, 'shape', None)}."
            )
        group_counts.append(int(post_subsamples.shape[2]))

    if entries_with_subsamples == 0:
        return ()

    dataset = str(getattr(args, "dataset", "")).lower()
    if dataset == "lorenz63":
        if entries_with_subsamples != len(cached_pf_data):
            raise ValueError(
                "L63 PF energy-distance verification requires post_subsamples "
                "in every cached batch entry."
            )
        if min(group_counts) < PF_POST_SUBSAMPLE_NUM_GROUPS:
            raise ValueError(
                "L63 PF energy-distance verification requires four cached "
                f"subsample groups, but the smallest cache entry has {min(group_counts)}."
            )
        return tuple(range(PF_POST_SUBSAMPLE_NUM_GROUPS))

    if selected_group < 0 or selected_group >= min(group_counts):
        raise ValueError(
            f"PF subsample group {selected_group} is unavailable; cached entries "
            f"contain at least {min(group_counts)} group(s)."
        )
    return (selected_group,)

def _compute_pf_subsample_energy_distance_groups_step(
    ens_step: torch.Tensor,
    pf_entry: Dict[str, Any],
    step_idx: int,
    group_indices: Tuple[int, ...],
    pair_chunk_size: int = 256,
    dataset: Optional[str] = None,
) -> Optional[torch.Tensor]:
    """Return per-trajectory energy divergence for each requested PF group.

    The output layout is ``[B,G]``.  Each column is computed independently so
    the four L63 reference groups remain distinct until final aggregation.
    """
    group_values = []
    for group_idx in group_indices:
        values = _compute_pf_subsample_energy_distance_step(
            ens_step=ens_step,
            pf_entry=pf_entry,
            step_idx=step_idx,
            group_idx=group_idx,
            pair_chunk_size=pair_chunk_size,
            dataset=dataset,
        )
        if values is None:
            return None
        group_values.append(values)
    if not group_values:
        return None
    return torch.stack(group_values, dim=1)

def _accumulate_rank_histogram_events_(
    counts_by_traj_dim: torch.Tensor,
    sample_counts_by_traj_dim: torch.Tensor,
    rank_stats: Dict[str, Any],
) -> None:
    """Accumulate compact rank events into one batch-level trajectory histogram."""
    ranks = rank_stats.get('ranks')
    trajectory_indices = rank_stats.get('trajectory_indices')
    if ranks is None or trajectory_indices is None:
        raise KeyError(
            "Rank events are missing; call compute_ensemble_rank_histogram "
            "with return_rank_events=True."
        )

    ranks = ranks.detach().cpu().to(torch.int64)
    trajectory_indices = trajectory_indices.detach().cpu().to(torch.int64).reshape(-1)
    if ranks.ndim != 2 or ranks.shape[0] != trajectory_indices.numel():
        raise ValueError(
            "Rank events must have shapes [K,D] and [K], got "
            f"{tuple(ranks.shape)} and {tuple(trajectory_indices.shape)}"
        )

    B, D, num_bins = counts_by_traj_dim.shape
    if sample_counts_by_traj_dim.shape != (B, D) or ranks.shape[1] != D:
        raise ValueError(
            "Rank accumulator/event shape mismatch: counts="
            f"{tuple(counts_by_traj_dim.shape)}, sample_counts="
            f"{tuple(sample_counts_by_traj_dim.shape)}, ranks={tuple(ranks.shape)}"
        )
    if ranks.numel() == 0:
        return
    if (
        torch.any(trajectory_indices < 0)
        or torch.any(trajectory_indices >= B)
        or torch.any(ranks < 0)
        or torch.any(ranks >= num_bins)
    ):
        raise ValueError("Rank events contain an out-of-range trajectory index or rank.")

    trajectory_grid = trajectory_indices.unsqueeze(1).expand_as(ranks)
    dimension_grid = torch.arange(D, dtype=torch.int64).unsqueeze(0).expand_as(ranks)
    counts_by_traj_dim.index_put_(
        (
            trajectory_grid.reshape(-1),
            dimension_grid.reshape(-1),
            ranks.reshape(-1),
        ),
        torch.ones(ranks.numel(), dtype=counts_by_traj_dim.dtype),
        accumulate=True,
    )
    samples_per_traj = torch.bincount(trajectory_indices, minlength=B)
    sample_counts_by_traj_dim += samples_per_traj.unsqueeze(1).expand(B, D)

def _add_rank_trajectory_summary_metrics(
    final_metrics: Dict[str, Any],
    counts_by_traj_dim_batches: List[torch.Tensor],
    sample_counts_by_traj_dim_batches: List[torch.Tensor],
    valid_B_mask: Optional[torch.Tensor],
) -> None:
    """Attach exact trajectory-level RHVar values and sample statistics.

    Rank counts are accumulated over the complete time axis before this helper
    normalizes each trajectory histogram.  ``valid_B_mask`` is the same mask
    used for the other trajectory-level evaluation metrics, so a trajectory
    that diverged part-way through testing is not included in the reported
    cross-trajectory mean/std.  Its actual partial sample count remains in
    ``rank_total_samples_by_traj`` for diagnostics.
    """
    if not counts_by_traj_dim_batches:
        final_metrics['rank_freq_var_by_traj'] = []
        final_metrics['rank_total_samples_by_traj'] = []
        final_metrics['rank_freq_var_times_samples_by_traj'] = []
        final_metrics['rank_valid_traj_count'] = 0
        final_metrics['mean_rank_freq_var_times_samples'] = float('nan')
        final_metrics['std_rank_freq_var_times_samples'] = float('nan')
        return

    counts_by_traj_dim = torch.cat(counts_by_traj_dim_batches, dim=0)
    sample_counts_by_traj_dim = torch.cat(sample_counts_by_traj_dim_batches, dim=0)
    rank_stats_by_traj = summarize_rank_histogram_counts_by_trajectory(
        counts_by_traj_dim,
        sample_counts_by_traj_dim,
    )

    freq_var_by_traj = rank_stats_by_traj['freq_var_by_traj'].clone()
    total_samples_by_traj = rank_stats_by_traj['total_samples_by_traj'].clone()
    freq_var_times_samples = rank_stats_by_traj['freq_var_times_samples_by_traj'].clone()
    valid_rank_traj_mask = rank_stats_by_traj['valid_traj_mask'].clone()

    if valid_B_mask is not None:
        metric_valid_mask = valid_B_mask.detach().cpu().to(torch.bool).reshape(-1)
        if metric_valid_mask.numel() != valid_rank_traj_mask.numel():
            raise ValueError(
                "Rank trajectory count does not match metric validity mask: "
                f"{valid_rank_traj_mask.numel()} vs {metric_valid_mask.numel()}"
            )
        valid_rank_traj_mask &= metric_valid_mask

    freq_var_by_traj[~valid_rank_traj_mask] = float('nan')
    freq_var_times_samples[~valid_rank_traj_mask] = float('nan')

    final_metrics['rank_freq_var_by_traj'] = freq_var_by_traj.tolist()
    final_metrics['rank_total_samples_by_traj'] = total_samples_by_traj.tolist()
    final_metrics['rank_freq_var_times_samples_by_traj'] = freq_var_times_samples.tolist()
    final_metrics['rank_valid_traj_count'] = int(valid_rank_traj_mask.sum().item())
    valid_weighted_values = freq_var_times_samples[valid_rank_traj_mask]
    if valid_weighted_values.numel() == 0:
        weighted_mean = weighted_std = float('nan')
    elif valid_weighted_values.numel() == 1:
        weighted_mean = float(valid_weighted_values.item())
        weighted_std = float('nan')
    else:
        weighted_mean, weighted_std = get_mean_std(valid_weighted_values)
    final_metrics['mean_rank_freq_var_times_samples'] = weighted_mean
    final_metrics['std_rank_freq_var_times_samples'] = weighted_std

def _add_pf_energy_distance_summary_metrics(
    final_metrics: Dict[str, Any],
    all_results: Dict[str, Any],
    valid_B_mask: Optional[torch.Tensor],
    enabled: bool,
    group_indices: Tuple[int, ...],
) -> None:
    """Summarize PF-subsample energy divergence across trajectories and groups."""
    if not enabled:
        return
    values = all_results.get("pf_energy_distance")
    if not torch.is_tensor(values):
        values = torch.empty((0, len(group_indices)), dtype=torch.float32)
    if values.ndim == 1:
        values = values.unsqueeze(1)
    if values.ndim != 2 or values.shape[1] != len(group_indices):
        raise ValueError(
            "PF energy-distance results must have shape [num_trajectories, num_groups], "
            f"got {tuple(values.shape)} for groups {group_indices}."
        )
    if valid_B_mask is not None:
        mask = valid_B_mask.to(device=values.device, dtype=torch.bool).reshape(-1)
        if mask.numel() != values.shape[0]:
            raise ValueError(
                "PF energy-distance validity mask length does not match trajectories: "
                f"{mask.numel()} vs {values.shape[0]}."
            )
        values = values[mask]

    # Exact trajectory-level FED: each row first averages across all requested
    # PF subsample groups, then the distribution is summarized across rows.
    # Requiring every group to be finite keeps every trajectory on the same
    # estimand and avoids silently averaging different group subsets.
    finite_traj_mask = torch.isfinite(values).all(dim=1)
    trajectory_values = values[finite_traj_mask].mean(dim=1)
    trajectory_count = int(trajectory_values.numel())
    if trajectory_count == 0:
        trajectory_mean = float("nan")
        trajectory_std = float("nan")
    else:
        trajectory_mean = float(trajectory_values.mean().item())
        trajectory_std = (
            float(trajectory_values.std(unbiased=True).item())
            if trajectory_count > 1
            else float("nan")
        )

    group_means = []
    group_stds = []
    group_ses = []
    group_counts = []
    for group_col in range(values.shape[1]):
        finite_values = values[:, group_col]
        finite_values = finite_values[torch.isfinite(finite_values)]
        count = int(finite_values.numel())
        group_counts.append(count)
        if count == 0:
            mean_value = std_value = se_value = float("nan")
        else:
            mean_value = float(finite_values.mean().item())
            std_value = (
                float(finite_values.std(unbiased=True).item()) if count > 1 else float("nan")
            )
            se_value = std_value / math.sqrt(count) if math.isfinite(std_value) else float("nan")
        group_means.append(mean_value)
        group_stds.append(std_value)
        group_ses.append(se_value)

    finite_group_means = torch.tensor(
        [value for value in group_means if math.isfinite(value)], dtype=torch.float64
    )
    num_valid_groups = int(finite_group_means.numel())
    aggregate_mean = (
        float(finite_group_means.mean().item()) if num_valid_groups > 0 else float("nan")
    )
    if len(group_indices) == 1:
        # Preserve the historical single-group meaning for non-L63 datasets.
        aggregate_std = group_stds[0]
        aggregate_se = group_ses[0]
    else:
        aggregate_std = (
            float(finite_group_means.std(unbiased=True).item())
            if num_valid_groups > 1
            else float("nan")
        )
        aggregate_se = (
            aggregate_std / math.sqrt(num_valid_groups)
            if math.isfinite(aggregate_std)
            else float("nan")
        )

    final_metrics["mean_pf_energy_distance"] = aggregate_mean
    final_metrics["std_pf_energy_distance"] = aggregate_std
    final_metrics["se_pf_energy_distance"] = aggregate_se
    final_metrics["mean_pf_energy_distance_traj"] = trajectory_mean
    final_metrics["std_pf_energy_distance_traj"] = trajectory_std
    final_metrics["pf_energy_distance_valid_trajectories"] = trajectory_count
    final_metrics["mean_pf_energy_distance_by_group"] = group_means
    final_metrics["std_pf_energy_distance_by_group"] = group_stds
    final_metrics["se_pf_energy_distance_by_group"] = group_ses
    final_metrics["pf_energy_distance_valid_trajectories_by_group"] = group_counts
    final_metrics["pf_energy_distance_subsample_groups"] = list(group_indices)
    final_metrics["pf_energy_distance_num_groups"] = len(group_indices)
    final_metrics["pf_energy_distance_subsample_group"] = (
        int(group_indices[0]) if len(group_indices) == 1 else None
    )

def _prepare_test_metric_geometry(
    ens_states: torch.Tensor,
    true_states: torch.Tensor,
    geometry: Optional[str] = None,
    dataset: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Represent periodic scalar angles in a seam-free metric space.

    The doubling map state is an angle modulo one.  Its test metrics therefore
    use the ordinary Euclidean metric after embedding ``x`` as
    ``(cos(2*pi*x), sin(2*pi*x))``.  Other datasets keep their original state
    representation.  This helper accepts both step and trajectory tensors as
    long as their final state dimensions match.
    """
    geometry_key = None if geometry is None else str(geometry).strip().lower()
    if geometry_key not in {None, "euclidean", "circle"}:
        raise ValueError(
            f"Unsupported test metric geometry '{geometry}'. "
            "Expected 'euclidean' or 'circle'."
        )

    dataset_key = str(dataset or "").strip().lower()
    use_circle = geometry_key == "circle" or dataset_key == "doubling1d"
    if not use_circle:
        return ens_states, true_states

    if ens_states.shape[-1] != 1 or true_states.shape[-1] != 1:
        raise ValueError(
            "Circle test metrics expect scalar angle states, got ensemble/truth "
            f"dimensions {ens_states.shape[-1]} and {true_states.shape[-1]}."
        )

    return unit_circle_embedding(ens_states), unit_circle_embedding(true_states)

def _energy_score_reference_norm(
    true_states: torch.Tensor,
    dataset: Optional[str] = None,
) -> torch.Tensor:
    """Use the same reference space for ES and its relative normalization."""
    if str(dataset or "").lower() == "doubling1d":
        true_states = unit_circle_embedding(true_states)
    return torch.norm(true_states, p=2, dim=-1)
