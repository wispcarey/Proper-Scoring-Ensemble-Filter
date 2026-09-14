import argparse
import csv
import math
import torch
import sys
import os
import datetime

from .dataset_info import DATASET_INFO

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from psef.filters.localization import pairwise_distances


class PSEFArguments(argparse.Namespace):
    """Keep the two training-accumulation flags synchronized."""

    @property
    def no_running_loss(self):
        return not self.running_loss

    @no_running_loss.setter
    def no_running_loss(self, value):
        self.running_loss = not bool(value)


def _normalize_method_name(value):
    if value.lower() in {
        "linear_unc", "linear_uncertainty", "linear_sampling_error",
        "inherent_uncertainty", "sampling_error",
    }:
        return "linear_sampling_error"
    return value


def parse_obs_inds(value):
    """
    Parses a comma-separated string into a torch.Tensor, or returns 'default'.
    Input: str (e.g., "0,2,4" or "default")
    Output: torch.Tensor or "default"
    """
    if value == "default":
        return "default"
    try:
        return torch.tensor([int(x) for x in value.split(',')])
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid value for obs_inds: {value}")

def float_or_random(value):
    try:
        return float(value)
    except ValueError:
        if value == "random":
            return value
        raise argparse.ArgumentTypeError(f"Invalid value for dt: {value}")

def float_or_str(value):
    try:
        return float(value)
    except ValueError:
        return value

def float_or_default(value):
    try:
        return float(value)
    except ValueError:
        if value in ["default", "default_ft", "default_finetune"]:
            return value
        raise argparse.ArgumentTypeError(f"Invalid value: {value}")

def float_or_none_or_default(value):
    """Custom type for argparse that accepts a float, 'none', or 'default'."""
    if isinstance(value, str):
        if value.lower() == 'none':
            return None
        if value.lower() == 'default':
            return 'default'
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid value: {value}. Must be a float, 'none', or 'default'.")

def int_or_default(value):
    try:
        return int(value)
    except ValueError:
        if value == "default":
            return "default"
        raise argparse.ArgumentTypeError(f"Invalid value: {value}")

def int_or_none_or_default(value):
    if isinstance(value, str):
        lower_val = value.lower()
        if lower_val == "none":
            return None
        if lower_val == "default":
            return "default"
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid value: {value}")

def int_or_none(value):
    if isinstance(value, str) and value.lower() == "none":
        return None
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Invalid value: {value}")

def parse_test_plot_index(value):
    """
    Parse test plot trajectory selection:
    - "adaptive" -> "adaptive" (adaptive selection)
    - "0"        -> [0]
    - "0,1"      -> [0, 1]
    """
    sval = str(value).strip().lower()
    if sval == "adaptive":
        return "adaptive"

    raw_items = [item.strip() for item in str(value).split(",") if item.strip() != ""]
    if len(raw_items) == 0:
        raise argparse.ArgumentTypeError(
            f"Invalid --test_plot_index value: '{value}'. Use 'adaptive' or comma-separated non-negative integers."
        )

    indices = []
    for item in raw_items:
        try:
            idx = int(item)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"Invalid --test_plot_index item '{item}'. Use 'adaptive' or comma-separated non-negative integers."
            )
        if idx < 0:
            raise argparse.ArgumentTypeError(
                f"Invalid --test_plot_index item '{item}'. Indices must be non-negative."
            )
        indices.append(idx)

    return indices


def parse_snapshot_steps(value):
    """
    Parse snapshot-step specification.

    Supported forms:
    - "none" / "" -> None
    - "100,200,300" -> [100, 200, 300]
    - "1:2:500" -> [1, 3, 5, ..., 499] (inclusive upper bound when hit exactly)
    - Mixed: "100,1:2:200,350"
    """
    if value is None:
        return None
    sval = str(value).strip().lower()
    if sval in {"", "none", "null"}:
        return None

    out = []
    tokens = [tok.strip() for tok in str(value).split(",") if tok.strip() != ""]
    if len(tokens) == 0:
        return None

    for tok in tokens:
        if ":" in tok:
            parts = tok.split(":")
            if len(parts) != 3:
                raise argparse.ArgumentTypeError(
                    f"Invalid snapshot range '{tok}'. Use start:step:end, e.g. 1:2:500."
                )
            try:
                start = int(parts[0].strip())
                step = int(parts[1].strip())
                end = int(parts[2].strip())
            except ValueError:
                raise argparse.ArgumentTypeError(
                    f"Invalid snapshot range '{tok}'. start/step/end must be integers."
                )
            if step == 0:
                raise argparse.ArgumentTypeError(
                    f"Invalid snapshot range '{tok}'. step must be non-zero."
                )
            if step > 0:
                if start > end:
                    raise argparse.ArgumentTypeError(
                        f"Invalid snapshot range '{tok}'. For positive step, start must be <= end."
                    )
                vals = list(range(start, end + 1, step))
            else:
                if start < end:
                    raise argparse.ArgumentTypeError(
                        f"Invalid snapshot range '{tok}'. For negative step, start must be >= end."
                    )
                vals = list(range(start, end - 1, step))
            out.extend(vals)
        else:
            try:
                out.append(int(tok))
            except ValueError:
                raise argparse.ArgumentTypeError(
                    f"Invalid snapshot step '{tok}'. Use integer, comma-list, or start:step:end."
                )

    # De-duplicate while preserving order.
    dedup = []
    for v in out:
        if v not in dedup:
            dedup.append(v)
    return dedup if len(dedup) > 0 else None


def _parse_csv_float(value):
    if value is None:
        return None
    sval = str(value).strip()
    if sval == "" or sval.lower() in {"nan", "none", "-"}:
        return None
    try:
        return float(sval)
    except ValueError:
        return None


def _load_default_snr_row(dataset, csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"--adaptive_sigma_y is enabled but CSV file was not found: {csv_path}. "
            "Please generate it first with scripts/print_default_snr_table.py."
        )

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if str(row.get("dataset", "")).strip() == dataset:
                return row

    raise ValueError(
        f"--adaptive_sigma_y is enabled but dataset '{dataset}' was not found in {csv_path}."
    )


def _apply_adaptive_sigma_y_if_needed(args, dataset_config):
    if not getattr(args, "adaptive_sigma_y", False):
        return

    if args.sigma_y is None:
        raise ValueError("--adaptive_sigma_y requires a finite sigma_y value (not None).")

    sigma_y_input = float(args.sigma_y)
    if sigma_y_input <= 0:
        raise ValueError("--adaptive_sigma_y requires sigma_y > 0.")

    csv_path = os.path.join("save", "default_snr", "default_snr.csv")
    row = _load_default_snr_row(dataset=args.dataset, csv_path=csv_path)

    sigma_y_default = _parse_csv_float(row.get("sigma_y_default"))
    snr_default_ref = _parse_csv_float(row.get("default"))
    if sigma_y_default is None or snr_default_ref is None:
        raise ValueError(
            f"Dataset '{args.dataset}' in {csv_path} must contain numeric values for "
            "'sigma_y_default' and 'default'."
        )

    if sigma_y_default <= 0 or snr_default_ref <= 0:
        raise ValueError(
            f"Dataset '{args.dataset}' in {csv_path} must have positive 'sigma_y_default' and 'default'."
        )

    snr_default_at_input_sigma = snr_default_ref * (sigma_y_default ** 2) / (sigma_y_input ** 2)
    if snr_default_at_input_sigma <= 0:
        raise ValueError("Computed target default SNR is non-positive; cannot adapt sigma_y.")

    dataset_default_obs_fn = (dataset_config.get("obs_fn", "identity") or "identity").lower()
    if args.obs_fn == dataset_default_obs_fn:
        obs_key = "default"
    else:
        obs_key = args.obs_fn

    snr_obs_ref = _parse_csv_float(row.get(obs_key))
    if snr_obs_ref is None:
        raise ValueError(
            f"--adaptive_sigma_y cannot be used: obs_fn='{args.obs_fn}' is not available for dataset "
            f"'{args.dataset}' in {csv_path} (missing column/value '{obs_key}')."
        )
    if snr_obs_ref <= 0:
        raise ValueError(
            f"--adaptive_sigma_y cannot be used: reference SNR for obs_fn='{args.obs_fn}' is non-positive."
        )

    adapted_sigma_y = sigma_y_default * math.sqrt(snr_obs_ref / snr_default_at_input_sigma)
    if not math.isfinite(adapted_sigma_y) or adapted_sigma_y <= 0:
        raise ValueError("Failed to compute a valid adapted sigma_y.")

    # Truncate (not round) to 2 decimal places.
    adapted_sigma_y = math.trunc(adapted_sigma_y * 100.0) / 100.0
    if adapted_sigma_y <= 0:
        raise ValueError("Adapted sigma_y becomes non-positive after truncation to 2 decimals.")

    args.sigma_y = float(adapted_sigma_y)
    if not math.isclose(args.sigma_y, sigma_y_input, rel_tol=0.0, abs_tol=1e-12):
        print(
            f"[INFO] adaptive_sigma_y updated sigma_y: dataset={args.dataset}, obs_fn={args.obs_fn}, "
            f"input_sigma_y={sigma_y_input:.6f}, adapted_sigma_y={args.sigma_y:.6f}"
        )


def get_parameters(extra_arg_adder=None):
    parser = argparse.ArgumentParser()
    # dataset setting
    parser.add_argument('--dataset', type=str, default='lorenz96',
                        choices=['lorenz63', 'lorenz96', 'linear', 'doubling1d'],
                        help='Dataset name')
    parser.add_argument('--num_loader_workers', type=int, default=16,
                        help='number of workers for the data loader')
    parser.add_argument('--N', type=int, default=20,
                        help='Number of ensemble sample')
    parser.add_argument('--train_steps', type=int_or_default, default="default",
                        help='Training time steps')
    parser.add_argument('--train_traj_num', type=int_or_default, default="default",
                        help='Number of training trajectories')
    parser.add_argument('--test_steps', type=int_or_default, default="default",
                        help='Testing time steps')
    parser.add_argument('--test_traj_num', type=int_or_default, default="default",
                        help='Number of testing trajectories')
    parser.add_argument('--valid_steps', type=int, default=0,
                        help='Validation time steps')
    parser.add_argument('--burn_steps', type=int, default=1000, help='Test time steps')
    parser.add_argument('--dt', type=float_or_default, default="default", help='Time stepsize')
    parser.add_argument('--dt_iter', type=int_or_default, default="default",
                        help='Separate dt into multiple steps of rk4 forward')
    parser.add_argument('--overlap_rate', type=float, default=0.75,
                        help='Overlap rate when segmenting learning trajectories')
    parser.add_argument('--new_data', action='store_false',
                        help='do not use the check_dist option when generating training data')
    parser.add_argument('--sigma_ens', type=float_or_none_or_default, default="default",
                        help='std of initial ensemble samples (can be float, "none", or "default")')
    parser.add_argument(
        '--test_init_mode', '--test_init_shift',
        dest='test_init_mode',
        type=str,
        default='standard',
        choices=['standard', 'random'],
        help=(
            'Test-only initial ensemble distribution. standard uses '
            'N(v0, sigma_ens^2 I); random uses a seed-fixed, per-trajectory '
            'and per-dimension mean offset and std multiplier plan.'
        ),
    )
    parser.add_argument(
        '--test_init_seed',
        type=int_or_none,
        default=None,
        help=(
            'Dedicated test-initialization seed. Random mode defaults to the fixed '
            'seed 42; standard preserves the legacy global RNG unless explicitly set.'
        ),
    )
    parser.add_argument('--test_init_random_mean_offset_low', type=float, default=-3.0,
                        help='Lower bound of each trajectory/dimension mean offset.')
    parser.add_argument('--test_init_random_mean_offset_high', type=float, default=3.0,
                        help='Upper bound of each trajectory/dimension mean offset.')
    parser.add_argument('--test_init_random_std_multiplier_low', type=float, default=1.0,
                        help='Lower bound of each trajectory/dimension multiplier applied to sigma_ens.')
    parser.add_argument('--test_init_random_std_multiplier_high', type=float, default=3.0,
                        help='Upper bound of each trajectory/dimension multiplier applied to sigma_ens.')
    parser.add_argument('--sigma_v', type=float_or_none_or_default, default="default",
                        help='noise std in the latent process (can be float or "none")')
    parser.add_argument('--sigma_y', type=float_or_none_or_default, default="default",
                        help='noise std in the observation (can be float or "none")')
    parser.add_argument('--dim', type=int_or_default, default="default",
                        help='System dimension (overrides dataset default)')
    parser.add_argument('--obs_dim', type=int_or_default, default="default",
                        help='Observation dimension (overrides dataset default)')
    parser.add_argument('--obs_inds', type=parse_obs_inds, default="default",
                        help='Observation indices, comma separated e.g., "0,2,4" (overrides dataset default)')
    parser.add_argument('--obs_fn', type=str, default='default',
                        choices=['default', 'identity', 'cos2pi', 'square', 'arctan', 'linear'],
                        help='Post-function g(.) in y = g(Px), where P selects args.obs_inds.')
    parser.add_argument('--obs_fn_out_dim', type=int_or_none_or_default, default='default',
                        help='Output dimension of the linear observation post-function.')
    parser.add_argument('--obs_fn_seed', type=int, default=None,
                        help='Random seed for observation post-function parameters (e.g., random linear projection).')
    parser.add_argument('--adaptive_sigma_y', action='store_true',
                        help='Adapt sigma_y using save/default_snr/default_snr.csv to match default-SNR across obs_fn.')

    # loss function
    parser.add_argument('--ignore_first', type=int, default=0,
                        help='number of first steps ignored in calculating the loss in each training traj')
    parser.add_argument('--loss_type', type=str, default='nl2',
                        choices=['es', 'es_unbiased', 'l2', 'nl2'],
                        help='One training objective: es, es_unbiased, l2, or nl2.')
    parser.add_argument('--es_p', type=float, default=1, choices=[1.0],
                        help='Energy-score exponent used by the paper (1).')

    # training setting
    parser.add_argument('--cp_load_path', type=str, default="no",
                        help='checkpoint load path. "no" for training from scratch')
    parser.add_argument('--epochs', type=int, default=1000,
                        help='training epochs')
    parser.add_argument('--hidden_dim', type=int_or_default, default="default",
                        help='Hidden dimension of the NN')
    parser.add_argument('--batch_size', type=int_or_default, default="default",
                        help='training batch size')
    parser.add_argument('--test_batch_size', type=int_or_default, default="default",
                        help='test batch size')
    parser.add_argument('--detach_steps', type=int, default=5,
                        help='Truncated-backpropagation window in time steps '
                             '(0 disables truncation; 1 detaches after every analysis).')
    parser.add_argument('--no_running_loss', dest='running_loss', action='store_false',
                        help='Compute the posterior training loss once over each batch of trajectories '
                             '(default).')
    parser.add_argument('--running_loss', dest='running_loss', action='store_true',
                        help='Accumulate the same posterior objective over time steps, then take '
                             'one backward pass per batch.')
    parser.set_defaults(running_loss=False)
    parser.add_argument('--no_localization', action='store_true',
                        help='do not apply localization')
    parser.add_argument('--st_output_dim', type=int, default=64,
                        help='dimension of set transformer output')
    parser.add_argument('--st_num_seeds', type=int, default=16,
                        help='number of seeds in PMA layer')
    parser.add_argument('--st_type', type=str, default='joint', choices=['joint'],
                        help='Encode the joint state-observation ensemble used by the paper.')
    parser.add_argument('--unfreeze_WQ', action='store_true',
                        help='unfreeze Q weights in the PMA layer')
    parser.add_argument('--loc_max_val', type=float, default=2,
                        help='max value of the localization weights')
    parser.add_argument('--mlp_y_type', type=str, default='obs', choices=['obs'],
                        help='Use the realized observation in the learned analysis update.')
    parser.add_argument('--correction_init', type=str, default='zero_output', choices=['zero_output', 'default'],
                        help='Initialization for correction/residual MLP outputs.')
    parser.add_argument('--infl_init', type=str, default='zero_output', choices=['zero_output', 'default'],
                        help='Initialization for inflation MLP outputs.')
    parser.add_argument('--localization_init', type=str, default='large_output', choices=['large_output', 'default'],
                        help='Initialization for localization MLP logits. large_output uses a fixed logit of 8.')


    # output setting
    parser.add_argument('--print_batch', type=float_or_str, default="auto",
                        help='Number of batchs to print out the results')
    parser.add_argument('--save_epoch', type=int, default=25,
                        help='Number of epoch between save and test')
    parser.add_argument('--trail', type=str, default="",
                        help='trail name')

    # optimization setting
    parser.add_argument('--learning_rate', type=float_or_default, default='default',
                        help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=0,
                        help='weight decay')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='momentum')
    parser.add_argument('--adjust_lr', action='store_true',
                        help='adjusting learning rate')
    parser.set_defaults(adjust_lr=True) ### default adjust lr
    parser.add_argument('--lr_decay_epochs', type=str, default='200,300,400',
                        help='where to decay lr, can be a list')
    parser.add_argument('--lr_decay_rate', type=float, default=0.5,
                        help='decay rate for learning rate')
    parser.add_argument('--warm_up', action='store_true',
                        help='adjusting learning rate')
    # parser.set_defaults(warm_up=True) ### default warm up
    parser.add_argument('--warm_up_rate', type=float, default=1.02,
                        help='warm-up rate')
    parser.add_argument('--warm_up_epochs', type=int, default=50,
                        help='number of epochs in the beginning to warm up the learning rate')
    parser.add_argument('--SGD', action='store_true',
                        help='use SGD optimizer, otherwise use Adam')
    parser.add_argument('--precision', type=str, default='fp32', choices=['fp32', 'bf16', 'fp16'],
                        help='Training precision. fp32 is default (no precision loss). bf16/fp16 enable mixed precision on CUDA.')

    # test settings
    parser.add_argument('--streaming_metrics', action='store_true',
                        help='Reduce evaluation memory by accumulating diagnostics one time step at a time; '
                             'this does not change training. If neither evaluation flag is supplied, '
                             'follow --running_loss/--no_running_loss for compatibility.')
    parser.add_argument('--no_streaming_metrics', dest='streaming_metrics', action='store_false',
                        help='Compute evaluation diagnostics from whole trajectories without changing training.')
    parser.set_defaults(streaming_metrics=None)
    # PF-related settings (kept together)
    parser.add_argument('--pf_verification', action='store_true',
                        help='Use particle filter to approximate true filtering distribution')
    parser.add_argument('--pf_verification_seed', type=int_or_none, default=42,
                        help="PF cache seed used only for --pf_verification. Use 'none' to load the averaged PF cache.")
    parser.add_argument('--allow_legacy_pf_cache', action='store_true',
                        help='Explicitly reproduce archived PF references that lack weight-version metadata. '
                             'These references are not certified to use the corrected BPF weights.')
    parser.add_argument('--pf_energy_distance_subsample_group', type=int, default=0, choices=range(4),
                        help='Saved PF posterior subsample group used for energy-distance verification '
                             '(0 is the first group); L63 always evaluates all four saved groups.')
    parser.add_argument('--pf_N', type=int, default=1000,
                        help='Number of particles for PF')
    parser.add_argument('--pf_save_figure', action='store_true',
                        help='Save PF visualization')
    parser.add_argument('--pf_skip_existing', action='store_true',
                        help='When generating PF results, reuse an existing matching cache instead of overwriting it.')
    parser.add_argument('--sigma_reg', type=float_or_none_or_default, default=None,
                        choices=[None, 0.0],
                        help='Compatibility setting for the paper BPF without resampling jitter (None or 0).')
    parser.add_argument('--pf_num_quantiles', type=int, default=257,
                        help='Number of quantile points saved for PF marginal summaries')
    parser.add_argument('--pf_range_q_lo', type=float, default=0.01,
                        help='Lower quantile used for PF range summary')
    parser.add_argument('--pf_range_q_hi', type=float, default=0.99,
                        help='Upper quantile used for PF range summary')
    parser.add_argument('--pf_range_pad_int', type=int, default=5,
                        help='Integer padding added to floor/ceil PF quantile ranges')
    parser.add_argument('--pf_contour_grid_bins', type=int, default=200,
                        help='Grid bins per axis for PF 2D contour density plots')

    parser.add_argument('--save_test_figures', action='store_true',
                        help='save visualization figures during test/evaluation')
    parser.add_argument('--test_figure_subdir', type=str, default='figures',
                        help="Subdirectory inserted under the original test/eval figure directory. Default is 'figures'. Use empty string to keep the current save-path behavior.")
    parser.add_argument('--legend_in_figure', action='store_true',
                        help='Keep legend/title/x-y labels inside each figure. '
                             'If not set, figures omit them and save standalone legends.')
    parser.add_argument('--test_plot_index', type=parse_test_plot_index, default='0',
                        help="Global trajectory index selection for test/PF plotting: e.g. '0', '0,1', or 'adaptive'.")
    parser.add_argument('--test_snapshot_steps', type=parse_snapshot_steps, default=None,
                        help="Snapshot steps for slice figures. Supports '100,200,300' and '1:2:500'.")
    parser.add_argument('--test_snapshot_start_step', type=int_or_default, default='default',
                        help='Start step for dataset-default snapshot plotting when --test_snapshot_steps is not provided.')
    parser.add_argument('--test_snapshot_interval', type=int_or_default, default='default',
                        help='Step interval for dataset-default snapshot plotting when --test_snapshot_steps is not provided.')
    parser.add_argument('--test_snapshot_end_step', type=int_or_none, default=None,
                        help='Optional inclusive end step for snapshot plotting when --test_snapshot_steps is not provided.')
    parser.add_argument('--rank_projection_seed', type=int_or_none_or_default, default=None,
                        help='Seed for random tie-breaking in rank evaluation (None => fallback to --seed).')
    parser.add_argument('--rank_tie_break', type=str, default='random', choices=['random', 'midpoint'],
                        help='Tie handling in component-wise rank: random (recommended) or midpoint.')
    parser.add_argument('--disable_tqdm', action='store_true',
                        help='Disable tqdm progress bars. Useful for parallel runs and cleaner logs.')

    # grid search settings
    parser.add_argument('--grid_search_cpu_workers', type=int, default=32,
                        help='Number of CPU worker processes used by benchmark grid search when --device cpu.')
    parser.add_argument('--grid_search_num_seeds', type=int, default=4,
                        help='Number of random seeds averaged for each benchmark grid-search parameter pair. '
                             'Seeds are generated as base --seed, --seed+1, ... and do not affect --pf_verification_seed.')
    parser.add_argument('--grid_search_overwrite', action='store_true',
                        help='Re-run benchmark grid search even if an identical setting_id already exists, '
                             'overwriting the previous .pt result and CSV row.')
    parser.add_argument('--grid_search_skip_final_plot', action='store_true',
                        help='Skip the post-search full evaluation used only to create plots.')
    parser.add_argument(
        '--benchmark_reuse_pf_tuning',
        action='store_true',
        help=(
            'In evaluate_benchmark.py, load inflation/localization tuned by the '
            'existing PF-based grid search even when this evaluation does not '
            'enable PF verification metrics.'
        ),
    )
    parser.add_argument(
        '--benchmark_reuse_res1_tuning',
        action='store_true',
        help=(
            'In evaluate_benchmark.py, load inflation/localization/regularization '
            'from a RES1-tuned row even when this evaluation enables PF '
            'verification metrics.'
        ),
    )
    parser.add_argument(
        '--benchmark_strict_tuning_lookup',
        action='store_true',
        help='Fail evaluation instead of falling back when a torch-grid tuning row is missing.',
    )
    parser.add_argument(
        '--benchmark_use_default_parameters',
        action='store_true',
        help=(
            'In evaluate_benchmark.py, skip benchmark CSV lookup and use the '
            'untuned defaults: inflation 1.0 and no localization. This does '
            'not change method-specific parameters such as stochastic-map ridge.'
        ),
    )
    parser.add_argument('--benchmark_tuning_pf_N', type=int, default=1000000,
                        help='PF particle count encoded by the grid-search row to reuse.')
    parser.add_argument('--benchmark_tuning_pf_seed', type=int_or_none, default=42,
                        help='PF verification seed encoded by the grid-search row to reuse.')
    parser.add_argument('--benchmark_tuning_seed', type=int_or_none, default=42,
                        help='Base evaluation seed encoded by the grid-search row to reuse.')
    parser.add_argument('--benchmark_output_dir', type=str, default=None,
                        help='Optional directory for benchmark result records and logs.')


    # others
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda','cpu'],
                        help='device')
    parser.add_argument('--seed', type=str, default=None, help='Random Seed')
    parser.add_argument('--test_rounds', type=int, default=1, help='Number of test rounds when selecting --test_only')
    parser.add_argument('--GPU_memory', type=int, default=16, help='GPU memory in GB')
    parser.add_argument('--normal_output', action='store_true', help='Just print the output without redirecting to a .txt file')
    parser.add_argument('--suffix', type=str, default="", help='save folder suffix')

    # version setting
    parser.add_argument('--v', type=_normalize_method_name, default='EtE-LRes',
                        choices=['EtE-LRes', 'CorrTerms', 'EnKF', 'ESRF', 'LETKF',
                                 'BPF', 'iEnKS-PertObs', 'iEnKS-Sqrt', 'StochasticMap',
                                 'linear_sampling_error'],
                        help='Learned architecture or benchmark filter from the paper.')
    parser.add_argument(
        '--stochastic_map_order',
        type=int,
        choices=(2,),
        default=2,
        help=(
            'Separable order-2 parameterization used by the paper StochasticMap filter. '
            'This setting is ignored by other methods.'
        ),
    )
    parser.add_argument(
        '--stochastic_map_regularization',
        type=float,
        default=0.0,
        help=(
            'Non-negative ridge regularization used when fitting the StochasticMap '
            'filter. The paper tunes this for Lorenz systems and uses 0 for doubling; this '
            'setting is ignored by other methods.'
        ),
    )
    parser.add_argument(
        '--stochastic_map_width_scale',
        type=float,
        default=2.0,
        help=(
            'Positive RBF width scaling used by the StochasticMap filter. The '
            'paper fixes this to 2 after a sensitivity check; this setting is '
            'ignored by other methods.'
        ),
    )
    parser.add_argument(
        '--stochastic_map_newton_iterations',
        type=int,
        default=30,
        help=(
            'Maximum projected-Newton iterations for each StochasticMap '
            'diagonal fit. This setting is ignored by other methods.'
        ),
    )

    if callable(extra_arg_adder):
        extra_arg_adder(parser)

    args = parser.parse_args(namespace=PSEFArguments())
    if args.streaming_metrics is None:
        args.streaming_metrics = args.running_loss
    # Existing Python callers expect a singleton list; argparse still accepts
    # exactly one of the four objectives and rejects composite loss syntax.
    args.loss_type = [args.loss_type]

    if args.detach_steps < 0:
        parser.error('--detach_steps must be non-negative (0 disables truncation).')
    if args.grid_search_cpu_workers < 1:
        raise ValueError("--grid_search_cpu_workers must be >= 1.")
    if args.grid_search_num_seeds < 1:
        raise ValueError("--grid_search_num_seeds must be >= 1.")
    if (
        not math.isfinite(args.stochastic_map_regularization)
        or args.stochastic_map_regularization < 0.0
    ):
        raise ValueError("--stochastic_map_regularization must be finite and >= 0.")
    if (
        not math.isfinite(args.stochastic_map_width_scale)
        or args.stochastic_map_width_scale <= 0.0
    ):
        raise ValueError("--stochastic_map_width_scale must be finite and > 0.")
    if args.stochastic_map_newton_iterations < 1:
        raise ValueError("--stochastic_map_newton_iterations must be >= 1.")
    if args.benchmark_tuning_pf_N < 1:
        raise ValueError("--benchmark_tuning_pf_N must be >= 1.")
    if args.benchmark_reuse_pf_tuning and args.benchmark_reuse_res1_tuning:
        raise ValueError(
            "--benchmark_reuse_pf_tuning and --benchmark_reuse_res1_tuning "
            "are mutually exclusive."
        )
    if args.benchmark_use_default_parameters and (
        args.benchmark_reuse_pf_tuning
        or args.benchmark_reuse_res1_tuning
        or args.benchmark_strict_tuning_lookup
    ):
        raise ValueError(
            "--benchmark_use_default_parameters cannot be combined with "
            "benchmark tuning-reuse or strict-lookup flags."
        )
    if args.benchmark_tuning_pf_seed is not None and args.benchmark_tuning_pf_seed < 0:
        raise ValueError("--benchmark_tuning_pf_seed must be non-negative or 'none'.")
    if args.benchmark_tuning_seed is not None and args.benchmark_tuning_seed < 0:
        raise ValueError("--benchmark_tuning_seed must be non-negative or 'none'.")
    if args.test_init_seed is not None and args.test_init_seed < 0:
        raise ValueError("--test_init_seed must be non-negative or 'none'.")
    if not (
        math.isfinite(args.test_init_random_mean_offset_low)
        and math.isfinite(args.test_init_random_mean_offset_high)
        and args.test_init_random_mean_offset_low < args.test_init_random_mean_offset_high
    ):
        raise ValueError(
            "--test_init_random_mean_offset_low/high must be finite with low < high."
        )
    if not (
        math.isfinite(args.test_init_random_std_multiplier_low)
        and math.isfinite(args.test_init_random_std_multiplier_high)
        and 0 < args.test_init_random_std_multiplier_low < args.test_init_random_std_multiplier_high
    ):
        raise ValueError(
            "--test_init_random_std_multiplier_low/high must be finite with 0 < low < high."
        )

    if not isinstance(args.test_plot_index, (list, tuple)):
        args.test_plot_index = parse_test_plot_index(args.test_plot_index)

    # iterations = args.lr_decay_epochs.split(',')
    # args.lr_decay_epochs = list([])
    # for it in iterations:
    # 	args.lr_decay_epochs.append(int(it))

    if not args.warm_up:
        args.warm_up_rate = 1
        args.warm_up_epochs = 1

    if not args.adjust_lr:
        args.lr_decay_epochs = "0"
        args.lr_decay_rate = 1

    dataset_config = DATASET_INFO.get(args.dataset, {})
    if args.dataset in {"doubling1d", "lorenz63"}:
        if not args.no_localization:
            print(f"[INFO] Forcing --no_localization for dataset={args.dataset}.")
        args.no_localization = True
    if args.dt == 'default':
        args.dt = dataset_config.get('dt')

    if args.dt_iter == 'default':
        args.dt_iter = dataset_config.get('dt_iter')

    if args.test_steps == 'default':
        args.test_steps = dataset_config.get('test_steps')

    if args.test_snapshot_start_step == 'default':
        args.test_snapshot_start_step = dataset_config.get('test_plot_start_step', 100)

    if args.test_snapshot_interval == 'default':
        args.test_snapshot_interval = dataset_config.get('test_plot_step_interval', 100)

    if args.test_traj_num == 'default':
        args.test_traj_num = dataset_config.get('test_traj_num')

    if args.test_snapshot_start_step is not None and int(args.test_snapshot_start_step) < 1:
        raise ValueError("--test_snapshot_start_step must be >= 1.")
    if args.test_snapshot_interval is not None and int(args.test_snapshot_interval) < 1:
        raise ValueError("--test_snapshot_interval must be >= 1.")
    if args.test_snapshot_end_step is not None and int(args.test_snapshot_end_step) < 1:
        raise ValueError("--test_snapshot_end_step must be >= 1.")

    if args.train_steps == 'default':
        args.train_steps = dataset_config.get('train_steps')

    if args.train_traj_num == 'default':
        args.train_traj_num = dataset_config.get('train_traj_num')

    if args.hidden_dim == 'default':
        args.hidden_dim = dataset_config.get('hidden_dim')

    if args.learning_rate == 'default':
        args.learning_rate = dataset_config.get('learning_rate')
    elif args.learning_rate in ['default_ft', 'default_finetune']:
        base_learning_rate = dataset_config.get('learning_rate')
        args.learning_rate = dataset_config.get('finetune_learning_rate', base_learning_rate / 10)

    if args.batch_size == 'default':
        ori_batch_size = dataset_config.get('batch_size')
        args.batch_size = ori_batch_size
    else:
        ori_batch_size = args.batch_size

    if args.test_batch_size == 'default':
        args.test_batch_size = args.test_traj_num

    if args.sigma_ens == 'default':
        args.sigma_ens = dataset_config.get('sigma_ens')

    if args.sigma_v == 'default':
        args.sigma_v = dataset_config.get('sigma_v')

    if args.sigma_y == 'default':
        args.sigma_y = dataset_config.get('sigma_y')

    if args.dim == 'default':
        args.ori_dim = dataset_config.get('dim')
    else:
        args.ori_dim = args.dim

    if args.obs_dim == 'default':
        args.obs_dim = dataset_config.get('obs_dim')

    if isinstance(args.obs_inds, str) and args.obs_inds == 'default':
        if args.dataset == 'linear':
            args.obs_inds = torch.arange(0, args.ori_dim, 2)
        else:
            args.obs_inds = dataset_config.get('obs_inds')

    if args.obs_inds is not None:
        args.obs_inds = torch.as_tensor(args.obs_inds, dtype=torch.long)
        if torch.any(args.obs_inds < 0) or torch.any(args.obs_inds >= args.ori_dim):
            raise ValueError(f"obs_inds must be within [0, {args.ori_dim - 1}].")

    # Observation function settings:
    # y = g(Px), where P chooses obs_inds and g is selected by obs_fn.
    if args.obs_fn == 'default':
        args.obs_fn = dataset_config.get('obs_fn', 'identity')
    args.obs_fn = (args.obs_fn or 'identity').lower()

    base_obs_dim = int(len(args.obs_inds)) if args.obs_inds is not None else int(args.obs_dim)
    if args.obs_fn_out_dim == 'default':
        args.obs_fn_out_dim = None
    if args.obs_fn in ['identity', 'cos2pi', 'square', 'arctan']:
        args.obs_dim = base_obs_dim
    elif args.obs_fn in ['linear']:
        target_obs_dim = args.obs_fn_out_dim if args.obs_fn_out_dim is not None else args.obs_dim
        if target_obs_dim in [None, 'default']:
            raise ValueError(f"obs_fn={args.obs_fn} requires --obs_fn_out_dim or --obs_dim.")
        args.obs_dim = int(target_obs_dim)
    else:
        raise ValueError(f"Unsupported obs_fn: {args.obs_fn}")


    _apply_adaptive_sigma_y_if_needed(args, dataset_config)

    args.obs_has_direct_locs = (
        args.obs_fn in ['identity', 'cos2pi', 'square', 'arctan']
        and args.obs_inds is not None
        and int(args.obs_dim) == int(len(args.obs_inds))
    )
    args.obs_coord_inds = args.obs_inds if args.obs_has_direct_locs else None

    args.clamp = dataset_config.get('clamp')

    if args.device == 'cuda':
        args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
        print(f"Detected {torch.cuda.device_count()} GPUs")
        if num_gpus > 1:
            args.use_data_parallel = True
            args.batch_size = args.batch_size * num_gpus
            print(f"Use DataParallel. Adjusted Batch Size: {args.batch_size}")
        else:
            args.use_data_parallel = False
            print(f"Do not Use DataParallel")
    else:
        args.device = torch.device("cpu")
        print("Use CPU")
        args.use_data_parallel = False

    print(f"[INFO] Precision mode: {args.precision}")


    if args.GPU_memory != 16 and args.batch_size is not None:
        args.batch_size = args.batch_size * int(args.GPU_memory / 16)

    if args.print_batch == "auto" and args.train_traj_num is not None and args.batch_size is not None and args.batch_size > 0:
        args.print_batch = math.ceil(args.train_traj_num / args.batch_size)

    if args.adjust_lr:
        print("[INFO] Learning rate adjustment is ENABLED.")

    if args.warm_up:
        print("[INFO] Warm-up is ENABLED.")

    if ori_batch_size != args.batch_size and all(isinstance(v, (int, float)) for v in [args.learning_rate, args.batch_size, ori_batch_size]):
        args.learning_rate = args.learning_rate * (args.batch_size / ori_batch_size) ** 0.5

    print("Apply an ST on the joint distribution of ensemble state data and observation data.")
    args.input_dim = args.ori_dim + 2 * args.obs_dim + args.st_output_dim * 2
    args.local_input_dim = args.st_output_dim * 2

    # localization
    if args.ori_dim is not None and args.obs_coord_inds is not None:
        full_inds = torch.arange(0, args.ori_dim)
        Lvy = pairwise_distances(full_inds[:, None], args.obs_coord_inds[:, None], domain=(args.ori_dim,)).to(args.device)
        Lyy = pairwise_distances(args.obs_coord_inds[:, None], args.obs_coord_inds[:, None], domain=(args.ori_dim,)).to(args.device)
        args.diff_dist = torch.unique(torch.cat((Lvy.flatten(), Lyy.flatten())))
        args.num_dist = len(args.diff_dist)
        args.Lvy = Lvy
        args.Lyy = Lyy
    else:
        if args.obs_fn in ['linear'] and not args.no_localization:
            print("[INFO] Disabling localization-distance precomputation for non-direct observation coordinates.")
        args.diff_dist = None
        args.num_dist = 0
        args.Lvy = None
        args.Lyy = None

    # for benchmark
    if args.v in ['EnKF','ESRF','LETKF','StochasticMap']:
        args.colorbar_range = dataset_config.get('colorbar_range')
    else:
        args.colorbar_range = None

    # Save folder
    if args.cp_load_path != "no":
        args.suffix += "_tuned"
    folder_name = os.path.join("save", datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    folder_name += f"{args.dataset}_{args.sigma_y}_{args.N}_{args.train_steps}_{args.train_traj_num}_{args.loss_type[0]}_{args.st_type}_{args.v}{args.suffix}_{args.obs_fn}"
    args.save_folder = folder_name

    return args
