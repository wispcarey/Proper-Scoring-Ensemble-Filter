"""Recompute the classical result records consumed by the paper notebooks."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SIGMA_Y = {
    "lorenz63": {"identity": 2.0, "arctan": 0.32, "square": 16.97},
    "lorenz96": {"identity": 1.0, "arctan": 0.27, "square": 6.69},
    "doubling1d": {"cos2pi": 0.2},
}
METHODS = {
    "lorenz63": ("EnKF", "ESRF", "iEnKS-PertObs", "StochasticMap"),
    "lorenz96": ("EnKF", "LETKF", "iEnKS-Sqrt", "StochasticMap"),
    "doubling1d": ("EnKF", "ESRF", "iEnKS-PertObs", "StochasticMap"),
}
LORENZ_N = (5, 10, 15, 20, 40, 60, 100)
DOUBLING_N = (100, 300, 1000, 3000)


def build_command(args, dataset, observation, method, ensemble_size):
    sigma = SIGMA_Y[dataset][observation]
    # Adaptive equal-SNR conversion takes the identity-observation noise as input.
    base_sigma = {"lorenz63": 2.0, "lorenz96": 1.0, "doubling1d": 0.2}[dataset]
    steps = {"lorenz63": 500, "lorenz96": 1500, "doubling1d": 200}[dataset]
    command = [sys.executable, str(ROOT / "evaluate_benchmark.py"),
               "--dataset", dataset, "--device", args.device,
               "--v", method, "--N", str(ensemble_size), "--seed", "42",
               "--obs_fn", observation, "--sigma_y", str(base_sigma),
               "--test_steps", str(steps), "--test_traj_num", "64",
               "--test_batch_size", "64", "--num_loader_workers", "0",
               "--grid_search_num_seeds", "4", "--normal_output", "--disable_tqdm"]
    if dataset != "lorenz96":
        command += ["--no_localization", "--pf_verification",
                    "--pf_verification_seed", "42", "--pf_N", "1000000"]
        if args.allow_legacy_pf_cache:
            command += ["--allow_legacy_pf_cache"]
    else:
        command += ["--pf_N", "1000"]

    if method == "StochasticMap":
        command += ["--stochastic_map_order", "2", "--stochastic_map_regularization", "0",
                    "--stochastic_map_width_scale", "2"]
    if dataset == "doubling1d":
        command += ["--benchmark_use_default_parameters"]
        if method == "StochasticMap":
            command += ["--suffix", "_obs_cos2pi_default_parameters"]
        else:
            command += ["--benchmark_output_dir", f"save/benchmark_{dataset}_{sigma}_{method}"]
    else:
        # The stored tuning signatures include adaptive equal-SNR observation noise.
        command += ["--adaptive_sigma_y", "--benchmark_strict_tuning_lookup"]
        if method == "StochasticMap":
            command += ["--benchmark_reuse_res1_tuning", "--benchmark_tuning_pf_N", "1000",
                        "--suffix", f"_obs_{observation}_optuna_best"]
        else:
            command += ["--benchmark_output_dir",
                        f"save/benchmark_{dataset}/benchmark_{dataset}_{sigma}_{method}"]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", choices=tuple(SIGMA_Y), default=list(SIGMA_Y))
    parser.add_argument("--obs", nargs="+", choices=("identity", "arctan", "square", "cos2pi"))
    parser.add_argument("--method", nargs="+", choices=("EnKF", "ESRF", "LETKF", "iEnKS-PertObs",
                        "iEnKS-Sqrt", "StochasticMap"))
    parser.add_argument("--N", nargs="+", type=int, help="Override the paper ensemble sizes.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--allow-legacy-pf-cache", action="store_true",
                        help="Explicitly reuse historical PF references lacking weight-version metadata.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running filters.")
    args = parser.parse_args()
    if args.N and min(args.N) < 2:
        parser.error("--N values must be at least 2.")
    if args.obs and not all(any(obs in SIGMA_Y[dataset] for dataset in args.dataset) for obs in args.obs):
        parser.error("An observation function is incompatible with every selected dataset.")

    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        environment.setdefault(name, "1")
    for dataset in args.dataset:
        observations = [obs for obs in (args.obs or SIGMA_Y[dataset]) if obs in SIGMA_Y[dataset]]
        for observation in observations:
            for method in args.method or METHODS[dataset]:
                sizes = args.N or (DOUBLING_N if dataset == "doubling1d" else LORENZ_N)
                for n in sizes:
                    # The paper's doubling-angle IEnKF comparison stops at N=1000.
                    if not args.N and dataset == "doubling1d" and method.startswith("iEnKS") and n > 1000:
                        continue
                    command = build_command(args, dataset, observation, method, n)
                    print(shlex.join(command), flush=True)
                    if not args.dry_run:
                        subprocess.run(command, cwd=ROOT, env=environment, check=True)


if __name__ == "__main__":
    main()
